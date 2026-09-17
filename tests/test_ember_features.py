from copy import deepcopy
from datetime import date, datetime, timezone
import gzip
import hashlib
import json

import numpy as np
import pytest
from sklearn.utils import murmurhash3_32

from flysec.ember_demo import fixture_record
from flysec.ember_features import (BLOCKS, DIMENSION, DIRECTORY_NAMES, FILE_TYPES, STRING_KEYS, WARNING_NAMES,
                                   collection_week, iter_records, sample_sha, submission_time, vectorize)
from flysec.io_utils import FlySecError


def record():
    return fixture_record(0, 0, "2024-01-07")


def offsets():
    result, n = {}, 0
    for name, width in BLOCKS:
        result[name] = slice(n, n+width); n += width
    return result


def manual_hash(items, width, signed=True):
    result = np.zeros(width)
    for item in items:
        token, weight = item if isinstance(item, tuple) else (item, 1.)
        h = murmurhash3_32(token, seed=0, positive=False)
        result[abs(h) % width] += weight * (1 if not signed or h >= 0 else -1)
    return result.astype(np.float32)


def test_v3_dimension_order_and_unsigned_import_hashes():
    r, o = record(), offsets(); x = vectorize(r)
    assert sum(n for _, n in BLOCKS) == DIMENSION == 2568
    assert x.dtype == np.float32 and x.shape == (2568,)
    assert x[0] == r['general']['size']
    np.testing.assert_allclose(x[7:263].sum(), 1)
    np.testing.assert_allclose(x[263:519].sum(), 1)
    assert x[696] == r['header']['coff']['timestamp']
    assert (x < 0).any()
    imp = x[o['imports']]
    assert tuple(imp[:2]) == (2, 1)
    np.testing.assert_array_equal(imp[2:258], manual_hash(['kernel32.dll'], 256, False))
    np.testing.assert_array_equal(imp[258:], manual_hash(['kernel32.dll:GetLastError','kernel32.dll:CloseHandle'], 1024, False))
    assert (imp >= 0).all()


@pytest.mark.parametrize('kind', FILE_TYPES)
def test_all_six_file_formats(kind):
    r = fixture_record(1, 1, '2024-01-07', kind=kind)
    x = vectorize(r)
    assert x.shape == (2568,) and np.isfinite(x).all()
    if kind in ('APK', 'ELF', 'PDF'):
        assert not x[696:].any()
        for name, _ in BLOCKS[4:]:
            r.pop(name)
        np.testing.assert_array_equal(x, vectorize(r))


def test_metadata_has_no_effect():
    r = record(); changed = deepcopy(r)
    changed.update(label=1, first_submission_date=4102444800, last_analysis_date=9999999999,
                   detection_ratio=1., sha256='f'*64, family='AV_DERIVED', family_confidence=1,
                   behavior=['anything'], exploit=['CVE-foo'], packer=['packed'], group=['group'],
                   file_type='PDF', caps=[{'Capability':'do not feed this'}], tlsh='leaky', file_property=['malicious'])
    np.testing.assert_array_equal(vectorize(r), vectorize(changed))


def test_v3_section_hashes_full_entry_not_v2_characters():
    r=record(); v=vectorize(r)[offsets()['section']]
    np.testing.assert_array_equal(v[211:221], manual_hash(['.text'],10))
    assert not np.array_equal(v[211:221],manual_hash(list('.text'),10))
    np.testing.assert_array_equal(v[11:61],manual_hash([('.text',4096)],50))
    np.testing.assert_array_equal(v[61:111],manual_hash([('.text',8192)],50))
    np.testing.assert_array_equal(v[111:161],manual_hash([('.text',5.)],50))
    np.testing.assert_array_equal(v[161:211],manual_hash(['.text:MEM_READ','.text:MEM_EXECUTE'],50))


def test_v3_pinned_export_count_and_directory_final_entry():
    r = record(); x=vectorize(r); o=offsets()
    assert x[o['exports']][0] == 128  # upstream behavior, not count of functions
    np.testing.assert_array_equal(x[o['exports']][1:],manual_hash(['ExampleExport'],128))
    dd=x[o['datadirectories']]
    np.testing.assert_array_equal(dd[:30],np.array([[i*10,i*100] for i in range(15)],np.float32).ravel())
    assert tuple(dd[30:]) == (0,0,1,0)  # final supplied RESERVED directory is not encoded
    r['datadirectories'][-1]['size'] = 9876
    np.testing.assert_array_equal(x, vectorize(r))


def test_string_vocabulary_order_and_float64_normalization():
    r=record(); r['strings']['printabledist']=[2**25+1]*96
    r['strings']['printables']=sum(r['strings']['printabledist'])
    r['strings']['string_counts']={'url': 7, 'onlick': 9, '/URI': 3}
    v=vectorize(r)[offsets()['strings']]
    expected=(np.asarray(r['strings']['printabledist'],np.float64)/r['strings']['printables']).astype(np.float32)
    np.testing.assert_array_equal(v[3:99], expected)
    assert len(STRING_KEYS)==77 and list(STRING_KEYS)==sorted(STRING_KEYS)
    for key,n in r['strings']['string_counts'].items():
        assert v[100+STRING_KEYS.index(key)] == n


def test_new_rich_header_authenticode_and_warning_blocks():
    r=record(); r['authenticode']['signing_time_diff']=-1000
    r['pefilewarnings']=[WARNING_NAMES[0],WARNING_NAMES[-1]]
    v=vectorize(r); o=offsets()
    assert v[o['authenticode']][-1]==-1000
    np.testing.assert_array_equal(v[o['richheader']][1:],manual_hash([('65537',10),('65538',5)],32))
    w=v[o['pefilewarnings']]; assert w[0]==w[86]==1 and w[87]==2


def test_warning_vocabulary_matches_upstream_git_blob():
    from pathlib import Path
    import flysec.ember_features as f
    b=Path(f.__file__).with_name('pefile_warnings.txt').read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()=='5e1c6191245ff161c64fbedabb93ab654d09b152'


@pytest.mark.parametrize('mutate', [
    lambda r: r.update(feature_version=2), lambda r: r.update(feature_version=True),
    lambda r: r.pop('richheader'), lambda r: r.update(histogram=[0]*256),
    lambda r: r.update(byteentropy=[1]*255), lambda r: r['general'].update(size=-1),
    lambda r: r['general'].update(size=float('nan')), lambda r: r['general'].update(size='1'),
    lambda r: r['general'].update(size=True), lambda r:r['general'].update(is_pe=2),
    lambda r:r['general'].update(start_bytes=[256,0,0,0]), lambda r:r['general'].update(start_bytes=[.5,0,0,0]),
    lambda r:r['strings'].update(printabledist=[1]*95), lambda r:r.update(exports='bad'),
    lambda r:r.update(imports=[]), lambda r:r['header']['coff'].pop('machine'),
    lambda r:r['strings'].update(string_counts={'unknown-vocabulary':1}),
    lambda r:r.update(pefilewarnings=['unknown warning']), lambda r:r['general'].update(is_pe=0),
])
def test_reject_invalid_features(mutate):
    r=record(); mutate(r)
    with pytest.raises(FlySecError): vectorize(r)


def test_empty_pe_blocks_allowed():
    r=record()
    for name,_ in BLOCKS[4:]: r[name] = {} if name in {'header','section','imports','authenticode'} else []
    assert not vectorize(r)[696:].any()


@pytest.mark.parametrize('v,expected',[(1704585600,date(2024,1,7)),('2024-01-07',date(2024,1,7)),
    ('2024-01-07T00:30:00+01:00',date(2024,1,6))])
def test_submission_epoch_and_iso(v,expected):
    assert datetime.fromtimestamp(submission_time(v),timezone.utc).date()==expected


@pytest.mark.parametrize('v',[True,None,1704585600000,1.5,'bad','2024-13-01','2024-02-30',-1])
def test_bad_submission_time(v):
    with pytest.raises(FlySecError): submission_time(v)


def test_collection_week_sunday_boundary():
    assert collection_week(submission_time('2024-01-07'))==collection_week(submission_time('2024-01-13T23:59:59Z'))
    assert collection_week(submission_time('2024-01-14'))-collection_week(submission_time('2024-01-07'))==7


@pytest.mark.parametrize('v',['ABCDEF'*10,'g'*64,None,123])
def test_bad_sha(v):
    with pytest.raises(FlySecError): sample_sha({'sha256':v})


@pytest.mark.parametrize('payload',[b'{"label":0,"label":1}\n', b'{"x":NaN}\n', b'[]\n'])
def test_json_rejects_duplicate_nonfinite_and_nonobject(tmp_path,payload):
    path=tmp_path/'bad.jsonl'; path.write_bytes(payload)
    with pytest.raises(FlySecError): list(iter_records(path))


def test_gzip_and_line_bound(tmp_path,monkeypatch):
    import flysec.ember_features as f
    path=tmp_path/'records.jsonl.gz'
    with gzip.open(path,'wt') as s:s.write(json.dumps(record())+'\n')
    assert len(list(iter_records(path)))==1
    monkeypatch.setattr(f,'MAX_LINE_BYTES',50)
    with pytest.raises(FlySecError,match='Oversized'):list(iter_records(path))
