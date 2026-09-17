"""Performance changes must preserve numerical, split and validation contracts."""
from __future__ import annotations
from copy import deepcopy
import json
import threading

import numpy as np
import pytest
from scipy.special import expit
from sklearn.feature_extraction import FeatureHasher
from sklearn.metrics import average_precision_score, roc_auc_score

from flysec.brain import load_brain
from flysec.ember_data import read_raw_dataset
from flysec.ember_demo import write_fixture, TEST_NAME, TRAIN_NAMES
from flysec.ember_features import _hash, counts, vectorize
from flysec.ember_model import (StaticReservoir, EmberModel, _normalize_neural,
                                _raw, _standardize, score_vectors)
from flysec.ingest import RawDecoder, _chunks
from flysec.io_utils import FlySecError
from flysec.kernels import Workspace, backend, tile_rows
from flysec.ranking import ScoreRanking


@pytest.mark.parametrize('width', [10, 32, 50, 128, 256, 1024])
@pytest.mark.parametrize('signed', [True, False])
def test_fast_hash_matches_reference_even_with_weighted_collisions(width, signed):
    rng = np.random.default_rng(21)
    for size in (0, 1, 10, 100, 1000):
        tokens = [f'δ:library-{v}' for v in rng.integers(0, 30, size)]
        weights = rng.choice([0., 1., 1e-20, 1e20, .1, -1e12], size=size)
        for pairs in (list(zip(tokens,weights)), [(x,1.) for x in tokens]):
            expected = FeatureHasher(width,input_type='pair',alternate_sign=signed).transform([pairs]).toarray()[0].astype(np.float32)
            np.testing.assert_array_equal(_hash(pairs,width,signed=signed), expected)


@pytest.mark.parametrize('bad', [True, False, '2', None, [], -1, float('nan'), float('inf'), 1e21, 10**400])
def test_vectorized_count_validation_is_not_relaxed(bad):
    value = [1]*256; value[128] = bad
    with pytest.raises(FlySecError):
        counts(value,256,'histogram')


def test_neural_cache_is_normalized_in_place_without_precision_change():
    values = np.random.default_rng(3).normal(size=(64,128)).astype(np.float32).astype(np.float64)
    original=values.copy(); arrays={}
    result=_normalize_neural(values,np.arange(48),arrays,batch_size=16,workers=2)
    assert result is values and not result.flags.writeable
    np.testing.assert_array_equal(result,(original-arrays['fly_mean'])/arrays['fly_scale'])


def test_signed_log_and_clipping_match_reference():
    x=np.random.default_rng(3).normal(size=(50,2568))*1e5
    mean=np.arange(2568)/20; scale=np.ones(2568)
    reference=np.sign(x)*np.log1p(np.abs(x))
    np.testing.assert_array_equal(_raw(x),reference)
    expected=(reference-mean)/scale
    actual,clipped=_standardize(x,mean,scale)
    np.testing.assert_array_equal(actual,np.clip(expected,-8,8))
    np.testing.assert_array_equal(clipped,np.count_nonzero(np.abs(expected)>8,axis=1))


@pytest.mark.parametrize('ties', [False, True])
def test_single_ordering_metrics_match_independent_sklearn(ties):
    rng=np.random.default_rng(12)
    y=rng.integers(0,2,1000); scores=rng.random(1000)
    if ties: scores=np.round(scores,1)
    rank=ScoreRanking.create(y,scores)
    assert rank.auc==pytest.approx(roc_auc_score(y,scores),abs=1e-14)
    assert rank.ap==pytest.approx(average_precision_score(y,scores),abs=1e-14)
    for threshold in (-1.,0.,.1,.2,.5,1.,np.nextafter(1.,np.inf)):
        m=rank.metrics(threshold)
        assert m['tp']==int(np.sum((y==1)&(scores>=threshold)))
        assert m['fp']==int(np.sum((y==0)&(scores>=threshold)))


def test_operating_points_reuse_one_score_sort(monkeypatch):
    original=np.argsort;calls=[]
    def count(*a,**k):
        calls.append(1);return original(*a,**k)
    monkeypatch.setattr(np,'argsort',count)
    rank=ScoreRanking.create(np.tile([0,1],500),np.linspace(0,1,1000))
    for target in (0.,.0001,.001,.01):
        rank.metrics(rank.choose(target))
    assert len(calls)==1


def test_challenge_metrics_never_manufacture_a_negative_population():
    rank=ScoreRanking.create(np.ones(10),np.linspace(0,1,10))
    report=rank.metrics(.5,challenge=True)
    assert report['detection_rate']==.5
    for key in ('roc_auc','average_precision','precision','accuracy','false_positive_rate'):
        assert report[key] is None
    with pytest.raises(FlySecError): rank.choose(.01)


@pytest.mark.parametrize('kernel', ['numpy','numba'])
@pytest.mark.parametrize('tile', [8,32,128])
def test_tiled_kernel_matches_original_equations_and_resets(brain_dir,kernel,tile):
    if kernel=='numba': pytest.importorskip('numba')
    brain=load_brain(brain_dir,allow_synthetic=True)
    r=StaticReservoir.create(brain,7,8);r.kernel=kernel;r.neural_batch_size=tile
    x=np.random.default_rng(9).normal(size=(135,2568))
    drive=r.input_map.dot(np.ascontiguousarray(x.T)); state=np.zeros_like(drive); total=np.zeros_like(drive)
    for _ in range(8):
        state=(1-brain.leak)*state+brain.leak*np.tanh(r.recurrent.dot(state)+drive)
        total+=state
    reference=np.c_[(total/8).T,state.T].astype(np.float32)
    serial=r.encode_all(x,batch_size=48,workers=1)
    parallel=r.encode_all(x,batch_size=48,workers=2)
    np.testing.assert_allclose(serial,reference,atol=1e-7,rtol=1e-6)
    np.testing.assert_array_equal(serial,parallel)
    np.testing.assert_array_equal(r.encode(x[:1]),serial[:1])
    np.testing.assert_array_equal(r.encode_all(x,batch_size=48,output_dtype=np.float64),serial.astype(np.float64))


def test_native_kernel_does_not_call_allocating_scipy_dot(brain_dir,monkeypatch):
    pytest.importorskip('numba')
    r=StaticReservoir.create(load_brain(brain_dir,allow_synthetic=True),42,4);r.kernel='numba'
    def forbidden(*a,**k): raise AssertionError('allocating sparse product')
    monkeypatch.setattr(type(r.recurrent),'dot',forbidden)
    assert r.encode(np.zeros((13,2568))).shape==(13,64)


def test_workspace_reused_within_worker_shards(brain_dir,monkeypatch):
    r=StaticReservoir.create(load_brain(brain_dir,allow_synthetic=True),42,4);r.kernel='numpy'
    original=Workspace.__init__;created=[]
    def count(self,*a,**k):
        created.append(threading.current_thread().name);original(self,*a,**k)
    monkeypatch.setattr(Workspace,'__init__',count)
    r.encode_all(np.zeros((120,2568)),batch_size=8,workers=2)
    assert 1 <= len(created) <= 2


def test_booster_does_not_serialize_neural_workers(brain_dir,monkeypatch):
    r=StaticReservoir.create(load_brain(brain_dir,allow_synthetic=True),42,4);r.kernel='numpy'
    arrays={'raw_mean':np.zeros(2568),'raw_scale':np.ones(2568),'fly_mean':np.zeros(64),
            'fly_scale':np.ones(64),'fly_coef':np.ones(64),'fly_intercept':np.zeros(1),
            'baseline_coef':np.ones(2568),'baseline_intercept':np.zeros(1)}
    threads=[];calls=[];original=Workspace.encode
    def observe(self,*a,**k):
        threads.append(threading.current_thread().name);return original(self,*a,**k)
    monkeypatch.setattr(Workspace,'encode',observe)
    class Booster:
        def predict(self, x, num_threads):
            calls.append((len(x),threading.current_thread().name,num_threads))
            return np.full(len(x),.5)
    model=EmberModel({},arrays,r,Booster())
    results=score_vectors(model,np.zeros((101,2568)),batch_size=16,workers=2,threads=2)
    assert all(name.startswith('flysec-ram') for name in threads)
    assert calls==[(101,threading.current_thread().name,2)]
    assert np.all(results['fly']==.5) and np.all(results['baseline']==.5)


def test_raw_process_pool_matches_serial_byte_for_byte(tmp_path,monkeypatch):
    import flysec.ingest as ingest
    write_fixture(tmp_path/'raw')
    monkeypatch.setattr(ingest,'PARALLEL_MIN_BYTES',1)
    with read_raw_dataset(tmp_path/'raw',data_kind='synthetic_test_fixture',ingest_workers=1) as serial, \
         read_raw_dataset(tmp_path/'raw',data_kind='synthetic_test_fixture',ingest_workers=2) as parallel:
        assert serial.manifest==parallel.manifest
        assert serial.metadata==parallel.metadata
        for role, arrays in serial.arrays.items():
            for key, values in arrays.items():
                np.testing.assert_array_equal(values,parallel.arrays[role][key])


def test_process_ingestion_still_rejects_cross_split_duplicates(tmp_path,monkeypatch):
    import flysec.ingest as ingest
    write_fixture(tmp_path/'raw');monkeypatch.setattr(ingest,'PARALLEL_MIN_BYTES',1)
    sha=json.loads((tmp_path/'raw'/TRAIN_NAMES[0]).read_text().splitlines()[0])['sha256']
    file=tmp_path/'raw'/TEST_NAME
    rows=[json.loads(x) for x in file.read_text().splitlines()];rows[0]['sha256']=sha
    file.write_text('\n'.join(map(json.dumps,rows))+'\n')
    with pytest.raises(FlySecError,match='Duplicate SHA'):
        read_raw_dataset(tmp_path/'raw',data_kind='synthetic_test_fixture',ingest_workers=2)


def test_decoder_rejects_duplicate_json_keys_before_vectorization():
    with RawDecoder(1) as decoder:
        with pytest.raises(FlySecError,match='Duplicate JSON key'):
            list(decoder.records('x.jsonl',b'{"sha256":"a","sha256":"b"}\n',fields=('sha256',)))
    with pytest.raises(FlySecError,match='closed'):
        list(decoder.records('x.jsonl',b'',fields=()))


def test_decoder_counts_blank_lines_without_reordering():
    from flysec.ember_demo import fixture_record
    raw=(b'\n'+json.dumps(fixture_record(1,0,'2024-01-07')).encode()+b'\n\n'
         +json.dumps(fixture_record(2,1,'2024-01-07')).encode()+b'\n')
    with RawDecoder(1) as decoder:
        out=list(decoder.records('x.jsonl',raw,fields=('sha256',),scoring=True))
    assert [n for n,_,_ in out]==[2,4]
    assert all(x.shape==(2568,) for _,_,x in out)


@pytest.mark.parametrize('value', [0,True,33])
def test_raw_worker_count_is_bounded(value):
    with pytest.raises(FlySecError): RawDecoder(value)


@pytest.mark.parametrize('value', [0,True,4096])
def test_invalid_kernel_tile_is_rejected(value):
    with pytest.raises(FlySecError): tile_rows(2048,2568,value)


def test_invalid_backend_rejected():
    with pytest.raises(FlySecError): backend('magic')


def test_default_tiles_scale_with_graph_working_set():
    assert tile_rows(256,2568)==128
    assert tile_rows(2048,2568)==64
    assert tile_rows(4096,2568)==32
