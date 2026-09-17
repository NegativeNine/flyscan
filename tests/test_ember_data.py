import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from flysec.ember_data import _artifact_files, MAX_ROWS, load_dataset, prepare_dataset, temporal_split
from flysec.ember_demo import write_fixture, TRAIN_NAMES, TEST_NAME, CHALLENGE_NAME
from flysec.io_utils import FlySecError, read_json, seal_manifest


@pytest.fixture
def raw(tmp_path):
    path = tmp_path / "raw"
    write_fixture(path)
    return path


def prepare(raw, out, **kwargs):
    return prepare_dataset(raw, out, data_kind="synthetic_test_fixture", **kwargs)


def test_prepare_excludes_unlabeled_preserves_splits_and_provenance(raw, tmp_path):
    result = prepare(raw, tmp_path / "dataset")
    assert result["partitions"]["train"]["source_rows"] == 144
    assert result["partitions"]["train"]["excluded_unlabeled"] == 6
    assert result["partitions"]["train"]["samples"] == 138
    assert result["partitions"]["test"]["samples"] == 40
    with load_dataset(tmp_path / "dataset", allow_synthetic=True) as d:
        assert d.arrays["train"]["features"].shape == (138, 2568)
        assert set(d.arrays["train"]["labels"]) == {0, 1}
        assert set(d.arrays["train"]["rows"]).isdisjoint({23, 47, 71, 95, 119, 143})
        train, val, audit = temporal_split(d.arrays["train"]["weeks"], d.arrays["train"]["labels"])
        assert d.arrays["train"]["weeks"][train].max() < d.arrays["train"]["weeks"][val].min()
        assert not set(train) & set(val)
        assert len(train) + len(val) == 138
        assert audit["test_policy"].startswith("official test")


def test_fixture_cannot_accidentally_be_labeled_real(raw, tmp_path):
    with pytest.raises(FlySecError, match="Generated fixture"):
        prepare_dataset(raw, tmp_path / "dataset")


def test_real_source_kind_uses_caller_assertion(raw, tmp_path):
    (raw / "SYNTHETIC_WARNING.json").unlink()
    result = prepare_dataset(raw, tmp_path / "dataset")
    # This tests the caller-supplied provenance pathway, not real EMBER data.
    assert result["data_kind"] == "ember2024"
    with load_dataset(tmp_path / "dataset") as d:
        assert d.manifest["feature_version"] == 3


def test_sampling_deterministic_and_label_independent(raw, tmp_path):
    prepare(raw, tmp_path / "one", sample_fraction=.5)
    prepare(raw, tmp_path / "two", sample_fraction=.5)
    for split in ("train", "test"):
        assert (tmp_path / "one" / f"{split}.sha256.dat").read_bytes() == (tmp_path / "two" / f"{split}.sha256.dat").read_bytes()
    path = raw / TEST_NAME
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["label"] = 1-row["label"]
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    prepare(raw, tmp_path / "three", sample_fraction=.5)
    assert (tmp_path / "one/test.sha256.dat").read_bytes() == (tmp_path / "three/test.sha256.dat").read_bytes()


def test_train_and_test_sample_fractions_are_independent(raw, tmp_path):
    prepare(raw, tmp_path / "split", sample_fraction=.5, test_sample_fraction=1.0)
    with load_dataset(tmp_path / "split", allow_synthetic=True) as d:
        assert d.manifest["sampling"]["fraction"] == .5
        assert d.manifest["sampling"]["test_fraction"] == 1.0
        assert d.arrays["test"]["labels"].shape[0] == d.manifest["partitions"]["test"]["source_rows"]
        assert d.arrays["train"]["labels"].shape[0] < d.manifest["partitions"]["train"]["source_rows"]


def test_duplicate_sha_across_official_splits_is_rejected(raw, tmp_path):
    first = json.loads((raw / TRAIN_NAMES[0]).read_text().splitlines()[0])
    path = raw / TEST_NAME
    rows = path.read_text().splitlines()
    obj = json.loads(rows[0]); obj["sha256"] = first["sha256"]
    path.write_text(json.dumps(obj) + "\n" + "\n".join(rows[1:]) + "\n")
    with pytest.raises(FlySecError, match="Duplicate SHA"):
        prepare(raw, tmp_path / "dataset")
    assert not (tmp_path / "dataset").exists()


@pytest.mark.parametrize("label", [-1, 2, True, "1"])
def test_test_labels_fail_closed(raw, tmp_path, label):
    path = raw / TEST_NAME
    rows = path.read_text().splitlines()
    obj = json.loads(rows[0]); obj["label"] = label
    path.write_text(json.dumps(obj) + "\n" + "\n".join(rows[1:]) + "\n")
    with pytest.raises(FlySecError):
        prepare(raw, tmp_path / "dataset")


def test_synthetic_requires_opt_in_and_tampering_fails(raw, tmp_path):
    prepare(raw, tmp_path / "dataset")
    with pytest.raises(FlySecError, match="Synthetic"):
        load_dataset(tmp_path / "dataset")
    path = tmp_path / "dataset/train.labels.dat"
    with path.open("r+b") as stream:
        stream.write(b"\x01")
    with pytest.raises(FlySecError, match="checksum"):
        load_dataset(tmp_path / "dataset", allow_synthetic=True)


def test_resealed_wrong_shape_fails_before_mapping(raw, tmp_path):
    prepare(raw, tmp_path / "dataset")
    root = tmp_path / "dataset"
    manifest = read_json(root / "manifest.json")
    manifest.pop("dataset_id"); manifest.pop("files")
    manifest["partitions"]["train"]["samples"] = 100
    seal_manifest(root, manifest, sorted(_artifact_files(manifest["partitions"])), "dataset_id")
    with pytest.raises(FlySecError, match="shape"):
        load_dataset(root, allow_synthetic=True)


def test_temporal_split_does_not_split_date_ties():
    days = np.array([1]*10 + [2]*10 + [3]*10)
    labels = np.tile([0, 1], 15)
    train, val, _ = temporal_split(days, labels, .2)
    assert set(days[val]) == {3}
    assert set(days[train]) == {1, 2}


def test_temporal_split_rejects_missing_class():
    with pytest.raises(FlySecError, match="both classes"):
        temporal_split(np.array([1, 1, 2, 2]), np.array([0, 0, 1, 1]))


def test_duplicate_compression_variant_and_missing_test(raw, tmp_path):
    p = raw / (TRAIN_NAMES[0] + ".gz")
    p.write_bytes(b"not gzip")
    with pytest.raises(FlySecError, match="Both plain"):
        prepare(raw, tmp_path / "dataset")
    p.unlink()
    (raw / TEST_NAME).unlink()
    with pytest.raises(FlySecError, match="train and test"):
        prepare(raw, tmp_path / "dataset")


def test_full_official_training_row_count_fits():
    assert MAX_ROWS >= 2_626_000


def test_challenge_is_separate_positive_only_and_unsampled(raw, tmp_path):
    result = prepare(raw, tmp_path / "d", sample_fraction=.5)
    assert result["partitions"]["challenge"]["samples"] == 12
    assert result["partitions"]["challenge"]["benign"] == 0
    with load_dataset(tmp_path / "d", allow_synthetic=True) as d:
        assert set(d.arrays["challenge"]["labels"]) == {1}
        assert d.manifest["feature_version"] == 3
        train = {bytes(x) for x in d.arrays["train"]["sha256"]}
        assert train.isdisjoint({bytes(x) for x in d.arrays["challenge"]["sha256"]})


def test_challenge_benign_row_refused(raw, tmp_path):
    path = raw / CHALLENGE_NAME
    rows=[json.loads(s) for s in path.read_text().splitlines()]; rows[0]["label"]=0
    path.write_text("\n".join(map(json.dumps,rows))+"\n")
    with pytest.raises(FlySecError, match="malicious-only"):
        prepare(raw, tmp_path / "d")


def test_challenge_can_be_omitted_explicitly(raw, tmp_path):
    (raw / CHALLENGE_NAME).unlink()
    result=prepare(raw,tmp_path / "d")
    assert result["challenge_present"] is False
    with load_dataset(tmp_path / "d",allow_synthetic=True) as d:
        assert set(d.arrays)=={"train","test"}


def test_auxiliary_labels_and_provenance_are_retained(raw, tmp_path):
    prepare(raw,tmp_path / "d")
    metadata=[json.loads(s) for s in (tmp_path / "d/train.metadata.jsonl").read_text().splitlines()]
    assert len(metadata)==138
    assert all("family" in r and "behavior" in r and "source_file" in r for r in metadata)
    assert any(r["family"] is None for r in metadata)
    assert len({r["file_type"] for r in metadata})==6


def test_old_dataset_format_refused(raw,tmp_path):
    prepare(raw,tmp_path / "d")
    p=tmp_path / "d/manifest.json"; m=json.loads(p.read_text());m["format"]="flysec.ember2018-v2.dataset.v1"
    p.write_text(json.dumps(m))
    with pytest.raises(FlySecError,match="EMBER2024"):
        load_dataset(tmp_path / "d",allow_synthetic=True)


def test_wrong_temporal_role_refused(raw,tmp_path):
    p=raw / TEST_NAME;rows=[json.loads(s) for s in p.read_text().splitlines()]
    rows[0]["first_submission_date"]=1704585600
    p.write_text("\n".join(map(json.dumps,rows))+"\n")
    with pytest.raises(FlySecError,match="official EMBER2024 test period"):
        prepare(raw,tmp_path / "d")


def test_null_training_label_excluded_not_benign(raw, tmp_path):
    path=raw / TRAIN_NAMES[0]
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    rows[0]["label"]=None
    path.write_text("\n".join(map(json.dumps,rows))+"\n")
    m=prepare(raw,tmp_path / "d")
    assert m["partitions"]["train"]["excluded_unlabeled"] == 7
    assert m["partitions"]["train"]["samples"] == 137


def test_explicit_validation_date_uses_whole_sunday_week():
    from flysec.ember_features import collection_week, submission_time
    weeks=np.array([collection_week(submission_time(s)) for s in
                    ["2024-06-30", "2024-06-30", "2024-07-07", "2024-07-13", "2024-07-14", "2024-07-14"]])
    t,v,m=temporal_split(weeks,np.array([0,1,0,1,0,1]),validation_after="2024-07-10")
    assert list(t)==[0,1] and list(v)==[2,3,4,5]
    assert m["cutoff_inclusive"]=="2024-07-07"


def test_duplicate_challenge_hash_refused(raw, tmp_path):
    p=raw / CHALLENGE_NAME
    rows=[json.loads(s) for s in p.read_text().splitlines()]
    rows[0]["sha256"]=json.loads((raw / TEST_NAME).read_text().splitlines()[0])["sha256"]
    p.write_text("\n".join(map(json.dumps,rows))+"\n")
    with pytest.raises(FlySecError,match="Duplicate SHA"):
        prepare(raw,tmp_path / "d")


def test_weekly_source_discovery_nested_and_ambiguous(raw,tmp_path):
    folder=raw / "weekly";folder.mkdir()
    (raw / TRAIN_NAMES[0]).rename(folder / TRAIN_NAMES[0])
    prepare(raw,tmp_path / "good")
    (folder / TRAIN_NAMES[0]).rename(folder / "train_test_conflict.jsonl")
    with pytest.raises(FlySecError,match="Ambiguous"):
        prepare(raw,tmp_path / "bad")
