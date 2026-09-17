import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from flysec.brain import load_brain, prepare_brain
from flysec.cli import main
from flysec.demo import _synthetic_graph
from flysec.ember_data import prepare_dataset, load_dataset
from flysec.ember_demo import write_fixture, TEST_NAME, CHALLENGE_NAME
from flysec.ember_model import (StaticReservoir, choose_threshold, classification_metrics,
                                evaluate_ember, load_ember_model, score_ember, train_ember,
                                _temperature)
from flysec.io_utils import FlySecError, read_json


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("ember-model")
    write_fixture(root / "raw")
    prepare_dataset(root / "raw", root / "dataset", data_kind="synthetic_test_fixture")
    (root / "graph-source").mkdir()
    _synthetic_graph(root / "graph-source", 32)
    prepare_brain(root / "graph-source/edges.csv", root / "graph-source/provenance.json", root / "brain",
                  neurons=32, allow_synthetic=True)
    train_ember(root / "dataset", root / "brain", root / "model", epochs=3, batch_size=32,
                allow_synthetic_brain=True, allow_synthetic_data=True)
    return root


def test_round_trip_matches_saved_test_metrics(bundle, tmp_path):
    trained = read_json(bundle / "model/metrics.json")
    result = evaluate_ember(bundle / "dataset", bundle / "model", tmp_path / "report.json",
                            allow_synthetic_brain=True, allow_synthetic_data=True)
    assert trained["holdouts_evaluated"] is False
    assert "test" not in trained
    assert result["thresholds_refitted"] is False
    assert result["partitions"]["test"]["metrics"]["fly"]["samples"] == 40
    model = load_ember_model(bundle / "model", allow_synthetic_brain=True, allow_synthetic_data=True)
    assert model.manifest["training_data_kind"] == "synthetic_test_fixture"


def test_static_reservoir_batch_order_and_reset(brain_dir):
    brain = load_brain(brain_dir, allow_synthetic=True)
    reservoir = StaticReservoir.create(brain, 42, 8)
    x = np.random.default_rng(42).normal(size=(4, 2568))
    all_at_once = reservoir.encode(x)
    separate = np.concatenate([reservoir.encode(row[None, :]) for row in x])
    np.testing.assert_allclose(all_at_once, separate, atol=1e-7)
    np.testing.assert_allclose(reservoir.encode(x[::-1])[::-1], all_at_once, atol=1e-7)
    assert reservoir.input_map.shape == (32, 2568)
    assert (np.diff(reservoir.input_map.tocsc().indptr) == 4).all()
    assert not np.array_equal(reservoir.encode(x), reservoir.encode(x * -1))


def test_changed_test_labels_and_features_cannot_change_fitted_model(bundle, tmp_path):
    shutil.copytree(bundle / "raw", tmp_path / "raw")
    path = tmp_path / ("raw/" + TEST_NAME)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["label"] = 1-row["label"]
        row["general"]["size"] *= 100
        row["avclass"] = "different test-only metadata"
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    prepare_dataset(tmp_path / "raw", tmp_path / "dataset", data_kind="synthetic_test_fixture")
    train_ember(tmp_path / "dataset", bundle / "brain", tmp_path / "model", epochs=3, batch_size=32,
                allow_synthetic_brain=True, allow_synthetic_data=True)
    original = load_ember_model(bundle / "model", allow_synthetic_brain=True, allow_synthetic_data=True)
    changed = load_ember_model(tmp_path / "model", allow_synthetic_brain=True, allow_synthetic_data=True)
    for name in original.arrays:
        np.testing.assert_array_equal(original.arrays[name], changed.arrays[name])
    assert original.manifest["thresholds"] == changed.manifest["thresholds"]
    assert original.manifest["training"]["selection"] == changed.manifest["training"]["selection"]


def test_temperature_unsaturates_extreme_logits():
    logits = np.array([-800.0, -40.0, 40.0, 800.0])
    scale = _temperature(logits)
    assert scale > 1
    from scipy.special import expit
    calibrated = expit(logits / scale)
    assert 0.001 < calibrated.min() < 0.999
    assert 0.001 < calibrated.max() < 0.999


def test_dual_brain_trains_and_scores_fly_full(bundle, tmp_path):
    prepare_brain(bundle / "graph-source/edges.csv", bundle / "graph-source/provenance.json",
                  tmp_path / "brain16", neurons=16, allow_synthetic=True)
    train_ember(bundle / "dataset", bundle / "brain", tmp_path / "model", epochs=1, batch_size=32,
                allow_synthetic_brain=True, allow_synthetic_data=True,
                brain_full_path=tmp_path / "brain16", full_epochs=1)
    model = load_ember_model(tmp_path / "model", allow_synthetic_brain=True, allow_synthetic_data=True)
    assert model.full_reservoir is not None
    assert "fly_full" in model.manifest["thresholds"]
    result = score_ember(bundle / ("raw/" + TEST_NAME), tmp_path / "model", tmp_path / "s.jsonl",
                         allow_synthetic_brain=True, allow_synthetic_data=True, decision_head="fly_full")
    assert result["decision_head"] == "fly_full"
    rows = [json.loads(line) for line in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert all("fly_full_score" in r for r in rows)


def test_score_ember_decision_head_lightgbm(bundle, tmp_path):
    pytest.importorskip("lightgbm")
    train_ember(bundle / "dataset", bundle / "brain", tmp_path / "model", epochs=2, batch_size=32,
                lightgbm=True, allow_synthetic_brain=True, allow_synthetic_data=True)
    fly = score_ember(bundle / ("raw/" + TEST_NAME), tmp_path / "model", tmp_path / "fly.jsonl",
                      allow_synthetic_brain=True, allow_synthetic_data=True, decision_head="fly")
    tree = score_ember(bundle / ("raw/" + TEST_NAME), tmp_path / "model", tmp_path / "lgb.jsonl",
                       allow_synthetic_brain=True, allow_synthetic_data=True, decision_head="lightgbm")
    assert fly["decision_head"] == "fly"
    assert tree["decision_head"] == "lightgbm"
    rows = [json.loads(line) for line in (tmp_path / "lgb.jsonl").read_text().splitlines()]
    assert all(r["decision_head"] == "lightgbm" for r in rows)


def test_raw_scoring_ignores_labels_and_preserves_ids(bundle, tmp_path):
    result = score_ember(bundle / ("raw/" + TEST_NAME), bundle / "model", tmp_path / "scores.jsonl",
                         allow_synthetic_brain=True, allow_synthetic_data=True)
    assert result["samples"] == 40
    outputs = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    inputs = [json.loads(line) for line in (bundle / ("raw/" + TEST_NAME)).read_text().splitlines()]
    assert [r["sha256"] for r in outputs] == [r["sha256"] for r in inputs]
    for r in inputs:
        r.pop("label"); r.pop("first_submission_date"); r.pop("family")
    (tmp_path / "unlabeled.jsonl").write_text("\n".join(map(json.dumps, inputs)) + "\n")
    score_ember(tmp_path / "unlabeled.jsonl", bundle / "model", tmp_path / "scores2.jsonl",
                allow_synthetic_brain=True, allow_synthetic_data=True)
    out2 = [json.loads(line) for line in (tmp_path / "scores2.jsonl").read_text().splitlines()]
    assert [r["malware_score"] for r in outputs] == [r["malware_score"] for r in out2]
    assert all(r["research_only"] for r in outputs)


@pytest.mark.parametrize("flags", [{}, {"allow_synthetic_brain": True}, {"allow_synthetic_data": True}])
def test_synthetic_opt_ins_are_separate(bundle, flags):
    with pytest.raises(FlySecError):
        load_ember_model(bundle / "model", **flags)


def test_model_tampering_fails(bundle, tmp_path):
    shutil.copytree(bundle / "model", tmp_path / "model")
    with (tmp_path / "model/weights.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(FlySecError, match="checksum"):
        load_ember_model(tmp_path / "model", allow_synthetic_brain=True, allow_synthetic_data=True)


def test_saved_scaler_is_training_only(bundle):
    from flysec.ember_model import _raw
    model = load_ember_model(bundle / "model", allow_synthetic_brain=True, allow_synthetic_data=True)
    from flysec.ember_data import temporal_split
    with load_dataset(bundle / "dataset", allow_synthetic=True) as d:
        data = d.arrays["train"]
        train, _, _ = temporal_split(data["weeks"], data["labels"])
        np.testing.assert_allclose(model.arrays["raw_mean"], _raw(data["features"][train]).mean(axis=0), atol=1e-12)


def test_threshold_matches_brute_force_and_respects_ties():
    rng = np.random.default_rng(5)
    y = np.tile([0, 1], 100)
    scores = rng.integers(0, 10, len(y)) / 10
    for target in (0, .01, .1, .5):
        possibilities = np.r_[np.nextafter(1., np.inf), np.unique(scores)]
        valid = [t for t in possibilities if np.mean(scores[y == 0] >= t) <= target + 1e-12]
        brute = max(valid, key=lambda t: (np.mean(scores[y == 1] >= t), -np.mean(scores[y == 0] >= t), t))
        assert choose_threshold(y, scores, target) == brute


def test_large_threshold_selection():
    rng = np.random.default_rng(1)
    y = np.tile([0, 1], 100_000)
    scores = rng.random(len(y))
    threshold = choose_threshold(y, scores, .001)
    assert np.mean(scores[y == 0] >= threshold) <= .001 + 1e-12


def test_zero_observed_false_positives_does_not_imply_zero_risk():
    result = classification_metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]), .5)
    assert result["false_positive_rate"] == 0
    assert result["false_positive_rate_interval"]["upper"] > 0


def test_cli_ember_inspect_evaluate_and_error(bundle, tmp_path, capsys):
    assert main(["inspect", "--dataset", str(bundle / "dataset"), "--allow-synthetic-data"]) == 0
    assert '"feature_version": 3' in capsys.readouterr().out
    assert main(["inspect", "--model", str(bundle / "model"), "--allow-synthetic-data", "--allow-synthetic-brain"]) == 0
    capsys.readouterr()
    assert main(["evaluate-ember", "--dataset", str(bundle / "dataset"), "--model", str(bundle / "model"),
                 "--output", str(tmp_path / "report.json"), "--allow-synthetic-data", "--allow-synthetic-brain"]) == 0
    capsys.readouterr()
    assert main(["train-ember", "--dataset", str(bundle / "dataset"), "--brain", str(bundle / "brain"),
                 "--output", str(tmp_path / "bad"), "--epochs", "0"]) == 2
    assert "epochs" in capsys.readouterr().err


def test_optional_lightgbm_roundtrip(bundle, tmp_path):
    pytest.importorskip("lightgbm")
    train_ember(bundle / "dataset", bundle / "brain", tmp_path / "model", epochs=2, batch_size=32,
                lightgbm=True, allow_synthetic_brain=True, allow_synthetic_data=True)
    model = load_ember_model(tmp_path / "model", allow_synthetic_brain=True, allow_synthetic_data=True)
    assert model.lightgbm is not None
    original = read_json(tmp_path / "model/metrics.json")
    result = evaluate_ember(bundle / "dataset", tmp_path / "model", tmp_path / "report.json",
                            allow_synthetic_brain=True, allow_synthetic_data=True)
    assert original["holdouts_evaluated"] is False
    again=evaluate_ember(bundle / "dataset", tmp_path / "model", tmp_path / "report2.json",
                         allow_synthetic_brain=True, allow_synthetic_data=True)
    assert again["partitions"] == result["partitions"]


def test_challenge_has_no_false_positive_or_auc_estimate(bundle,tmp_path):
    report=evaluate_ember(bundle / "dataset", bundle / "model",tmp_path / "all.json",
                          allow_synthetic_brain=True,allow_synthetic_data=True)
    c=report["partitions"]["challenge"]
    assert c["positive_only"] and c["metrics"]["fly"]["samples"]==12
    for m in c["metrics"].values():
        assert m["roc_auc"] is None and m["false_positive_rate"] is None
        assert m["precision"] is None and m["accuracy"] is None
        assert m["detection_rate"]==m["recall"]
    assert set(c["operating_points"])=={"0.01","0.001","0.0001"}
    for budget in c["operating_points"]:
        for name in c["metrics"]:
            assert c["operating_points"][budget][name]["threshold"] == report["partitions"]["test"]["operating_points"][budget][name]["threshold"]
    assert len(report["partitions"]["test"]["by_file_type"])==6


def test_training_never_scores_holdouts(bundle,tmp_path,monkeypatch):
    import flysec.ember_model as module
    def forbid(*args,**kwargs):
        raise AssertionError("holdout scoring called during training")
    monkeypatch.setattr(module,"_partition_scores",forbid)
    train_ember(bundle / "dataset",bundle / "brain",tmp_path / "m",epochs=1,batch_size=32,
                 allow_synthetic_brain=True,allow_synthetic_data=True)


def test_changed_challenge_features_cannot_affect_fit(bundle,tmp_path):
    shutil.copytree(bundle / "raw",tmp_path / "raw")
    path=tmp_path / "raw" / CHALLENGE_NAME
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["general"]["size"]*=1000
        row["strings"]["string_counts"]={"url":9999999}
        row["family"]="new challenge-only family"
    path.write_text("\n".join(map(json.dumps,rows))+"\n")
    prepare_dataset(tmp_path / "raw",tmp_path / "d",data_kind="synthetic_test_fixture")
    train_ember(tmp_path / "d",bundle / "brain",tmp_path / "m",epochs=3,batch_size=32,
                 allow_synthetic_brain=True,allow_synthetic_data=True)
    a=load_ember_model(bundle / "model",allow_synthetic_brain=True,allow_synthetic_data=True)
    b=load_ember_model(tmp_path / "m",allow_synthetic_brain=True,allow_synthetic_data=True)
    for key in a.arrays: np.testing.assert_array_equal(a.arrays[key],b.arrays[key])
    assert a.manifest["thresholds"]==b.manifest["thresholds"]
    assert a.manifest["operating_points"]==b.manifest["operating_points"]


def test_old_model_format_refused(bundle,tmp_path):
    from flysec.io_utils import seal_manifest
    shutil.copytree(bundle / "model",tmp_path / "m")
    p=tmp_path / "m";m=read_json(p / "manifest.json");m.pop("model_id")
    files=list(m.pop("files"));m["format"]="flysec.ember2018-v2.model.v1"
    seal_manifest(p,m,files,"model_id")
    with pytest.raises(FlySecError,match="feature-v3"):
        load_ember_model(p,allow_synthetic_brain=True,allow_synthetic_data=True)


def test_optional_missing_challenge_evaluation_is_explicit(bundle,tmp_path):
    shutil.copytree(bundle / "raw",tmp_path / "raw")
    (tmp_path / "raw" / CHALLENGE_NAME).unlink()
    prepare_dataset(tmp_path / "raw",tmp_path / "d",data_kind="synthetic_test_fixture")
    train_ember(tmp_path / "d",bundle / "brain",tmp_path / "m",epochs=1,batch_size=32,
                 allow_synthetic_brain=True,allow_synthetic_data=True)
    r=evaluate_ember(tmp_path / "d",tmp_path / "m",tmp_path / "r.json",
                     allow_synthetic_brain=True,allow_synthetic_data=True)
    assert set(r["partitions"])=={"test"} and not r["challenge_present"]
    with pytest.raises(FlySecError,match="not supplied"):
        evaluate_ember(tmp_path / "d",tmp_path / "m",tmp_path / "bad.json",partition="challenge",
                        allow_synthetic_brain=True,allow_synthetic_data=True)
    assert not (tmp_path / "bad.json").exists()


def test_separate_challenge_and_test_invocations_match_all(bundle,tmp_path):
    flags=dict(allow_synthetic_brain=True,allow_synthetic_data=True)
    all_=evaluate_ember(bundle / "dataset",bundle / "model",tmp_path / "all.json",**flags)
    for p in ("test","challenge"):
        one=evaluate_ember(bundle / "dataset",bundle / "model",tmp_path / f"{p}.json",partition=p,**flags)
        assert set(one["partitions"])=={p}
        assert one["partitions"][p]==all_["partitions"][p]
