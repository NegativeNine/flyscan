import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.special import expit

from flysec.events import load_windows
from flysec.io_utils import FlySecError, read_json, seal_manifest
from flysec.learning import (
    Label, MODEL_FILES, analyze, choose_threshold, fit_scaler, grouped_splits,
    load_labels, load_model, metrics, normalize_raw, paired_group_bootstrap, train,
)


def test_grouped_splits_disjoint_and_reproducible():
    labels = [Label(group % 2, f"g-{group}", None) for group in range(40) for _ in range(3)]
    a = grouped_splits(labels, 42)
    b = grouped_splits(labels, 42)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    sets = {name: {labels[index].group_id for index in values} for name, values in a.items()}
    assert not sets["train"] & sets["test"]
    assert not sets["validation"] & sets["test"]
    assert not sets["train"] & sets["validation"]


def test_explicit_group_leakage_rejected():
    labels = [Label(0, "shared", "train"), Label(1, "shared", "test"),
              Label(1, "v", "validation")]
    with pytest.raises(FlySecError, match="group appears"):
        grouped_splits(labels, 42)


def test_explicit_splits_respected():
    labels = [Label(value, f"{split}-{value}", split)
              for split in ("train", "validation", "test") for value in (0, 1)]
    result = grouped_splits(labels, 42)
    assert result["train"].tolist() == [0, 1]
    assert result["validation"].tolist() == [2, 3]
    assert result["test"].tolist() == [4, 5]


@pytest.mark.parametrize("labels", [
    [Label(0, "g", None), Label(1, "h", None)],
    [Label(0, "g", "train"), Label(1, "h", None)],
    [Label(0, f"g-{i}", None) for i in range(15)],
])
def test_invalid_split_datasets(labels):
    with pytest.raises(FlySecError):
        grouped_splits(labels, 42)


def test_threshold_obeys_validation_fpr():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([.1, .3, .7, .5, .8, .9])
    threshold = choose_threshold(y, scores, 0)
    assert threshold == .8
    assert np.mean(scores[y == 0] >= threshold) == 0


def test_threshold_can_reject_everything_including_score_one():
    y = np.array([0, 1])
    threshold = choose_threshold(y, np.array([1., 1.]), 0)
    assert threshold > 1


def test_train_only_normalization():
    train_values = np.array([[1., 2.], [3., 4.]])
    center, scale = fit_scaler(train_values)
    np.testing.assert_array_equal(center, [2, 3])
    np.testing.assert_array_equal(scale, [1, 1])
    raw = np.full((1, 12, 8), 1e12)
    result, clipped = normalize_raw(raw, np.zeros(8), np.ones(8))
    assert clipped[0] == 96 and np.max(result) == 8


def test_metrics_and_undefined_support():
    result = metrics(np.array([0, 0, 1, 1]), np.array([.1, .8, .9, .2]), .5)
    assert result["tp"] == result["fp"] == result["tn"] == result["fn"] == 1
    assert result["precision"] == result["recall"] == result["false_positive_rate"] == .5
    result = metrics(np.array([0, 0]), np.array([.1, .2]), .5)
    assert result["roc_auc"] is None and result["recall"] is None
    assert result["precision"] == 0


def test_model_roundtrip_scores_and_baseline(trained_bundle):
    model = load_model(trained_bundle / "model", allow_synthetic=True)
    windows = load_windows(trained_bundle / "data/events.jsonl")
    raw = np.stack([window.features for window in windows])
    scores, baseline, _ = model.score(raw)
    again, again_base, _ = load_model(trained_bundle / "model", allow_synthetic=True).score(raw)
    np.testing.assert_array_equal(scores, again)
    np.testing.assert_array_equal(baseline, again_base)
    normalized, _ = normalize_raw(raw, model.arrays["raw_center"], model.arrays["raw_scale"])
    z = (normalized.reshape(len(raw), -1) - model.arrays["baseline_center"]) / model.arrays["baseline_scale"]
    manual = expit(z @ model.arrays["baseline_coef"] + model.arrays["baseline_intercept"][0])
    np.testing.assert_array_equal(baseline, manual)
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))


def test_saved_splits_and_scalers_match_training_only(trained_bundle):
    model = load_model(trained_bundle / "model", allow_synthetic=True)
    windows = load_windows(trained_bundle / "data/events.jsonl")
    rows = list(csv.DictReader((trained_bundle / "model/splits.csv").open()))
    by_id = {row["window_id"]: row for row in rows}
    chosen = [w.features for w in windows if by_id[w.window_id]["split"] == "train"]
    expected, _ = fit_scaler(np.log1p(np.stack(chosen)).reshape(-1, 8))
    np.testing.assert_array_equal(model.arrays["raw_center"], expected)
    report = read_json(trained_bundle / "model/metrics.json")
    assert report["portable_replay_verified"] is True
    assert report["synthetic_brain"] is True
    assert report["label_kind"] == "synthetic"
    assert report["fly"]["test"]["windows"] == report["baseline"]["test"]["windows"]


def test_unacknowledged_completeness_rejected(trained_bundle, tmp_path):
    with pytest.raises(FlySecError, match="complete"):
        analyze(trained_bundle / "data/events.jsonl", trained_bundle / "model", tmp_path / "out.jsonl")
    with pytest.raises(FlySecError, match="complete"):
        train(trained_bundle / "data/events.jsonl", trained_bundle / "data/labels.csv",
              trained_bundle / "brain", tmp_path / "new-model")


def test_default_rejects_synthetic_saved_model(trained_bundle):
    with pytest.raises(FlySecError, match="Synthetic"):
        load_model(trained_bundle / "model")


def test_analysis_output_and_no_overwrite(trained_bundle, tmp_path):
    output = tmp_path / "result.jsonl"
    summary = analyze(trained_bundle / "data/events.jsonl", trained_bundle / "model", output,
                      allow_synthetic=True, complete_windows=True)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == summary["windows"] == 120
    assert all(row["research_only"] and row["synthetic_brain"] for row in records)
    assert all("path" not in row and "features" not in row for row in records)
    assert all(row["result"] in {"review", "not_flagged"} for row in records)
    with pytest.raises(FlySecError, match="exists"):
        analyze(trained_bundle / "data/events.jsonl", trained_bundle / "model", output,
                allow_synthetic=True, complete_windows=True)


def test_missing_or_extra_labels_rejected(trained_bundle, tmp_path):
    windows = load_windows(trained_bundle / "data/events.jsonl")
    original = (trained_bundle / "data/labels.csv").read_text().splitlines()
    path = tmp_path / "missing.csv"
    path.write_text("\n".join(original[:-1]) + "\n")
    with pytest.raises(FlySecError, match="missing=1"):
        load_labels(path, windows)
    path.write_text("\n".join(original + [original[-1]]) + "\n")
    with pytest.raises(FlySecError, match="duplicate"):
        load_labels(path, windows)


def test_process_lifetime_group_consistency(trained_bundle, tmp_path):
    windows = load_windows(trained_bundle / "data/events.jsonl")
    rows = list(csv.DictReader((trained_bundle / "data/labels.csv").open()))
    rows[0]["group_id"] = "different-group"
    path = tmp_path / "badgroups.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(FlySecError, match="process lifetime"):
        load_labels(path, windows)


def test_group_bootstrap_is_paired_and_deterministic():
    y = np.array([0, 1] * 6)
    scores = np.array([.1, .9] * 6)
    groups = np.array([f"g-{i // 2}" for i in range(12)])
    result = paired_group_bootstrap(y, groups, scores, scores, .5, .5, 42, repetitions=25)
    for interval in result["fly_minus_baseline"].values():
        assert interval["lower_95"] == interval["upper_95"] == 0
    assert result == paired_group_bootstrap(y, groups, scores, scores, .5, .5, 42, repetitions=25)


def test_implementation_mismatch_rejected(trained_bundle, tmp_path):
    dest = tmp_path / "changed"
    shutil.copytree(trained_bundle / "model", dest)
    manifest = read_json(dest / "manifest.json")
    manifest.pop("model_id")
    manifest["implementation_id"] = "0" * 64
    seal_manifest(dest, manifest, sorted(MODEL_FILES), "model_id")
    with pytest.raises(FlySecError, match="fingerprint"):
        load_model(dest, allow_synthetic=True)


def test_wrong_bin_shape_rejected(trained_bundle):
    model = load_model(trained_bundle / "model", allow_synthetic=True)
    with pytest.raises(FlySecError, match="dimensions"):
        model.score(np.ones((1, 5, 8)))


def test_test_labels_cannot_change_fitted_weights_or_thresholds(trained_bundle, tmp_path):
    rows = list(csv.DictReader((trained_bundle / "model/splits.csv").open()))
    changed = [dict(row) for row in rows]
    for row in changed:
        if row["split"] == "test":
            row["label"] = str(1 - int(row["label"]))
    for name, values in (("original", rows), ("changed", changed)):
        path = tmp_path / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(values)
        train(trained_bundle / "data/events.jsonl", path, trained_bundle / "brain", tmp_path / name,
              allow_synthetic=True, complete_windows=True, label_kind="synthetic")
    original = load_model(tmp_path / "original", allow_synthetic=True)
    changed_model = load_model(tmp_path / "changed", allow_synthetic=True)
    assert original.manifest["thresholds"] == changed_model.manifest["thresholds"]
    for name in original.arrays:
        np.testing.assert_array_equal(original.arrays[name], changed_model.arrays[name])


def test_corrupted_readout_rejected(trained_bundle, tmp_path):
    copy = tmp_path / "corrupt"
    shutil.copytree(trained_bundle / "model", copy)
    with (copy / "weights.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(FlySecError, match="checksum"):
        load_model(copy, allow_synthetic=True)
