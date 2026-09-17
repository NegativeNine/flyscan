"""Grouped training, matched direct-feature baseline, numeric model persistence."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import platform
import shutil
import time
from typing import Any
import warnings

import numpy as np
import scipy
from scipy.special import expit
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from . import ALGORITHM, FEATURE_SCHEMA, __version__
from .brain import Brain, load_brain
from .events import FEATURE_NAMES, Window, WindowConfig, load_windows
from .io_utils import (
    FlySecError, canonical_json, finite_float, implementation_id, load_arrays,
    new_directory, new_text_file, peak_rss_bytes, seal_manifest, sha256_file,
    verify_manifest, write_json,
)

MODEL_FORMAT = "flysec.model.v1"
MODEL_FILES = {"weights.npz", "metrics.json", "splits.csv", "brain/manifest.json"}
ARRAY_NAMES = {
    "raw_center", "raw_scale", "fly_center", "fly_scale", "fly_coef", "fly_intercept",
    "baseline_center", "baseline_scale", "baseline_coef", "baseline_intercept",
}
SPLIT_NAMES = ("train", "validation", "test")
LABEL_KINDS = {"synthetic", "human_reviewed", "lab_replay", "unverified"}


@dataclass(frozen=True)
class Label:
    label: int
    group_id: str
    split: str | None


def load_labels(path: str | Path, windows: list[Window]) -> list[Label]:
    labels: dict[str, Label] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        required = {"window_id", "label", "group_id"}
        if (fields is None or len(set(fields)) != len(fields)
                or not required <= set(fields) or set(fields) - (required | {"split"})):
            raise FlySecError("Labels require window_id,label,group_id and optional split")
        for row_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise FlySecError(f"Malformed label row {row_number}")
            key = row["window_id"]
            group = row["group_id"]
            if not key or key in labels:
                raise FlySecError(f"Missing or duplicate window_id in label row {row_number}")
            if (not group.strip() or group != group.strip() or len(group) > 512
                    or any(ord(char) < 32 for char in group)):
                raise FlySecError(f"Invalid group_id on label row {row_number}")
            if row["label"] not in {"0", "1"}:
                raise FlySecError(f"label must be 0 or 1 on row {row_number}")
            split = row.get("split", "") or None
            if split is not None and split not in SPLIT_NAMES:
                raise FlySecError("split must be train, validation, test, or blank")
            labels[key] = Label(int(row["label"]), group, split)
    expected = {window.window_id for window in windows}
    if set(labels) != expected:
        raise FlySecError(f"Labels must cover exactly the observed windows: "
                          f"missing={len(expected - labels.keys())}, extra={len(labels.keys() - expected)}")
    ordered = [labels[window.window_id] for window in windows]
    # A single process lifetime cannot be relabeled into independent groups.
    process_groups: dict[tuple[str, str], str] = {}
    for window, label in zip(windows, ordered):
        key = window.host_id, window.process_instance_id
        if key in process_groups and process_groups[key] != label.group_id:
            raise FlySecError("One host/process lifetime spans multiple group_ids; this risks leakage")
        process_groups[key] = label.group_id
    return ordered


def grouped_splits(labels: list[Label], seed: int) -> dict[str, np.ndarray]:
    y = np.asarray([label.label for label in labels], dtype=np.int64)
    groups = np.asarray([label.group_id for label in labels])
    specified = [label.split is not None for label in labels]
    if any(specified) and not all(specified):
        raise FlySecError("Specify split for every label or leave all splits blank")
    if all(specified):
        assignment = np.asarray([label.split for label in labels])
        for group in np.unique(groups):
            if len(set(assignment[groups == group])) != 1:
                raise FlySecError("A group appears in multiple explicit splits")
    else:
        if len(np.unique(groups)) < 10:
            raise FlySecError("Automatic splitting needs at least 10 independent groups")
        for value in (0, 1):
            if len(np.unique(groups[y == value])) < 5:
                raise FlySecError("Automatic splitting needs each class in at least 5 groups")
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        assignment = np.full(len(y), "train", dtype="U10")
        for fold, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
            if fold == 0:
                assignment[test] = "test"
            elif fold == 1:
                assignment[test] = "validation"
    result = {name: np.flatnonzero(assignment == name) for name in SPLIT_NAMES}
    for name, indices in result.items():
        if len(indices) == 0 or set(y[indices]) != {0, 1}:
            raise FlySecError(f"{name} requires both classes. Provide more groups or explicit grouped splits.")
    group_sets = {name: set(groups[index]) for name, index in result.items()}
    if any(group_sets[a] & group_sets[b] for a, b in
           [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise FlySecError("Group leakage between partitions")
    return result


def fit_scaler(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    return center, np.where(scale < 1e-8, 1.0, scale)


def normalize_raw(raw: np.ndarray, center: np.ndarray, scale: np.ndarray,
                  clip: float = 8.) -> tuple[np.ndarray, np.ndarray]:
    if raw.ndim != 3 or raw.shape[-1] != len(FEATURE_NAMES) or np.any(raw < 0) or not np.isfinite(raw).all():
        raise FlySecError("Invalid nonnegative activity tensor")
    standardized = (np.log1p(raw) - center) / scale
    clipped_counts = np.sum(np.abs(standardized) > clip, axis=(1, 2))
    return np.clip(standardized, -clip, clip), clipped_counts


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = scores >= threshold
    tp = int(np.sum((y == 1) & prediction))
    fp = int(np.sum((y == 0) & prediction))
    tn = int(np.sum((y == 0) & ~prediction))
    fn = int(np.sum((y == 1) & ~prediction))
    both = set(y) == {0, 1}
    return {
        "windows": int(len(y)), "positive_windows": int(np.sum(y == 1)),
        "negative_windows": int(np.sum(y == 0)), "reviewed_windows": int(prediction.sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "accuracy": (tp + tn) / len(y) if len(y) else None,
        "average_precision": float(average_precision_score(y, scores)) if both else None,
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "threshold": float(threshold),
    }


def choose_threshold(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Maximize validation recall within an empirical FPR budget; never use test."""
    if set(y) != {0, 1}:
        raise FlySecError("Threshold selection needs both validation classes")
    thresholds = np.r_[np.nextafter(1., np.inf), np.unique(scores)]
    best: tuple[float, float, float] | None = None
    selected = float(thresholds[0])
    for threshold in thresholds:
        prediction = scores >= threshold
        fpr = float(np.mean(prediction[y == 0]))
        recall = float(np.mean(prediction[y == 1]))
        key = recall, -fpr, float(threshold)
        if fpr <= target_fpr + 1e-12 and (best is None or key > best):
            best, selected = key, float(threshold)
    return selected


def _fit_head(features: np.ndarray, y: np.ndarray, splits: dict[str, np.ndarray],
              target_fpr: float, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    center, scale = fit_scaler(features[splits["train"]])
    z = (features - center) / scale
    validation = splits["validation"]
    best_score = -np.inf
    best = None
    trials = []
    for c in (.1, 1., 10.):
        candidate = LogisticRegression(C=c, solver="liblinear", class_weight="balanced",
                                       max_iter=5000, tol=1e-6, random_state=seed)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                candidate.fit(z[splits["train"]], y[splits["train"]])
        except ConvergenceWarning as exc:
            raise FlySecError("Classifier did not converge; inspect data before using this model") from exc
        score = float(average_precision_score(y[validation], candidate.predict_proba(z[validation])[:, 1]))
        trials.append({"C": c, "validation_average_precision": score})
        if score > best_score:
            best_score, best = score, candidate
    assert best is not None
    arrays = {"center": center, "scale": scale, "coef": best.coef_[0],
              "intercept": best.intercept_.copy()}
    # Use the exact same portable numeric scorer used after saving and reloading.
    scores = expit(z @ arrays["coef"] + arrays["intercept"][0])
    threshold = choose_threshold(y[validation], scores[validation], target_fpr)
    selection = {"C": float(best.C), "trials": trials, "threshold": threshold,
                 "selection": "C by validation AP; threshold by recall subject to validation FPR",
                 "normalization": "fitted on training partition only"}
    return arrays, scores, selection


def _rates(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | None]:
    predictions = scores >= threshold
    tp = int(np.sum(predictions & (y == 1)))
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    reviewed = int(np.sum(predictions))
    return {"precision": tp / reviewed if reviewed else None,
            "recall": tp / positives if positives else None,
            "false_positive_rate": int(np.sum(predictions & (y == 0))) / negatives if negatives else None}


def paired_group_bootstrap(y: np.ndarray, groups: np.ndarray, fly: np.ndarray,
                           baseline: np.ndarray, fly_threshold: float, baseline_threshold: float,
                           seed: int, repetitions: int = 300) -> dict[str, Any]:
    unique = np.unique(groups)
    buckets = {group: np.flatnonzero(groups == group) for group in unique}
    generator = np.random.default_rng(seed)
    values: dict[str, dict[str, list[float]]] = {
        name: {metric: [] for metric in ("precision", "recall", "false_positive_rate")}
        for name in ("fly", "baseline", "fly_minus_baseline")
    }
    for _ in range(repetitions):
        chosen = generator.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([buckets[group] for group in chosen])
        f = _rates(y[indices], fly[indices], fly_threshold)
        b = _rates(y[indices], baseline[indices], baseline_threshold)
        for metric in f:
            if f[metric] is not None:
                values["fly"][metric].append(f[metric])
            if b[metric] is not None:
                values["baseline"][metric].append(b[metric])
            if f[metric] is not None and b[metric] is not None:
                values["fly_minus_baseline"][metric].append(f[metric] - b[metric])
    result: dict[str, Any] = {
        "method": "paired whole-group percentile bootstrap; fixed fitted models and thresholds",
        "repetitions": repetitions, "groups": len(unique),
        "limitations": "Conditional on this fitted model; not retraining uncertainty. Few groups give unstable intervals.",
    }
    for name, measures in values.items():
        result[name] = {
            metric: {"lower_95": float(np.quantile(samples, .025)) if samples else None,
                     "upper_95": float(np.quantile(samples, .975)) if samples else None,
                     "valid_repetitions": len(samples)} for metric, samples in measures.items()
        }
    return result


@dataclass
class Model:
    brain: Brain
    arrays: dict[str, np.ndarray]
    manifest: dict[str, Any]

    @property
    def config(self) -> WindowConfig:
        return WindowConfig(**self.manifest["window_config"])

    def score(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if raw.ndim != 3 or raw.shape[1:] != (self.config.bins, len(FEATURE_NAMES)):
            raise FlySecError("Input window dimensions do not match the saved model")
        normalized, clipped = normalize_raw(raw, self.arrays["raw_center"], self.arrays["raw_scale"])
        fly_features = self.brain.encode(normalized)
        baseline_features = normalized.reshape(len(normalized), -1)
        scores = []
        for name, features in (("fly", fly_features), ("baseline", baseline_features)):
            z = (features - self.arrays[f"{name}_center"]) / self.arrays[f"{name}_scale"]
            scores.append(expit(z @ self.arrays[f"{name}_coef"] + self.arrays[f"{name}_intercept"][0]))
        return scores[0], scores[1], clipped


def _environment() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            "platform": platform.platform(), "flysec": __version__}


def train(events_path: str | Path, labels_path: str | Path, brain_path: str | Path,
          output: str | Path, *, config: WindowConfig = WindowConfig(), seed: int = 42,
          target_fpr: float = .05, label_kind: str = "unverified",
          allow_synthetic: bool = False, complete_windows: bool = False,
          max_events: int = 1_000_000, max_windows: int = 100_000) -> dict[str, Any]:
    if not complete_windows:
        raise FlySecError("Confirm complete observed windows with --assume-complete-windows")
    if label_kind not in LABEL_KINDS:
        raise FlySecError("Unknown label provenance kind")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise FlySecError("seed must be an integer in [0, 2**32)")
    target_fpr = finite_float(target_fpr, "target_fpr", 0, 1)
    started = time.perf_counter()
    events_hash, labels_hash = sha256_file(events_path), sha256_file(labels_path)
    brain = load_brain(brain_path, allow_synthetic=allow_synthetic)
    windows = load_windows(events_path, config, max_events=max_events, max_windows=max_windows)
    labels = load_labels(labels_path, windows)
    if events_hash != sha256_file(events_path) or labels_hash != sha256_file(labels_path):
        raise FlySecError("Input files changed while being read")
    splits = grouped_splits(labels, seed)
    raw = np.stack([window.features for window in windows])
    if len(raw) * 2 * len(brain.neuron_ids) * 8 > 256 * 1024 * 1024:
        raise FlySecError("Reservoir feature matrix would exceed 256 MiB; reduce neurons or training windows")
    y = np.asarray([label.label for label in labels], dtype=np.int64)
    groups = np.asarray([label.group_id for label in labels])
    raw_center, raw_scale = fit_scaler(np.log1p(raw[splits["train"]]).reshape(-1, len(FEATURE_NAMES)))
    normalized, clipped = normalize_raw(raw, raw_center, raw_scale)
    loading_seconds = time.perf_counter() - started
    with threadpool_limits(limits=1):
        encoding_started = time.perf_counter()
        fly_features = brain.encode(normalized)
        encoding_seconds = time.perf_counter() - encoding_started
        fit_started = time.perf_counter()
        fly_arrays, fly_scores, fly_selection = _fit_head(fly_features, y, splits, target_fpr, seed)
        fly_fit_seconds = time.perf_counter() - fit_started
        fit_started = time.perf_counter()
        baseline_arrays, baseline_scores, baseline_selection = _fit_head(
            normalized.reshape(len(normalized), -1), y, splits, target_fpr, seed)
        baseline_fit_seconds = time.perf_counter() - fit_started
    del fly_features
    arrays = {"raw_center": raw_center, "raw_scale": raw_scale}
    arrays.update({f"fly_{key}": value for key, value in fly_arrays.items()})
    arrays.update({f"baseline_{key}": value for key, value in baseline_arrays.items()})
    test = splits["test"]
    report: dict[str, Any] = {
        "research_only": True, "synthetic_brain": brain.synthetic, "label_kind": label_kind,
        "security_validation": "NOT ESTABLISHED", "score_semantics": "uncalibrated ranking score",
        "assumes_complete_windows": True, "target_validation_fpr": target_fpr,
        "split_counts": {
            name: {"windows": len(indices), "groups": len(set(groups[indices])),
                   "positives": int(np.sum(y[indices] == 1)), "negatives": int(np.sum(y[indices] == 0))}
            for name, indices in splits.items()
        },
        "fly": {name: metrics(y[indices], fly_scores[indices], fly_selection["threshold"])
                for name, indices in splits.items()},
        "baseline": {name: metrics(y[indices], baseline_scores[indices], baseline_selection["threshold"])
                     for name, indices in splits.items()},
        "selection": {"fly": fly_selection, "baseline": baseline_selection},
        "test_group_bootstrap": paired_group_bootstrap(
            y[test], groups[test], fly_scores[test], baseline_scores[test],
            fly_selection["threshold"], baseline_selection["threshold"], seed),
        "clipped_windows": {name: int(np.sum(clipped[indices] > 0)) for name, indices in splits.items()},
        "timing_seconds": {"load_window_normalize": loading_seconds,
                           "fly_encode_all_partitions": encoding_seconds,
                           "fly_head_selection_fit_score": fly_fit_seconds,
                           "baseline_head_selection_fit_score": baseline_fit_seconds},
        "environment": _environment(),
        "limitations": [
            "No biological advantage established; a direct linear baseline does not isolate topology",
            "No production ransomware detection accuracy established",
            "Synthetic labels or connectivity are plumbing tests only",
            "Validation FPR is an empirical selection constraint, not a deployment guarantee",
            "Group isolation cannot discover undeclared related recordings or cloned scenarios",
        ],
    }
    manifest = {
        "format": MODEL_FORMAT, "algorithm": ALGORITHM, "implementation_id": implementation_id(),
        "feature_schema": FEATURE_SCHEMA, "feature_names": list(FEATURE_NAMES),
        "window_config": asdict(config), "brain_id": brain.brain_id,
        "thresholds": {"fly": fly_selection["threshold"], "baseline": baseline_selection["threshold"]},
        "normalization": {"raw": "train-only log1p standardization", "clip": 8.0,
                          "readout": "train-only standardization"},
        "training": {"events_sha256": events_hash, "labels_sha256": labels_hash,
                     "seed": seed, "label_kind": label_kind, "grouping": "explicit group_id",
                     "assumes_complete_windows": True, "target_validation_fpr": target_fpr},
        "environment": _environment(), "research_only": True,
    }
    provisional = Model(brain, arrays, manifest)
    inference_started = time.perf_counter()
    with threadpool_limits(limits=1):
        replay_fly, replay_baseline, _ = provisional.score(raw[test])
    report["timing_seconds"]["test_both_models_numeric_inference"] = time.perf_counter() - inference_started
    if not (np.allclose(replay_fly, fly_scores[test], rtol=1e-10, atol=1e-12)
            and np.allclose(replay_baseline, baseline_scores[test], rtol=1e-10, atol=1e-12)):
        raise FlySecError("Portable readout replay disagrees with the fitted model")
    report["portable_replay_verified"] = True
    report["timing_seconds"]["total_before_artifact_write"] = time.perf_counter() - started
    report["peak_process_rss_bytes"] = peak_rss_bytes()
    report["memory_scope"] = "whole-process high-water RSS, not per-model incremental memory; null where unsupported"
    with new_directory(output) as temporary:
        shutil.copytree(brain_path, temporary / "brain")
        copied = load_brain(temporary / "brain", allow_synthetic=allow_synthetic)
        if copied.brain_id != brain.brain_id:
            raise FlySecError("Brain changed during training")
        np.savez_compressed(temporary / "weights.npz", **arrays)
        assignment = {int(index): name for name, indices in splits.items() for index in indices}
        with (temporary / "splits.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["window_id", "label", "group_id", "split"])
            for index, (window, label) in enumerate(zip(windows, labels)):
                writer.writerow([window.window_id, label.label, label.group_id, assignment[index]])
        write_json(temporary / "metrics.json", report)
        sealed = seal_manifest(temporary, manifest, sorted(MODEL_FILES), "model_id")
    return {"model_id": sealed["model_id"], "brain_id": brain.brain_id,
            "synthetic_brain": brain.synthetic, "label_kind": label_kind,
            "fly_test": report["fly"]["test"], "baseline_test": report["baseline"]["test"],
            "metrics_path": str(Path(output) / "metrics.json"), "research_only": True}


def load_model(path: str | Path, *, allow_synthetic: bool = False) -> Model:
    root = Path(path)
    manifest = verify_manifest(root, MODEL_FILES, "model_id")
    if (manifest.get("format") != MODEL_FORMAT or manifest.get("algorithm") != ALGORITHM
            or manifest.get("feature_schema") != FEATURE_SCHEMA
            or manifest.get("feature_names") != list(FEATURE_NAMES)):
        raise FlySecError("Unsupported model format or feature semantics")
    if manifest.get("implementation_id") != implementation_id():
        raise FlySecError("Model implementation fingerprint differs; use the original code or retrain")
    try:
        config = WindowConfig(**manifest["window_config"])
        config.validate()
    except (TypeError, KeyError) as exc:
        raise FlySecError("Invalid model window configuration") from exc
    brain = load_brain(root / "brain", allow_synthetic=allow_synthetic)
    if brain.brain_id != manifest.get("brain_id"):
        raise FlySecError("Wrong brain attached to model")
    arrays = load_arrays(root / "weights.npz", ARRAY_NAMES)
    sizes = {"raw": len(FEATURE_NAMES), "fly": 2 * len(brain.neuron_ids),
             "baseline": config.bins * len(FEATURE_NAMES)}
    for prefix, size in sizes.items():
        for name in ("center", "scale"):
            if arrays[f"{prefix}_{name}"].shape != (size,):
                raise FlySecError(f"Invalid {prefix} {name} dimensions")
        if np.any(arrays[f"{prefix}_scale"] <= 0):
            raise FlySecError("Nonpositive model normalization scale")
        if prefix != "raw":
            if (arrays[f"{prefix}_coef"].shape != (size,)
                    or arrays[f"{prefix}_intercept"].shape != (1,)):
                raise FlySecError("Invalid readout dimensions")
    if manifest.get("normalization", {}).get("clip") != 8.0:
        raise FlySecError("Unsupported clipping rule")
    for name in ("fly", "baseline"):
        finite_float(manifest.get("thresholds", {}).get(name), f"{name} threshold", 0, np.nextafter(1., np.inf))
    return Model(brain, arrays, manifest)


def analyze(events_path: str | Path, model_path: str | Path, output: str | Path, *,
            allow_synthetic: bool = False, complete_windows: bool = False,
            max_events: int = 1_000_000, max_windows: int = 100_000) -> dict[str, Any]:
    if not complete_windows:
        raise FlySecError("Confirm complete observed windows with --assume-complete-windows")
    started = time.perf_counter()
    model = load_model(model_path, allow_synthetic=allow_synthetic)
    event_hash = sha256_file(events_path)
    windows = load_windows(events_path, model.config, max_events=max_events, max_windows=max_windows)
    if event_hash != sha256_file(events_path):
        raise FlySecError("Events changed while being read")
    loading_seconds = time.perf_counter() - started
    reviewed = clipped_windows = 0
    inference_seconds = 0.0
    with new_text_file(output) as stream:
        for offset in range(0, len(windows), 64):
            batch = windows[offset:offset + 64]
            raw = np.stack([window.features for window in batch])
            tick = time.perf_counter()
            with threadpool_limits(limits=1):
                fly_scores, baseline_scores, clipping = model.score(raw)
            inference_seconds += time.perf_counter() - tick
            for index, window in enumerate(batch):
                flagged = bool(fly_scores[index] >= model.manifest["thresholds"]["fly"])
                reviewed += flagged
                clipped_windows += int(clipping[index] > 0)
                record = window.as_record(include_features=False)
                record.update({
                    "result": "review" if flagged else "not_flagged",
                    "suspicion_score": float(fly_scores[index]),
                    "review_threshold": model.manifest["thresholds"]["fly"],
                    "baseline_score": float(baseline_scores[index]),
                    "baseline_result": "review" if baseline_scores[index] >= model.manifest["thresholds"]["baseline"] else "not_flagged",
                    "baseline_threshold": model.manifest["thresholds"]["baseline"],
                    "model_id": model.manifest["model_id"], "brain_id": model.brain.brain_id,
                    "input_sha256": event_hash, "research_only": True,
                    "synthetic_brain": model.brain.synthetic,
                    "training_label_kind": model.manifest["training"]["label_kind"],
                    "assumes_complete_windows": True, "clipped_feature_values": int(clipping[index]),
                    "score_semantics": "uncalibrated ranking score; not ransomware probability",
                })
                stream.write(canonical_json(record).decode("utf-8") + "\n")
    return {"output": str(output), "windows": len(windows), "reviewed_windows": reviewed,
            "clipped_windows": clipped_windows, "model_id": model.manifest["model_id"],
            "synthetic_brain": model.brain.synthetic, "research_only": True,
            "load_and_window_seconds": loading_seconds,
            "both_models_inference_seconds": inference_seconds,
            "total_seconds": time.perf_counter() - started,
            "peak_process_rss_bytes": peak_rss_bytes()}
