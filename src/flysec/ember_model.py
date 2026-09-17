"""RAM-resident static-file reservoir, cached readouts and held-out evaluation.

A file's complete vector is held constant for a few numerical relaxation
steps. Those steps are not events, real time, or inferred malware behavior.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version as package_version
import csv
import io
import math
from pathlib import Path
import platform
import shutil
import sys
import time
import threading
from typing import Any, Iterator

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import __version__
from .brain import Brain, load_brain
from .ember_data import EmberDataset, load_dataset, temporal_split, dataset_manifest
from .runtime import Runtime, parallel_batches, training_memory_plan
from .ranking import ScoreRanking
from .ingest import RawDecoder
from .kernels import Workspace, backend as kernel_backend, tile_rows, warmup as warmup_kernel
from .ember_features import DIMENSION, ENCODER_ID, FILE_TYPES, file_type, iter_records, sample_sha, vectorize
from .io_utils import (FlySecError, canonical_json, finite_float, implementation_id,
                       load_arrays, new_directory, new_text_file, peak_rss_bytes,
                       read_json, seal_manifest, sha256_file, sha256_buffer, verify_manifest, write_json)

FORMAT = "flysec.ember2024-v3.model.v2"
ALGORITHM = "static-drive-leaky-tanh-mean-final-sgd-logistic.ram.v2"
FILES = {"weights.npz", "metrics.json", "splits.csv", "brain/manifest.json", "dataset-manifest.json"}
ARRAYS = {"raw_mean", "raw_scale", "fly_mean", "fly_scale", "fly_coef", "fly_intercept",
          "baseline_coef", "baseline_intercept", "input_rows", "input_values"}


def _integer(value: int, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise FlySecError(f"{name} must be an integer between {low} and {high}")
    return value


def _batches(indices: np.ndarray, size: int) -> Iterator[np.ndarray]:
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def _raw(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if (source.ndim != 2 or source.shape[1] != DIMENSION
            or not np.isfinite(source).all()
            or np.max(source, initial=0) > 1e20 or np.min(source, initial=0) < -1e20):
        raise FlySecError("Expected finite EMBER feature-v3 vectors with 2568 columns")
    # One working matrix, rather than separate abs/log/sign/product matrices.
    result = np.empty_like(source)
    np.abs(source, out=result)
    np.log1p(result, out=result)
    np.copysign(result, source, out=result)
    return result


def _standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = _raw(values)
    z -= mean
    z /= scale
    clipped = np.count_nonzero((z > 8) | (z < -8), axis=1)
    np.clip(z, -8, 8, out=z)
    return z, clipped


def _ordered_batches(indices: np.ndarray, size: int):
    """Sorted train/validation indices become zero-copy views where possible."""
    for batch in _batches(indices, size):
        if len(batch) and batch[-1] - batch[0] == len(batch) - 1:
            yield slice(int(batch[0]), int(batch[-1]) + 1), len(batch)
        else:
            yield batch, len(batch)


def _scale(array: np.ndarray, indices: np.ndarray, batch_size: int,
           transform: bool = False) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    for batch, _ in _ordered_batches(indices, batch_size):
        values = _raw(array[batch]) if transform else np.asarray(array[batch], dtype=np.float64)
        scaler.partial_fit(values)
    return scaler.mean_.copy(), np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_)


@dataclass
class StaticReservoir:
    brain: Brain
    input_map: sparse.csr_matrix
    rows: np.ndarray
    values: np.ndarray
    steps: int
    recurrent: sparse.csr_matrix
    kernel: str = "auto"
    neural_batch_size: int | None = None

    @classmethod
    def create(cls, brain: Brain, seed: int, steps: int, input_gain: float = .5):
        n = brain.weights.shape[0]
        generator = np.random.default_rng(seed)
        driven_count = max(8, math.ceil(n / 4))
        driven = generator.choice(n, driven_count, replace=False)
        # Every input column connects to four distinct driven neurons. Unlike
        # the eight-channel event adapter, no EMBER columns are silently lost.
        rows = np.stack([generator.choice(driven, 4, replace=False) for _ in range(DIMENSION)])
        values = generator.choice([-1., 1.], size=rows.shape) * input_gain / math.sqrt(4 * DIMENSION / driven_count)
        return cls.from_arrays(brain, rows, values, steps)

    @classmethod
    def from_arrays(cls, brain: Brain, rows: np.ndarray, values: np.ndarray, steps: int):
        _integer(steps, "steps", 2, 64)
        n = brain.weights.shape[0]
        if (rows.shape != (DIMENSION, 4) or rows.dtype.kind not in "iu"
                or values.shape != rows.shape or not np.isfinite(values).all()
                or np.any(rows < 0) or np.any(rows >= n) or np.any(values == 0)
                or np.max(np.abs(values)) > 10):
            raise FlySecError("Invalid static EMBER input projection")
        if np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0):
            raise FlySecError("Repeated neuron in an EMBER input column")
        columns = np.repeat(np.arange(DIMENSION), 4)
        matrix = sparse.coo_matrix((values.ravel(), (rows.ravel(), columns)), shape=(n, DIMENSION)).tocsr()
        recurrent = brain.weights.copy()
        for shared in (matrix, recurrent):
            shared.sum_duplicates()
            shared.sort_indices()
            for array in (shared.data, shared.indices, shared.indptr):
                array.flags.writeable = False
        return cls(brain, matrix, rows.astype(np.int32), values.astype(np.float64), steps, recurrent)

    def encode(self, normalized: np.ndarray) -> np.ndarray:
        return self.encode_all(normalized, batch_size=max(1, len(normalized)), workers=1)

    def encode_all(self, normalized: np.ndarray, *, batch_size: int, workers: int = 1,
                   output_dtype=np.float32, out: np.ndarray | None = None) -> np.ndarray:
        """Cache-sized inner tiles; one reusable workspace per outer worker."""
        if normalized.ndim != 2 or normalized.shape[1] != DIMENSION:
            raise FlySecError("Invalid normalized EMBER input")
        dtype = np.dtype(output_dtype)
        if dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise FlySecError("Reservoir output must be float32 or float64")
        selected = kernel_backend(self.kernel)
        tile = min(tile_rows(self.recurrent.shape[0], DIMENSION, self.neural_batch_size),
                   max(1, len(normalized)), batch_size)
        warmup_kernel(self, selected)
        shape = (len(normalized), 2 * self.recurrent.shape[0])
        if out is None:
            result = np.empty(shape, dtype=dtype)
        else:
            if out.shape != shape or out.dtype != dtype:
                raise FlySecError("Reservoir output buffer does not match the encoding shape")
            result = out
        local = threading.local()
        def encode_slice(start, end):
            # Validate bounded batches, not a full-corpus boolean temporary.
            if not np.isfinite(normalized[start:end]).all():
                raise FlySecError("Invalid normalized EMBER input")
            if not hasattr(local, 'workspace'):
                local.workspace = Workspace(self, tile, selected)
            for a in range(start, end, tile):
                b = min(end, a + tile)
                result[a:b] = local.workspace.encode(normalized[a:b])
        parallel_batches(len(normalized), batch_size, workers, encode_slice)
        return result


def choose_threshold(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    return ScoreRanking.create(y, scores).choose(target_fpr)


def classification_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    return ScoreRanking.create(y, scores).metrics(threshold)


def _head_score(raw: np.ndarray, neural: np.ndarray, arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    fly = neural.astype(np.float64)
    fly -= arrays["fly_mean"]
    fly /= arrays["fly_scale"]
    return (expit(fly @ arrays["fly_coef"] + arrays["fly_intercept"][0]),
            expit(raw @ arrays["baseline_coef"] + arrays["baseline_intercept"][0]))


def _cached_scores(features, cache, indices, arrays, batch_size):
    """Both matrices already contain their training-normalized RAM features."""
    scores = [np.empty(len(indices)), np.empty(len(indices))]
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start+batch_size]
        scores[0][start:start+len(batch)] = expit(cache[batch] @ arrays["fly_coef"] + arrays["fly_intercept"][0])
        scores[1][start:start+len(batch)] = expit(features[batch] @ arrays["baseline_coef"] + arrays["baseline_intercept"][0])
    return tuple(scores)


def _temperature(logits: np.ndarray, y: np.ndarray | None = None) -> float:
    """Validation-only scale so expit(logit/T) is not stuck at 0/1. Ranking AP is unchanged.

    Log-loss on separable SGD logits would sharpen further (T<1). Use the 95th
    percentile of |logit| so typical scores sit in the interior of (0, 1).
    """
    del y
    finite = np.asarray(logits, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2:
        return 1.0
    spread = float(np.quantile(np.abs(finite), 0.95))
    if not math.isfinite(spread) or spread <= 0:
        return 1.0
    return max(1.0, spread / 6.0)


def _fit_heads(features, cache, y, train, validation, arrays, *, epochs, batch_size, seed, alpha, workers=1):
    """Independent heads in parallel; same seeded row order, no shared model mutation.

    The input matrices are prepared once. Neither log1p nor standardization is
    repeated here, and no epoch reads from a file or constructs a disk cache.
    """
    count = np.bincount(y[train], minlength=2)
    weights = len(train) / (2 * count)

    def fit_one(name, matrix):
        model = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha,
                              learning_rate="optimal", average=True, random_state=seed)
        generator = np.random.default_rng(seed)
        best, selected, coef, intercept = -np.inf, 0, None, None
        history = []
        for epoch in range(epochs):
            for batch in _batches(generator.permutation(train), batch_size):
                model.partial_fit(matrix[batch], y[batch], classes=np.array([0, 1]), sample_weight=weights[y[batch]])
            predictions = np.empty(len(validation))
            start = 0
            for batch, size in _ordered_batches(validation, batch_size):
                predictions[start:start+size] = expit(matrix[batch] @ model.coef_[0] + model.intercept_[0])
                start += size
            ap = float(average_precision_score(y[validation], predictions))
            history.append(ap)
            if ap > best:
                best, selected = ap, epoch+1
                coef, intercept = model.coef_[0].copy(), model.intercept_.copy()
        logits = matrix[validation] @ coef + float(intercept[0])
        scale = _temperature(logits, y[validation])
        coef = coef / scale
        intercept = intercept / scale
        return name, coef, intercept, selected, history, scale

    jobs = [("fly", cache), ("baseline", features)] if cache is not None else [("baseline", features)]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="flysec-head") as pool:
            futures = [pool.submit(fit_one, *job) for job in jobs]
            results = [f.result() for f in futures]
    else:
        results = [fit_one(*job) for job in jobs]
    history = [{"epoch": epoch+1} for epoch in range(epochs)]
    selected = {}
    temperatures = {}
    for name, coef, intercept, epoch, scores, scale in results:
        arrays[f"{name}_coef"], arrays[f"{name}_intercept"] = coef, intercept
        selected[name] = epoch
        temperatures[name] = scale
        for row, ap in zip(history, scores):
            row[name + "_validation_average_precision"] = ap
    return {"epochs": history, "selected_epoch": selected, "logit_temperature": temperatures,
            "method": "same minibatch order and epoch budget; best validation AP selected separately; validation temperature baked into coefficients"}


def _stream_tile(neurons: int) -> int:
    """Keep one encode tile under ~1.5 GiB of neuron-major work arrays."""
    cap = int((1.5 * 1024 ** 3) // max(48 * neurons, 1))
    return int(max(8, min(256, cap)))


def _encode_rows(reservoir, normalized, indices, *, workers: int) -> np.ndarray:
    if len(indices) == 0:
        return np.empty((0, 2 * reservoir.recurrent.shape[0]), dtype=np.float64)
    order = np.argsort(indices)
    rows = indices[order]
    encoded = reservoir.encode_all(normalized[rows], batch_size=max(8, min(2048, len(rows))),
                                   workers=max(1, workers), output_dtype=np.float64)
    out = np.empty_like(encoded)
    out[order] = encoded
    return out


def _fit_fly_stream(reservoir, normalized, y, train, validation, arrays, *,
                    epochs, batch_size, seed, alpha, workers, prefix="fly_full"):
    """SGD readout without a rows×2n neural cache. Re-encodes each pass."""
    count = np.bincount(y[train], minlength=2)
    weights = len(train) / (2 * count)
    reservoir.neural_batch_size = min(reservoir.neural_batch_size or _stream_tile(reservoir.recurrent.shape[0]),
                                      _stream_tile(reservoir.recurrent.shape[0]))
    scaler = StandardScaler()
    print(f"flysec: full-brain scaler pass, {len(train)} files, {reservoir.recurrent.shape[0]} neurons",
          file=sys.stderr, flush=True)
    for start in range(0, len(train), batch_size):
        batch = train[start:start + batch_size]
        scaler.partial_fit(_encode_rows(reservoir, normalized, batch, workers=workers))
    mean = scaler.mean_.copy()
    scale = np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_)
    arrays[f"{prefix}_mean"], arrays[f"{prefix}_scale"] = mean, scale
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha,
                          learning_rate="optimal", average=True, random_state=seed)
    generator = np.random.default_rng(seed)
    best, selected, coef, intercept = -np.inf, 0, None, None
    history = []
    for epoch in range(epochs):
        print(f"flysec: full-brain readout epoch {epoch + 1}/{epochs}", file=sys.stderr, flush=True)
        for batch in _batches(generator.permutation(train), batch_size):
            neural = _encode_rows(reservoir, normalized, batch, workers=workers)
            neural -= mean
            neural /= scale
            model.partial_fit(neural, y[batch], classes=np.array([0, 1]), sample_weight=weights[y[batch]])
        predictions = np.empty(len(validation))
        for start in range(0, len(validation), batch_size):
            sl = validation[start:start + batch_size]
            neural = _encode_rows(reservoir, normalized, sl, workers=workers)
            neural -= mean
            neural /= scale
            predictions[start:start + len(sl)] = expit(neural @ model.coef_[0] + model.intercept_[0])
        ap = float(average_precision_score(y[validation], predictions))
        history.append(ap)
        if ap > best:
            best, selected = ap, epoch + 1
            coef, intercept = model.coef_[0].copy(), model.intercept_.copy()
    logits = np.empty(len(validation))
    for start in range(0, len(validation), batch_size):
        sl = validation[start:start + batch_size]
        neural = _encode_rows(reservoir, normalized, sl, workers=workers)
        neural -= mean
        neural /= scale
        logits[start:start + len(sl)] = neural @ coef + float(intercept[0])
    temp = _temperature(logits)
    coef = coef / temp
    intercept = intercept / temp
    arrays[f"{prefix}_coef"], arrays[f"{prefix}_intercept"] = coef, intercept
    scores = expit(logits / temp)
    return {"epochs": history, "selected_epoch": selected, "logit_temperature": temp,
            "scores": scores, "method": "streamed reservoir encode; no rows-by-neurons cache"}


def _normalize_inputs(features, train, arrays, *, batch_size, workers, out=None):
    # All data in the official train partition, including the future validation
    # block, is transformed label-independently. Statistics use fit rows ONLY.
    if out is None:
        normalized = np.empty(features.shape, dtype=np.float64)
    else:
        if out.shape != features.shape or out.dtype != np.float64:
            raise FlySecError("Normalized input buffer does not match the feature matrix")
        normalized = out
    parallel_batches(len(features), batch_size, workers,
                     lambda a, b: normalized.__setitem__(slice(a, b), _raw(features[a:b])))
    arrays["raw_mean"], arrays["raw_scale"] = _scale(normalized, train, batch_size)
    def scale_slice(a, b):
        normalized[a:b] -= arrays["raw_mean"]
        normalized[a:b] /= arrays["raw_scale"]
        np.clip(normalized[a:b], -8, 8, out=normalized[a:b])
    parallel_batches(len(features), batch_size, workers, scale_slice)
    normalized.flags.writeable = False
    return normalized


def _normalize_neural(cache, train, arrays, *, batch_size, workers):
    arrays["fly_mean"], arrays["fly_scale"] = _scale(cache, train, batch_size)
    # Training writes rounded float32 neural values directly into a float64
    # cache, then normalizes that same allocation in place. No second corpus.
    normalized = cache if cache.dtype == np.float64 and cache.flags.writeable else np.empty(cache.shape, dtype=np.float64)
    def scale_slice(a, b):
        if normalized is not cache:
            normalized[a:b] = cache[a:b]
        normalized[a:b] -= arrays["fly_mean"]
        normalized[a:b] /= arrays["fly_scale"]
    parallel_batches(len(cache), batch_size, workers, scale_slice)
    normalized.flags.writeable = False
    return normalized


@dataclass
class EmberModel:
    manifest: dict
    arrays: dict
    reservoir: StaticReservoir
    lightgbm: Any = None
    native_threads: int = 1
    full_reservoir: StaticReservoir | None = None

    def score(self, vectors: np.ndarray) -> dict[str, np.ndarray]:
        return score_vectors(self, vectors, batch_size=max(8, min(2048, len(vectors))),
                             workers=1, threads=self.native_threads)


def score_vectors(model: EmberModel, vectors: np.ndarray, *, batch_size: int,
                  workers: int, threads: int) -> dict[str, np.ndarray]:
    """Parallel neural scoring, then one native LightGBM prediction stage.

    No Booster is shared across Python workers, but its presence no longer
    serializes the independent neural workload. Each phase has one thread owner.
    """
    count, reservoir = len(vectors), model.reservoir
    raw = np.empty((count, DIMENSION), dtype=np.float64)
    result = {key: np.empty(count, dtype=np.float64) for key in ('fly', 'baseline', 'clipped')}
    selected = kernel_backend(reservoir.kernel)
    tile = min(tile_rows(reservoir.recurrent.shape[0], DIMENSION, reservoir.neural_batch_size),
               batch_size, max(1, count))
    warmup_kernel(reservoir, selected)
    local = threading.local()
    def score_slice(a, b):
        z, clipped = _standardize(vectors[a:b], model.arrays['raw_mean'], model.arrays['raw_scale'])
        raw[a:b] = z
        result['clipped'][a:b] = clipped
        result['baseline'][a:b] = expit(z @ model.arrays['baseline_coef'] + model.arrays['baseline_intercept'][0])
        if not hasattr(local, 'workspace'):
            local.workspace = Workspace(reservoir, tile, selected)
        for start in range(a, b, tile):
            end = min(b, start + tile)
            neural = local.workspace.encode(raw[start:end]).astype(np.float64)
            neural -= model.arrays['fly_mean']
            neural /= model.arrays['fly_scale']
            result['fly'][start:end] = expit(neural @ model.arrays['fly_coef'] + model.arrays['fly_intercept'][0])
    with threadpool_limits(limits=1):
        parallel_batches(count, batch_size, workers, score_slice)
    if model.full_reservoir is not None:
        full = model.full_reservoir
        result["fly_full"] = np.empty(count, dtype=np.float64)
        mean, scale = model.arrays["fly_full_mean"], model.arrays["fly_full_scale"]
        coef, intercept = model.arrays["fly_full_coef"], model.arrays["fly_full_intercept"]
        encode_workers = 1 if full.recurrent.shape[0] > 8192 else workers
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            neural = full.encode_all(raw[start:end], batch_size=end - start, workers=encode_workers,
                                     output_dtype=np.float64)
            neural -= mean
            neural /= scale
            result["fly_full"][start:end] = expit(neural @ coef + intercept[0])
    if model.lightgbm is not None:
        # One Booster, one native prediction call, outside the outer worker pool.
        with threadpool_limits(limits=threads):
            result['lightgbm'] = model.lightgbm.predict(raw.astype(np.float32), num_threads=threads)
    return result


def load_ember_model(path: str | Path, *, allow_synthetic_brain: bool = False,
                     allow_synthetic_data: bool = False) -> EmberModel:
    root = Path(path)
    peek = read_json(root / "manifest.json")
    if peek.get("format") != FORMAT:
        raise FlySecError("Expected an EMBER2024 feature-v3 RAM model; retrain older model artifacts with this release")
    extra = {"lightgbm.txt"} if peek.get("lightgbm") else set()
    if peek.get("brain_full_id"):
        extra.update({"brain_full/manifest.json", "brain_full/graph.npz",
                      "brain_full/input.npz", "brain_full/neurons.json"})
    manifest = verify_manifest(root, FILES | extra, "model_id")
    if (manifest.get("format") != FORMAT or manifest.get("algorithm") != ALGORITHM
            or manifest.get("encoder_id") != ENCODER_ID or manifest.get("feature_dimension") != DIMENSION):
        raise FlySecError("Expected an EMBER2024 feature-v3 model; feature-v2 models must be retrained")
    if manifest.get("implementation_id") != implementation_id():
        raise FlySecError("Model implementation fingerprint differs; use its original release or retrain")
    kind = manifest.get("training_data_kind")
    if kind not in {"ember2024", "synthetic_test_fixture"}:
        raise FlySecError("Invalid training_data_kind")
    if kind == "synthetic_test_fixture" and not allow_synthetic_data:
        raise FlySecError("Synthetic-trained EMBER model refused; use --allow-synthetic-data only for tests")
    brain = load_brain(root / "brain", allow_synthetic=allow_synthetic_brain)
    if brain.brain_id != manifest.get("brain_id"):
        raise FlySecError("Embedded brain identity mismatch")
    expected = set(ARRAYS)
    if peek.get("brain_full_id"):
        expected.update({"fly_full_mean", "fly_full_scale", "fly_full_coef", "fly_full_intercept",
                         "input_rows_full", "input_values_full"})
    arrays = load_arrays(root / "weights.npz", expected)
    n = brain.weights.shape[0]
    shapes = {"raw_mean": (DIMENSION,), "raw_scale": (DIMENSION,),
              "fly_mean": (2*n,), "fly_scale": (2*n,), "fly_coef": (2*n,),
              "fly_intercept": (1,), "baseline_coef": (DIMENSION,), "baseline_intercept": (1,)}
    for key, expected_shape in shapes.items():
        if arrays[key].shape != expected_shape:
            raise FlySecError(f"Invalid EMBER model array: {key}")
    if np.any(arrays["raw_scale"] < 1e-8) or np.any(arrays["fly_scale"] < 1e-8):
        raise FlySecError("Invalid EMBER normalization scale")
    has_full = bool(peek.get("brain_full_id"))
    has_lgb = bool(peek.get("lightgbm"))
    for name in ("fly", "baseline") + (("lightgbm",) if has_lgb else ()) + (("fly_full",) if has_full else ()):
        finite_float(manifest["thresholds"][name], "threshold", 0, float(np.nextafter(1., np.inf)))
    if manifest.get("feature_version") != 3 or manifest.get("dataset") != "EMBER2024":
        raise FlySecError("Wrong model dataset or feature version")
    points = manifest.get("operating_points")
    if not isinstance(points, dict) or set(points) != {"0.01", "0.001", "0.0001"}:
        raise FlySecError("Missing validation-selected operating points")
    names = {"fly", "baseline"} | ({"lightgbm"} if has_lgb else set()) | ({"fly_full"} if has_full else set())
    for values in points.values():
        if not isinstance(values, dict) or set(values) != names:
            raise FlySecError("Invalid operating-point model names")
        for value in values.values():
            finite_float(value, "operating threshold", 0, float(np.nextafter(1., np.inf)))
    reservoir = StaticReservoir.from_arrays(brain, arrays["input_rows"], arrays["input_values"], manifest["steps"])
    execution = manifest.get("execution", {})
    reservoir.neural_batch_size = execution.get("neural_batch_size")
    # Portable scoring uses the currently installed backend; arithmetic and
    # input identities are fixed regardless of this performance choice.
    lightgbm = None
    if has_lgb:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise FlySecError('This model needs the optional dependency: pip install ".[ember]"') from exc
        lightgbm = lgb.Booster(model_file=str(root / "lightgbm.txt"))
        if lightgbm.num_feature() != DIMENSION:
            raise FlySecError("LightGBM feature dimension mismatch")
    full_reservoir = None
    if has_full:
        full_brain = load_brain(root / "brain_full", allow_synthetic=allow_synthetic_brain)
        if full_brain.brain_id != manifest.get("brain_full_id"):
            raise FlySecError("Embedded full-brain identity mismatch")
        n_full = full_brain.weights.shape[0]
        for key, expected_shape in (("fly_full_mean", (2 * n_full,)), ("fly_full_scale", (2 * n_full,)),
                                    ("fly_full_coef", (2 * n_full,)), ("fly_full_intercept", (1,))):
            if arrays[key].shape != expected_shape:
                raise FlySecError(f"Invalid EMBER model array: {key}")
        full_reservoir = StaticReservoir.from_arrays(
            full_brain, arrays["input_rows_full"], arrays["input_values_full"], manifest["steps"])
        full_reservoir.kernel = "numpy" if n_full > 8192 else kernel_backend(execution.get("kernel", "auto"))
        full_reservoir.neural_batch_size = _stream_tile(n_full)
    return EmberModel(manifest, arrays, reservoir, lightgbm, full_reservoir=full_reservoir)


def _partition_scores(model: EmberModel, dataset: EmberDataset, batch_size: int, partition: str, workers: int = 1) -> dict:
    result = score_vectors(model, dataset.arrays[partition]["features"], batch_size=batch_size,
                           workers=workers, threads=model.native_threads)
    return {key: value for key, value in result.items() if key != "clipped"}


def _write_split_audit(root, dataset, train, validation):
    assignment = np.full(len(dataset.arrays["train"]["labels"]), "train", dtype="U10")
    assignment[validation] = "validation"
    with (root / "splits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sha256", "official_split", "source_row", "first_submission_date", "collection_week", "used_as"])
        from datetime import date
        for split, arrays in dataset.arrays.items():
            for i in range(len(arrays["labels"])):
                writer.writerow([arrays["sha256"][i].tobytes().hex(), split, int(arrays["rows"][i]),
                                 int(arrays["submitted"][i]), date.fromordinal(int(arrays["weeks"][i])).isoformat(),
                                 str(assignment[i]) if split == "train" else "held_out_" + split])


def train_ember(dataset_path: str | Path | EmberDataset, brain_path: str | Path, output: str | Path, *,
                seed: int = 42, steps: int = 8, epochs: int = 8, batch_size: int = 2048,
                alpha: float = .0001, target_fpr: float = .001, validation_fraction: float = .2,
                validation_after: str | None = None, lightgbm: bool = False,
                lgbm_estimators: int = 300, lgbm_leaves: int = 31, lgbm_learning_rate: float = .05,
                lgbm_stopping: int = 20, lgbm_min_child_samples: int = 20, lgbm_subsample: float = 1.0,
                allow_synthetic_brain: bool = False, allow_synthetic_data: bool = False,
                workers: int | None = None, threads: int | None = None,
                memory_budget_gib: float | None = None, kernel: str = "auto",
                neural_batch_size: int | None = None, brain_full_path: str | Path | None = None,
                full_epochs: int | None = None, disk_cache: str | Path | None = None) -> dict:
    _integer(seed, "seed", 0, 2**32-1)
    _integer(steps, "steps", 2, 64)
    _integer(epochs, "epochs", 1, 100)
    _integer(batch_size, "batch_size", 8, 65536)
    alpha = finite_float(alpha, "alpha", 1e-8, 1)
    target_fpr = finite_float(target_fpr, "target_fpr", 0, .5)
    _integer(lgbm_estimators, "lgbm_estimators", 10, 5000)
    _integer(lgbm_leaves, "lgbm_leaves", 8, 255)
    lgbm_learning_rate = finite_float(lgbm_learning_rate, "lgbm_learning_rate", 1e-4, 1)
    _integer(lgbm_stopping, "lgbm_stopping", 5, 200)
    _integer(lgbm_min_child_samples, "lgbm_min_child_samples", 5, 1000)
    lgbm_subsample = finite_float(lgbm_subsample, "lgbm_subsample", .1, 1)
    started = time.perf_counter()
    brain = load_brain(brain_path, allow_synthetic=allow_synthetic_brain)
    brain_full = None
    if brain_full_path is not None:
        brain_full = load_brain(brain_full_path, allow_synthetic=allow_synthetic_brain)
        if brain_full.brain_id == brain.brain_id:
            raise FlySecError("--brain-full must be a different graph from --brain")
    selected_kernel = kernel_backend(kernel)
    selected_tile = tile_rows(brain.weights.shape[0], DIMENSION, neural_batch_size)
    if full_epochs is None:
        full_epochs = min(8, epochs)
    else:
        _integer(full_epochs, "full_epochs", 1, 100)
    lgb = None
    if lightgbm:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise FlySecError('Install optional LightGBM with: pip install ".[ember]"') from exc
    runtime = Runtime.create(workers, threads, memory_budget_gib)
    if isinstance(dataset_path, EmberDataset):
        if dataset_path.manifest["data_kind"] == "synthetic_test_fixture" and not allow_synthetic_data:
            raise FlySecError("Synthetic EMBER data requires --allow-synthetic-data")
        context = nullcontext(dataset_path)
    else:
        # Fail before loading the large arrays when the total job cannot fit.
        m = dataset_manifest(dataset_path, allow_synthetic=allow_synthetic_data)
        byte_count = sum((Path(dataset_path) / name).stat().st_size for name in m["files"])
        preflight = training_memory_plan(m["partitions"]["train"]["samples"], byte_count, brain.weights.shape[0],
                                        workers=runtime.workers, batch_size=batch_size, lightgbm=lightgbm, neural_batch_size=neural_batch_size)
        runtime.check(preflight["estimated_peak_bytes"], stage="training preflight")
        context = load_dataset(dataset_path, allow_synthetic=allow_synthetic_data, memory_budget_gib=memory_budget_gib)
    with context as dataset, new_directory(output) as root:
        phases = {"load_seconds": time.perf_counter()-started}
        data = dataset.arrays["train"]
        n_rows, n_neurons = len(data["labels"]), brain.weights.shape[0]
        disk_root = Path(disk_cache) if disk_cache is not None else None
        disk_neural = False
        if disk_root is not None:
            disk_root.mkdir(parents=True, exist_ok=True)
            neural_on_disk = n_rows * 2 * n_neurons * 8 <= 80 * 1024 ** 3
            plan = training_memory_plan(n_rows, dataset.nbytes, n_neurons, workers=runtime.workers,
                                        batch_size=batch_size, lightgbm=lightgbm,
                                        neural_batch_size=neural_batch_size, stream_neural=not neural_on_disk)
            # Memmap lives on disk; do not count those arrays against RAM.
            if neural_on_disk:
                plan["components_bytes"]["standardized_neural_features_float64"] = 0
                plan["components_bytes"]["normalized_inputs_float64"] = 0
                plan["estimated_peak_bytes"] = int(sum(plan["components_bytes"].values()) * 1.15)
            memory = runtime.check(plan["estimated_peak_bytes"], resident_bytes=dataset.nbytes, stage="training disk cache")
            stream_neural = not neural_on_disk
            disk_neural = neural_on_disk
        else:
            plan = training_memory_plan(n_rows, dataset.nbytes, n_neurons, workers=runtime.workers,
                                        batch_size=batch_size, lightgbm=lightgbm, neural_batch_size=neural_batch_size)
            reclaimed = int(data["features"].nbytes)
            stream_plan = training_memory_plan(n_rows, max(0, dataset.nbytes - reclaimed), n_neurons,
                                               workers=runtime.workers, batch_size=batch_size, lightgbm=lightgbm,
                                               neural_batch_size=neural_batch_size, stream_neural=True)
            try:
                memory = runtime.check(plan["estimated_peak_bytes"], resident_bytes=dataset.nbytes, stage="training")
                stream_neural = False
            except FlySecError:
                memory = runtime.check(stream_plan["estimated_peak_bytes"],
                                       resident_bytes=max(0, dataset.nbytes - reclaimed),
                                       stage="training streamed reservoir")
                plan = stream_plan
                stream_neural = True
        memory["plan"] = plan
        memory["disk_cache"] = None if disk_root is None else str(disk_root)
        train, validation, split_info = temporal_split(data["weeks"], data["labels"],
                                                       validation_fraction, validation_after)
        reservoir = StaticReservoir.create(brain, seed, steps)
        reservoir.kernel = selected_kernel
        reservoir.neural_batch_size = selected_tile if not stream_neural else _stream_tile(brain.weights.shape[0])
        arrays = {"input_rows": reservoir.rows, "input_values": reservoir.values}
        # The sparse/ufunc stages parallelize over independent files. Each
        # worker gets one native thread to avoid W workers x T BLAS threads.
        with threadpool_limits(limits=1):
            stage = time.perf_counter()
            norm_out = None
            neural_out = None
            if disk_root is not None:
                norm_out = np.lib.format.open_memmap(disk_root / "normalized.npy", mode="w+",
                                                     dtype=np.float64, shape=data["features"].shape)
                if disk_neural:
                    neural_out = np.lib.format.open_memmap(
                        disk_root / "neural.npy", mode="w+", dtype=np.float64,
                        shape=(n_rows, 2 * n_neurons))
            normalized = _normalize_inputs(data["features"], train, arrays, batch_size=batch_size,
                                           workers=runtime.workers, out=norm_out)
            phases["input_normalization_seconds"] = time.perf_counter()-stage
            if stream_neural or disk_root is not None:
                data["features"] = np.empty((0, DIMENSION), dtype=np.float32)
                import gc
                gc.collect()
            if stream_neural:
                stage = time.perf_counter()
                history = _fit_heads(normalized, None, data["labels"], train, validation, arrays,
                                     epochs=epochs, batch_size=batch_size, seed=seed, alpha=alpha,
                                     workers=runtime.workers)
                fly_run = _fit_fly_stream(reservoir, normalized, data["labels"], train, validation, arrays,
                                          epochs=epochs, batch_size=batch_size, seed=seed, alpha=alpha,
                                          workers=runtime.workers, prefix="fly")
                for row, ap in zip(history["epochs"], fly_run["epochs"]):
                    row["fly_validation_average_precision"] = ap
                history["selected_epoch"]["fly"] = fly_run["selected_epoch"]
                history["logit_temperature"]["fly"] = fly_run["logit_temperature"]
                fly_v = fly_run["scores"]
                direct_v = expit(normalized[validation] @ arrays["baseline_coef"] + arrays["baseline_intercept"][0])
                phases["readout_training_seconds"] = time.perf_counter() - stage
                phases["streamed_reservoir"] = True
            else:
                stage = time.perf_counter()
                cache = reservoir.encode_all(normalized, batch_size=batch_size, workers=runtime.workers,
                                             output_dtype=np.float64, out=neural_out)
                phases["reservoir_seconds"] = time.perf_counter()-stage
                stage = time.perf_counter()
                neural = _normalize_neural(cache, train, arrays, batch_size=batch_size, workers=runtime.workers)
                del cache
                phases["neural_normalization_seconds"] = time.perf_counter()-stage
                stage = time.perf_counter()
                history = _fit_heads(normalized, neural, data["labels"], train, validation, arrays,
                                     epochs=epochs, batch_size=batch_size, seed=seed, alpha=alpha, workers=runtime.workers)
                fly_v, direct_v = _cached_scores(normalized, neural, validation, arrays, batch_size)
                phases["readout_training_seconds"] = time.perf_counter()-stage
                del neural
        validation_scores = {"fly": fly_v, "baseline": direct_v}
        full_history = None
        if brain_full is not None:
            stage = time.perf_counter()
            full_kernel = "numpy" if brain_full.weights.shape[0] > 8192 else selected_kernel
            full_reservoir = StaticReservoir.create(brain_full, seed, steps)
            full_reservoir.kernel = full_kernel
            full_reservoir.neural_batch_size = _stream_tile(brain_full.weights.shape[0])
            arrays["input_rows_full"] = full_reservoir.rows
            arrays["input_values_full"] = full_reservoir.values
            encode_workers = 1 if brain_full.weights.shape[0] > 8192 else runtime.workers
            with threadpool_limits(limits=1):
                full_history = _fit_fly_stream(
                    full_reservoir, normalized, data["labels"], train, validation, arrays,
                    epochs=full_epochs, batch_size=batch_size, seed=seed, alpha=alpha,
                    workers=encode_workers, prefix="fly_full")
            validation_scores["fly_full"] = full_history["scores"]
            phases["full_brain_seconds"] = time.perf_counter() - stage
        rankings = {name: ScoreRanking.create(data["labels"][validation], value)
                    for name, value in validation_scores.items()}
        thresholds = {name: rank.choose(target_fpr) for name, rank in rankings.items()}
        booster = None
        if lgb is not None:
            # Optional stronger baseline, with the same input information and
            # split. This opt-in stage materializes train/validation matrices.
            def dense_normalized(indices):
                result = np.empty((len(indices), DIMENSION), dtype=np.float32)
                for offset in range(0, len(indices), batch_size):
                    selected = indices[offset:offset+batch_size]
                    result[offset:offset+len(selected)] = normalized[selected]
                return result
            stage = time.perf_counter()
            x_train = dense_normalized(train)
            x_val = dense_normalized(validation)
            classifier = lgb.LGBMClassifier(n_estimators=lgbm_estimators, num_leaves=lgbm_leaves,
                                            learning_rate=lgbm_learning_rate, min_child_samples=lgbm_min_child_samples,
                                            subsample=lgbm_subsample, subsample_freq=1 if lgbm_subsample < 1 else 0,
                                            colsample_bytree=min(1.0, lgbm_subsample),
                                            random_state=seed, n_jobs=runtime.threads, verbosity=-1,
                                            deterministic=True, force_col_wise=True)
            classifier.fit(x_train, data["labels"][train], eval_set=[(x_val, data["labels"][validation])],
                           eval_metric="auc", callbacks=[lgb.early_stopping(lgbm_stopping, verbose=False)])
            booster = classifier.booster_
            validation_scores["lightgbm"] = booster.predict(x_val, num_threads=runtime.threads)
            rankings["lightgbm"] = ScoreRanking.create(data["labels"][validation], validation_scores["lightgbm"])
            thresholds["lightgbm"] = rankings["lightgbm"].choose(target_fpr)
            booster.save_model(str(root / "lightgbm.txt"))
            del x_train, x_val, classifier
            phases["lightgbm_seconds"] = time.perf_counter()-stage
        del normalized
        operating_points = {
            str(budget): {name: rank.choose(budget) for name, rank in rankings.items()}
            for budget in (.01, .001, .0001)
        }
        val_negatives = int(np.sum(data["labels"][validation] == 0))
        warnings = []
        if target_fpr < 1/val_negatives:
            warnings.append("Validation benign count cannot resolve the requested nonzero FPR; zero observed FPs is not a guarantee.")
        if not lightgbm:
            warnings.append("No tree baseline was run. Direct logistic comparison alone does not establish practical or biological superiority.")
        if brain.synthetic or dataset.manifest["data_kind"] == "synthetic_test_fixture":
            warnings.append("Artificial graph and/or generated records: plumbing validation only, not an EMBER benchmark.")
        manifest = {
            "format": FORMAT, "algorithm": ALGORITHM, "version": __version__,
            "implementation_id": implementation_id(), "encoder_id": ENCODER_ID,
            "feature_dimension": DIMENSION, "feature_version": 3, "dataset": "EMBER2024", "brain_id": brain.brain_id,
            "brain_full_id": None if brain_full is None else brain_full.brain_id,
            "training_dataset_id": dataset.manifest["dataset_id"],
            "training_data_kind": dataset.manifest["data_kind"], "synthetic_brain": brain.synthetic,
            "steps": steps, "seed": seed, "thresholds": thresholds, "lightgbm": lightgbm,
            "operating_points": operating_points, "operating_point_source": "validation only",
            "normalization": "training-only signed log1p, mean/std, clipped at +/-8; signed hash features retained",
            "input_projection": "each of 2568 columns -> four driven neurons; 25% of neurons (minimum 8); no event input map used",
            "state_policy": "zero reset per independent file; static input held constant during relaxation",
            "execution": {"storage": "RAM only", "workers": runtime.workers, "native_threads": runtime.threads,
                          "normalized_dtype": "float64", "neural_boundary_dtype": "float32",
                          "normalized_inputs_cached": True, "normalized_neural_features_cached": not stream_neural,
                          "disk_spill": False, "kernel": reservoir.kernel,
                          "neural_batch_size": reservoir.neural_batch_size,
                          "kernel_precision": "float64, no fastmath; float32 readout boundary",
                          "neural_cache_inplace": True, "scheduler": "contiguous worker shards"},
            "training": {"epochs": epochs, "batch_size": batch_size, "alpha": alpha, "target_fpr": target_fpr,
                         "class_weights": "inverse training class frequency", "validation": split_info,
                         "selection": history, "dataset_sampling": dataset.manifest["sampling"],
                         "lightgbm_hyperparameters": None if not lightgbm else {
                             "n_estimators": lgbm_estimators, "num_leaves": lgbm_leaves,
                             "learning_rate": lgbm_learning_rate, "early_stopping": lgbm_stopping,
                             "min_child_samples": lgbm_min_child_samples, "subsample": lgbm_subsample},
                         "full_brain": None if brain_full is None else {
                             "neurons": int(brain_full.weights.shape[0]),
                             "edges": int(brain_full.weights.nnz),
                             "epochs": full_epochs,
                             "selected_epoch": full_history["selected_epoch"],
                             "logit_temperature": full_history["logit_temperature"],
                             "validation_average_precision": full_history["epochs"],
                             "encoding": "streamed tiles; no rows-by-neurons cache"}},
            "score_semantics": "uncalibrated static-malware ranking score; not a ransomware or behavior probability",
            "warnings": warnings, "python": platform.python_version(),
            "dependencies": {name: package_version(name) for name in
                             ("numpy", "scipy", "scikit-learn", "threadpoolctl") + (("lightgbm",) if lightgbm else ()) + (("numba",) if reservoir.kernel == "numba" else ())},
        }
        # Fitting is a separate operation from holdout evaluation. Test and
        # challenge vectors are not encoded or scored by this command.
        report = {
            "task": "static-file malicious/benign classification", "dataset": "EMBER2024 feature version 3",
            "training_dataset_id": dataset.manifest["dataset_id"],
            "training_data_kind": dataset.manifest["data_kind"], "synthetic_brain": brain.synthetic,
            "split": split_info,
            "validation": {name: rank.metrics(thresholds[name]) for name, rank in rankings.items()},
            "operating_points": {
                budget: {name: rank.metrics(values[name]) for name, rank in rankings.items()}
                for budget, values in operating_points.items()
            },
            "validation_fpr_resolution": 1 / val_negatives,
            "holdouts_evaluated": False,
            "execution_memory": memory, "phase_seconds": phases,
            "total_seconds": time.perf_counter()-started, "peak_process_rss_bytes": peak_rss_bytes(),
            "warnings": warnings,
            "limits": ["Exact SHA deduplication, not family-held-out evaluation", "Historical benchmark, not current-production efficacy",
                       "No benefit unique to biological topology established without matched topology controls"],
        }
        np.savez_compressed(root / "weights.npz", **arrays)
        write_json(root / "metrics.json", report)
        write_json(root / "dataset-manifest.json", dataset.manifest)
        _write_split_audit(root, dataset, train, validation)
        shutil.copytree(brain_path, root / "brain")
        extra = {"lightgbm.txt"} if lightgbm else set()
        if brain_full is not None:
            shutil.copytree(brain_full_path, root / "brain_full")
            extra.update({"brain_full/manifest.json", "brain_full/graph.npz",
                          "brain_full/input.npz", "brain_full/neurons.json"})
        sealed = seal_manifest(root, manifest, sorted(FILES | extra), "model_id")
    return {"output": str(output), "model_id": sealed["model_id"], "metrics": report}


def score_ember(input_path: str | Path, model_path: str | Path, output: str | Path, *,
                batch_size: int = 2048, allow_synthetic_brain: bool = False,
                allow_synthetic_data: bool = False, workers: int | None = None,
                threads: int | None = None, memory_budget_gib: float | None = None,
                ingest_workers: int | None = None, kernel: str = "auto", neural_batch_size: int | None = None,
                decision_head: str = "fly") -> dict:
    """One input snapshot, RAM vectors/results, then one final report write."""
    _integer(batch_size, "batch_size", 8, 65536)
    if decision_head not in {"fly", "baseline", "lightgbm", "fly_full"}:
        raise FlySecError("decision_head must be fly, baseline, lightgbm, or fly_full")
    runtime = Runtime.create(workers, threads, memory_budget_gib)
    if Path(output).exists():
        raise FlySecError("Output already exists; choose a new path")
    model = load_ember_model(model_path, allow_synthetic_brain=allow_synthetic_brain,
                            allow_synthetic_data=allow_synthetic_data)
    source = Path(input_path)
    runtime.check(source.stat().st_size*2 + 64*1024**2, stage="scoring input snapshot")
    before = source.stat()
    payload = source.read_bytes()
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise FlySecError("Feature input changed during snapshot")
    source_hash = sha256_buffer(payload)
    buffer, identifiers, types = io.BytesIO(), [], []
    with RawDecoder(ingest_workers) as decoder:
        runtime.check(len(payload)*2 + decoder.reserve(len(payload)) + 64*1024**2,
                      resident_bytes=len(payload), stage="scoring decoder")
        for _, record, vector in decoder.records(source, payload, fields=("sha256", "file_type"), scoring=True):
            if len(identifiers) % 256 == 0:
                current = buffer.tell() + len(payload) + len(identifiers)*256
                runtime.check(current + buffer.tell() + decoder.reserve(len(payload)) + 32*1024**2,
                              resident_bytes=current, stage="scoring vectorization")
            identifiers.append(sample_sha(record).hex())
            types.append(file_type(record["file_type"]) if "file_type" in record else None)
            buffer.write(vector.tobytes())
    count = len(identifiers)
    if not count:
        raise FlySecError("No feature records to score")
    vectors = np.frombuffer(buffer.getbuffer(), dtype=np.float32).reshape(count, DIMENSION)
    vectors.flags.writeable = False
    del payload
    model.native_threads = runtime.threads
    model.reservoir.kernel = kernel_backend(kernel)
    if neural_batch_size is not None:
        model.reservoir.neural_batch_size = tile_rows(model.reservoir.recurrent.shape[0], DIMENSION, neural_batch_size)
    resident = vectors.nbytes + count*256
    required = (resident + count * (DIMENSION * (12 if model.lightgbm is not None else 8) + 128)
                + runtime.workers*batch_size*(DIMENSION*64+model.reservoir.recurrent.shape[0]*80))
    runtime.check(required, resident_bytes=resident, stage="scoring")
    results = score_vectors(model, vectors, batch_size=batch_size, workers=runtime.workers, threads=runtime.threads)
    if decision_head == "lightgbm" and "lightgbm" not in results:
        raise FlySecError("Model has no LightGBM head; train with --lightgbm or choose fly/baseline")
    if decision_head == "fly_full" and "fly_full" not in results:
        raise FlySecError("Model has no full-brain head; train with --brain-full")
    score_key = {"fly": "fly", "baseline": "baseline", "lightgbm": "lightgbm", "fly_full": "fly_full"}[decision_head]
    flagged = 0
    with new_text_file(output) as stream:
        for i, sha in enumerate(identifiers):
            review = bool(results[score_key][i] >= model.manifest["thresholds"][decision_head])
            row = {"sha256": sha, "file_type": types[i], "feature_version": 3, "dataset": "EMBER2024",
                   "result": "review" if review else "not_flagged",
                   "decision_head": decision_head,
                   "malware_score": float(results["fly"][i]), "baseline_score": float(results["baseline"][i]),
                   "thresholds": model.manifest["thresholds"], "model_id": model.manifest["model_id"],
                   "brain_id": model.reservoir.brain.brain_id, "input_sha256": source_hash,
                   "clipped_feature_values": int(results["clipped"][i]), "research_only": True,
                   "training_data_kind": model.manifest["training_data_kind"],
                   "synthetic_brain": model.reservoir.brain.synthetic,
                   "score_semantics": model.manifest["score_semantics"]}
            if "lightgbm" in results:
                row["lightgbm_score"] = float(results["lightgbm"][i])
            if "fly_full" in results:
                row["fly_full_score"] = float(results["fly_full"][i])
            stream.write(canonical_json(row).decode() + "\n")
            flagged += review
    return {"output": str(output), "samples": count, "flagged": flagged, "decision_head": decision_head,
            "model_id": model.manifest["model_id"], "research_only": True, "storage": "RAM only"}


def _slice_metrics(y, scores, threshold, *, challenge=False):
    return ScoreRanking.create(y, scores).metrics(threshold, challenge=challenge)


def _report_partition(model, dataset, partition, batch_size, workers=1):
    arrays = dataset.arrays[partition]
    scores = _partition_scores(model, dataset, batch_size, partition, workers)
    challenge = partition == "challenge"
    rankings = {name: ScoreRanking.create(arrays['labels'], value) for name, value in scores.items()}
    metrics = {name: rank.metrics(model.manifest['thresholds'][name], challenge=challenge)
               for name, rank in rankings.items()}
    by_type = {}
    for code, kind in enumerate(FILE_TYPES):
        selected = arrays["file_types"] == code
        if selected.any():
            by_type[kind] = {name: _slice_metrics(arrays["labels"][selected], value[selected],
                                                  model.manifest["thresholds"][name], challenge=challenge)
                             for name, value in scores.items()}
    operating_points = {
        budget: {name: rank.metrics(thresholds[name], challenge=challenge) for name, rank in rankings.items()}
        for budget, thresholds in model.manifest["operating_points"].items()
    }
    return {"metrics": metrics, "by_file_type": by_type, "operating_points": operating_points,
            "operating_point_note": "thresholds selected using validation FPR budgets; achieved test FPR can differ",
            "positive_only": challenge, "source_samples": dataset.manifest["partitions"][partition]}


def evaluate_ember(dataset_path: str | Path | EmberDataset, model_path: str | Path, output: str | Path, *,
                   batch_size: int = 2048, partition: str = "all", allow_synthetic_brain: bool = False,
                   allow_synthetic_data: bool = False, workers: int | None = None,
                   threads: int | None = None, memory_budget_gib: float | None = None,
                   kernel: str = "auto", neural_batch_size: int | None = None) -> dict:
    _integer(batch_size, "batch_size", 8, 65536)
    if partition not in {"all", "test", "challenge"}:
        raise FlySecError("Evaluation partition must be all, test, or challenge")
    model = load_ember_model(model_path, allow_synthetic_brain=allow_synthetic_brain,
                            allow_synthetic_data=allow_synthetic_data)
    runtime = Runtime.create(workers, threads, memory_budget_gib)
    context = (nullcontext(dataset_path) if isinstance(dataset_path, EmberDataset) else
               load_dataset(dataset_path, allow_synthetic=allow_synthetic_data, memory_budget_gib=memory_budget_gib))
    actual_workers = runtime.workers
    model.native_threads = runtime.threads
    model.reservoir.kernel = kernel_backend(kernel)
    if neural_batch_size is not None:
        model.reservoir.neural_batch_size = tile_rows(model.reservoir.recurrent.shape[0], DIMENSION, neural_batch_size)
    with context as dataset:
        n = model.reservoir.recurrent.shape[0]
        required = dataset.nbytes + actual_workers*batch_size*(DIMENSION*64+n*80) + sum(
            len(v["labels"]) * 128 for v in dataset.arrays.values()) + 64*1024**2
        required += max(len(v["labels"]) for k, v in dataset.arrays.items() if k != "train") * DIMENSION * (
            12 if model.lightgbm is not None else 8)
        runtime.check(required, resident_bytes=dataset.nbytes, stage="evaluation")
        if dataset.manifest["dataset_id"] != model.manifest["training_dataset_id"]:
            raise FlySecError("Evaluation must use the same prepared dataset's held-out partitions")
        requested = [s for s in ("test", "challenge") if s in dataset.arrays] if partition == "all" else [partition]
        if any(s not in dataset.arrays for s in requested):
            raise FlySecError("Challenge data was not supplied when this dataset was prepared")
        report = {"model_id": model.manifest["model_id"], "dataset_id": dataset.manifest["dataset_id"],
                  "dataset": "EMBER2024", "feature_version": 3, "thresholds_refitted": False,
                  "training_data_kind": model.manifest["training_data_kind"],
                  "synthetic_brain": model.reservoir.brain.synthetic,
                  "challenge_present": "challenge" in dataset.arrays,
                  "partitions": {s: _report_partition(model, dataset, s, batch_size, actual_workers) for s in requested}}
    with new_text_file(output) as stream:
        stream.write(canonical_json(report).decode() + "\n")
    return report
