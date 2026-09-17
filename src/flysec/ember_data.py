"""EMBER2024 in RAM. Disk is an input/output boundary, never working storage."""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np

from .ember_features import (BLOCKS, DIMENSION, ENCODER_ID, FILE_TYPES, UPSTREAM_COMMIT,
                             collection_week, file_type, iter_records, sample_sha,
                             submission_time, vectorize)
from .io_utils import (FlySecError, canonical_json, finite_float, new_directory,
                       read_json, seal_manifest, sha256_file, verify_manifest_header,
                       sha256_buffer, identity, write_json)
from .runtime import Runtime, GIB
from .ingest import RawDecoder

FORMAT = "flysec.ember2024-v3.dataset.v1"
MAX_ROWS = 5_000_000  # large enough for the entire 2,626,000-row official training set
SPLITS = ("train", "test", "challenge")
SPECS = {"features": ("<f4", DIMENSION), "labels": ("i1", 1), "sha256": ("u1", 32),
         "submitted": ("<i8", 1), "weeks": ("<i4", 1), "rows": ("<i8", 1), "file_types": ("i1", 1)}
METADATA_FIELDS = ("sha256", "tlsh", "first_submission_date", "last_analysis_date", "detection_ratio",
                   "label", "file_type", "family", "family_confidence", "behavior", "file_property",
                   "packer", "exploit", "group", "capa", "caps", "ttps", "mbc")
_ROLE = re.compile(r"(?:^|[^a-zA-Z])(train|test|challenge)(?=[^a-zA-Z]|$)", re.I)


def split_for_name(name: str) -> str | None:
    roles = set(m.group(1).lower() for m in _ROLE.finditer(name))
    if len(roles) > 1:
        raise FlySecError(f"Ambiguous train/test/challenge filename: {name}")
    return next(iter(roles), None)


def source_files(root: Path) -> dict[str, list[Path]]:
    """Discover official weekly JSONL names, not the old six-shard convention."""
    if not root.is_dir() or root.is_symlink():
        raise FlySecError("EMBER2024 source must be a regular local directory")
    found = {key: [] for key in SPLITS}
    logical = set()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise FlySecError("Source symlinks are refused")
        if not path.is_file() or not (path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz")):
            continue
        role = split_for_name(path.name)
        if role is None:
            raise FlySecError(f"Feature file must identify train, test, or challenge: {path.name}")
        key = path.relative_to(root).as_posix().removesuffix(".gz")
        if key in logical:
            raise FlySecError(f"Both plain and gzip copies of a feature file: {key}")
        logical.add(key)
        found[role].append(path)
    if not found["train"] or not found["test"]:
        raise FlySecError("Provide EMBER2024 train and test feature JSONL files; challenge is separate and optional")
    return {split: paths for split, paths in found.items() if paths}


def _artifact_files(splits) -> set[str]:
    return {f"{s}.{k}.dat" for s in splits for k in SPECS} | {f"{s}.metadata.jsonl" for s in splits}


def _source_period(role: str, stamp: int) -> None:
    if role == "challenge":
        return
    day = datetime.fromtimestamp(stamp, timezone.utc).date()
    start, end = ((date(2023, 9, 24), date(2024, 9, 22)) if role == "train"
                  else (date(2024, 9, 22), date(2024, 12, 15)))
    if not start <= day < end:
        raise FlySecError(f"first_submission_date is outside the official EMBER2024 {role} period")


def read_raw_dataset(source: str | Path, *, sample_fraction: float = 1.,
                     test_sample_fraction: float | None = None,
                     seed: int = 42, data_kind: str = "ember2024",
                     memory_budget_gib: float | None = None,
                     ingest_workers: int | None = None) -> "EmberDataset":
    """Decode large source snapshots with a bounded, ordered CPU process pool."""
    with RawDecoder(ingest_workers) as decoder:
        return _read_raw_dataset(source, sample_fraction=sample_fraction,
                                 test_sample_fraction=test_sample_fraction, seed=seed,
                                 data_kind=data_kind, memory_budget_gib=memory_budget_gib,
                                 decoder=decoder)


def _read_raw_dataset(source: str | Path, *, sample_fraction: float = 1.,
                     test_sample_fraction: float | None = None,
                     seed: int = 42, data_kind: str = "ember2024",
                     memory_budget_gib: float | None = None, decoder: RawDecoder) -> "EmberDataset":
    """Snapshot raw files one at a time and build the complete dataset in RAM.

    JSON objects are discarded after vectorization. Numerical buffers, metadata
    and the deduplication set remain in anonymous memory, not temporary files.
    """
    runtime = Runtime.create(memory_budget_gib=memory_budget_gib)
    fraction = finite_float(sample_fraction, "sample_fraction", 1e-8, 1.)
    test_fraction = fraction if test_sample_fraction is None else finite_float(
        test_sample_fraction, "test_sample_fraction", 1e-8, 1.)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise FlySecError("seed must be an integer in [0, 2**32)")
    if data_kind not in {"ember2024", "synthetic_test_fixture"}:
        raise FlySecError("data_kind must be ember2024 or synthetic_test_fixture")
    source = Path(source)
    if data_kind == "ember2024" and (source / "SYNTHETIC_WARNING.json").exists():
        raise FlySecError("Generated fixture cannot be labeled as real EMBER2024")
    paths = source_files(source)
    source_hashes = {}
    arrays, sidecars = {}, {}
    resident = 0
    seen: set[bytes] = set()
    counts = {}
    seed_bytes = seed.to_bytes(4, "little")
    train_limit = int(fraction * 2**64)
    test_limit = int(test_fraction * 2**64)
    for split, files in paths.items():
        limit = 2**64 if split == "challenge" else (train_limit if split == "train" else test_limit)
        stats = {"source_rows": 0, "excluded_unlabeled": 0, "excluded_by_sampling": 0,
                 "samples": 0, "benign": 0, "malicious": 0, "file_types": {f: 0 for f in FILE_TYPES}}
        earliest, latest = None, None
        outputs = {key: io.BytesIO() for key in SPECS}
        metadata = io.BytesIO()
        # BytesIO is growable anonymous memory; views keep it alive after return.
        for path in files:
            current = resident + sum(buf.tell() for buf in outputs.values()) + metadata.tell() + len(seen)*128
            runtime.check(current + path.stat().st_size * 2 + decoder.reserve(path.stat().st_size) + 64*1024**2,
                          resident_bytes=current, stage="raw file snapshot")
            before = path.stat()
            payload = path.read_bytes()
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise FlySecError("EMBER2024 source changed during snapshot")
            source_hashes[path.relative_to(source).as_posix()] = sha256_buffer(payload)
            for number, record, values in decoder.records(path, payload, fields=METADATA_FIELDS,
                                                          split=split, seed_bytes=seed_bytes, limit=limit):
                if stats["source_rows"] % 256 == 0:
                    current = resident + sum(buf.tell() for buf in outputs.values()) + metadata.tell() + len(seen)*128 + len(payload)
                    runtime.check(current + max(buf.tell() for buf in outputs.values()) + decoder.reserve(len(payload)) + 32*1024**2,
                                  resident_bytes=current, stage="raw preparation")
                row = stats["source_rows"]
                stats["source_rows"] += 1
                if stats["source_rows"] > MAX_ROWS:
                    raise FlySecError("EMBER2024 source row limit exceeded")
                if "label" not in record:
                    raise FlySecError("Missing binary label")
                label = record["label"]
                if label is not None and (type(label) is not int or label not in {-1, 0, 1}):
                    raise FlySecError(f"Invalid EMBER2024 label at {path.name}:{number}")
                sha = sample_sha(record)
                if sha in seen:
                    raise FlySecError(f"Duplicate SHA-256 across EMBER2024 records/splits: {sha.hex()}")
                seen.add(sha)
                stamp = submission_time(record.get("first_submission_date"))
                _source_period(split, stamp)
                week = collection_week(stamp)
                kind = file_type(record.get("file_type"))
                if split == "challenge" and label != 1:
                    raise FlySecError("The official challenge set is malicious-only; require label=1")
                if label in (None, -1):
                    if split != "train":
                        raise FlySecError("Held-out records must have known labels")
                    stats["excluded_unlabeled"] += 1
                    continue
                # Sample normal train/test by hash. Keep ALL supplied challenge rows.
                rank = int.from_bytes(hashlib.sha256(seed_bytes + sha).digest()[:8], "big")
                if split != "challenge" and rank >= limit:
                    stats["excluded_by_sampling"] += 1
                    continue
                if values is None:
                    raise FlySecError("Raw decoder selection does not match supervised filtering")
                outputs["features"].write(values.astype("<f4", copy=False).tobytes())
                outputs["labels"].write(bytes([label]))
                outputs["sha256"].write(sha)
                outputs["submitted"].write(np.asarray(stamp, dtype="<i8").tobytes())
                outputs["weeks"].write(np.asarray(week, dtype="<i4").tobytes())
                outputs["rows"].write(np.asarray(row, dtype="<i8").tobytes())
                outputs["file_types"].write(bytes([FILE_TYPES.index(kind)]))
                meta = {key: record[key] for key in METADATA_FIELDS if key in record}
                meta.update(official_split=split, source_file=path.relative_to(source).as_posix(),
                            source_line=number, collection_week=date.fromordinal(week).isoformat())
                metadata.write(canonical_json(meta) + b"\n")
                stats["samples"] += 1
                stats["malicious" if label else "benign"] += 1
                stats["file_types"][kind] += 1
                earliest = stamp if earliest is None else min(earliest, stamp)
                latest = stamp if latest is None else max(latest, stamp)
        if not stats["samples"]:
            raise FlySecError(f"No labeled {split} samples survived preparation")
        stats["first_submission_min"] = earliest
        stats["first_submission_max"] = latest
        counts[split] = stats
        arrays[split] = {}
        for key, (dtype, width) in SPECS.items():
            shape = (stats["samples"], width) if width > 1 else (stats["samples"],)
            value = np.frombuffer(outputs[key].getbuffer(), dtype=dtype).reshape(shape)
            value.flags.writeable = False
            arrays[split][key] = value
        sidecars[split] = metadata.getvalue()
        resident += sum(a.nbytes for a in arrays[split].values()) + len(sidecars[split])
        del payload, outputs, metadata
    manifest = {
        "format": FORMAT, "dataset": "EMBER2024", "feature_version": 3,
        "feature_dimension": DIMENSION, "encoder_id": ENCODER_ID,
        "vectorizer_source_sha256": sha256_file(Path(__file__).with_name("ember_features.py")),
        "warning_vocabulary_sha256": sha256_file(Path(__file__).with_name("pefile_warnings.txt")),
        "upstream_reference_commit": UPSTREAM_COMMIT, "data_kind": data_kind,
        "source": {"url": "https://huggingface.co/datasets/joyce8/EMBER2024", "data_license": "Apache-2.0",
                   "files": source_hashes, "authenticity": "caller-supplied exports; byte checksums are not label guarantees"},
        "sampling": {"fraction": fraction, "test_fraction": test_fraction, "seed": seed, "challenge_fraction": 1.,
                     "method": "sha256(seed_le32 + binary_sha256), first 64 bits; label-independent"},
        "partitions": counts, "file_type_order": list(FILE_TYPES),
        "challenge_present": "challenge" in counts,
        "model_inputs": [name for name, _ in BLOCKS],
        "excluded_model_fields": list(METADATA_FIELDS),
        "split_policy": "official train/test/challenge preserved; latest training weeks become validation",
        "duplicate_policy": "reject repeated SHA256, even in unlabeled/sampled-out records",
        "limitations": ["Binary training only; family, behavior, packer, exploit, group and capa metadata are retained, not predicted",
                        "Not family-disjoint or fuzzy-hash deduplicated", "Static file features, not behavioral telemetry"],
    }
    if (source / "download.json").is_file():
        download = read_json(source / "download.json")
        # Retain the acquisition manifest without trusting it as a label source.
        manifest["acquisition"] = download
    manifest["files"] = {f"{split}.{key}.dat": sha256_buffer(array)
                         for split, values in arrays.items() for key, array in values.items()}
    manifest["files"].update({f"{split}.metadata.jsonl": sha256_buffer(value) for split, value in sidecars.items()})
    manifest["dataset_id"] = identity(manifest)
    return EmberDataset(source, manifest, arrays, sidecars)


@dataclass
class EmberDataset:
    root: Path
    manifest: dict
    arrays: dict[str, dict[str, np.ndarray]]
    metadata: dict[str, bytes]

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for values in self.arrays.values() for a in values.values()) + sum(map(len, self.metadata.values()))

    def close(self) -> None:
        self.arrays.clear()
        self.metadata.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def prepare_dataset(source: str | Path, output: str | Path, *, sample_fraction: float = 1.,
                    test_sample_fraction: float | None = None,
                    seed: int = 42, data_kind: str = "ember2024",
                    memory_budget_gib: float | None = None, ingest_workers: int | None = None) -> dict[str, Any]:
    """Optional durable input snapshot. All preparation itself happens in RAM."""
    # Reserve the publication path before spending time parsing the corpus.
    with new_directory(output) as root, read_raw_dataset(source, sample_fraction=sample_fraction,
            test_sample_fraction=test_sample_fraction, seed=seed, data_kind=data_kind,
            memory_budget_gib=memory_budget_gib, ingest_workers=ingest_workers) as dataset:
        for split, values in dataset.arrays.items():
            for key, array in values.items():
                array.tofile(root / f"{split}.{key}.dat")
            (root / f"{split}.metadata.jsonl").write_bytes(dataset.metadata[split])
        # Hashes were computed over the actual RAM bytes above. Recheck the
        # durable output at publication, never disable input integrity checks.
        result = seal_manifest(root, {k:v for k,v in dataset.manifest.items() if k not in {"files", "dataset_id"}},
                               sorted(dataset.manifest["files"]), "dataset_id")
        if result["dataset_id"] != dataset.manifest["dataset_id"]:
            raise FlySecError("Persisted dataset bytes differ from the RAM snapshot")
        return result


def dataset_manifest(path: str | Path, *, allow_synthetic: bool = False) -> dict:
    """Validate the small manifest and paths, without allocating feature arrays."""
    root = Path(path)
    peek = read_json(root / "manifest.json")
    if (peek.get("format") != FORMAT or peek.get("feature_dimension") != DIMENSION
            or peek.get("feature_version") != 3 or peek.get("encoder_id") != ENCODER_ID):
        raise FlySecError("Expected a FlySec-prepared EMBER2024 feature-v3 dataset; re-prepare older data")
    splits = set(peek.get("partitions", {}))
    if not {"train", "test"} <= splits <= set(SPLITS):
        raise FlySecError("Invalid EMBER2024 partitions")
    manifest = verify_manifest_header(root, _artifact_files(splits), "dataset_id")
    if manifest.get("file_type_order") != list(FILE_TYPES):
        raise FlySecError("Unknown file-type codebook")
    if manifest.get("data_kind") not in {"ember2024", "synthetic_test_fixture"}:
        raise FlySecError("Unknown EMBER2024 data_kind")
    if manifest["data_kind"] == "synthetic_test_fixture" and not allow_synthetic:
        raise FlySecError("Synthetic EMBER2024-shaped data refused; use --allow-synthetic-data for tests only")
    for split in splits:
        n = manifest["partitions"][split]["samples"]
        if type(n) is not int or not 1 <= n <= MAX_ROWS:
            raise FlySecError("Invalid EMBER2024 sample count")
        for key, (dtype, width) in SPECS.items():
            file = root / f"{split}.{key}.dat"
            if file.stat().st_size != n * width * np.dtype(dtype).itemsize:
                raise FlySecError(f"EMBER2024 shape does not match payload: {file.name}")
    return manifest


def load_dataset(path: str | Path, *, allow_synthetic: bool = False,
                 memory_budget_gib: float | None = None) -> EmberDataset:
    """Read and verify each byte once at the I/O boundary; retain RAM arrays.

    No np.memmap and no memory-mapped file masquerading as an ndarray.
    Labels and metadata are immutable after loading.
    """
    root = Path(path)
    manifest = dataset_manifest(root, allow_synthetic=allow_synthetic)
    required = sum((root / name).stat().st_size for name in manifest["files"])
    Runtime.create(memory_budget_gib=memory_budget_gib).check(required + 64*1024**2, stage="dataset load")
    arrays, metadata = {}, {}
    try:
        for split in SPLITS:
            if split not in manifest["partitions"]:
                continue
            n = manifest["partitions"][split]["samples"]
            arrays[split] = {}
            for key, (dtype, width) in SPECS.items():
                name = f"{split}.{key}.dat"
                file = root / name
                shape = (n, width) if width > 1 else (n,)
                array = np.fromfile(file, dtype=dtype, count=n*width)
                if array.size != n*width or file.stat().st_size != array.nbytes:
                    raise FlySecError(f"EMBER2024 shape changed during loading: {name}")
                if sha256_buffer(array) != manifest["files"][name]:
                    raise FlySecError(f"Artifact checksum mismatch: {name}")
                array = array.reshape(shape)
                array.flags.writeable = False
                arrays[split][key] = array
            name = f"{split}.metadata.jsonl"
            payload = (root / name).read_bytes()
            if sha256_buffer(payload) != manifest["files"][name]:
                raise FlySecError(f"Artifact checksum mismatch: {name}")
            metadata[split] = payload
            if not np.isin(arrays[split]["labels"], [1] if split == "challenge" else [0, 1]).all():
                raise FlySecError("Invalid prepared labels or non-malicious challenge row")
            if not np.isin(arrays[split]["file_types"], np.arange(len(FILE_TYPES))).all():
                raise FlySecError("Invalid prepared file-type code")
            weeks = arrays[split]["weeks"]
            if np.any(weeks < date(1970, 1, 1).toordinal()) or np.any(weeks > date(2100, 12, 31).toordinal()):
                raise FlySecError("Invalid prepared collection week")
        return EmberDataset(root, manifest, arrays, metadata)
    except BaseException:
        arrays.clear()
        metadata.clear()
        raise


def temporal_split(weeks: np.ndarray, y: np.ndarray, validation_fraction: float = .2,
                   validation_after: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    fraction = finite_float(validation_fraction, "validation_fraction", .05, .5)
    if weeks.ndim != 1 or y.shape != weeks.shape or len(weeks) < 4:
        raise FlySecError("Not enough training metadata for a temporal validation split")
    cutoff = (int(np.sort(weeks)[min(len(weeks)-1, int((1-fraction) * len(weeks)))])
              if validation_after is None else collection_week(submission_time(validation_after)))
    train, validation = np.flatnonzero(weeks < cutoff), np.flatnonzero(weeks >= cutoff)
    for name, indices in (("train", train), ("validation", validation)):
        if len(indices) < 2 or set(y[indices]) != {0, 1}:
            raise FlySecError(f"Temporal {name} split needs both classes; adjust --validation-after or add data")
    return train, validation, {
        "method": "latest whole collection weeks from official training files; no week spans both partitions",
        "cutoff_inclusive": date.fromordinal(cutoff).isoformat(),
        "requested_cutoff": validation_after,
        "requested_validation_fraction": fraction if validation_after is None else None,
        "train_samples": len(train), "validation_samples": len(validation),
        "test_policy": "official test and challenge never used for fitting, epoch selection, or thresholds",
        "metadata_is_not_input": True,
    }
