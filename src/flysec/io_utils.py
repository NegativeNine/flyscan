"""Small, bounded I/O primitives. Models contain numeric arrays, never pickle."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator
import zipfile

import numpy as np


class FlySecError(ValueError):
    """An input or artifact failed an explicit application constraint."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def identity(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def implementation_id() -> str:
    """Bind artifacts to the shipped computational implementation, not docs."""
    root = Path(__file__).parent
    return identity({p.name: sha256_file(p) for p in sorted([*root.glob("*.py"), *root.glob("*.txt")])})


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FlySecError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text: str, context: str = "JSON") -> Any:
    def reject_constant(value: str) -> None:
        raise FlySecError(f"Non-finite JSON constant: {value}")
    try:
        def finite_decimal(value: str) -> float:
            result = float(value)
            if not math.isfinite(result):
                raise FlySecError("JSON number exceeds finite floating-point range")
            return result
        return json.loads(text, object_pairs_hook=_unique_object,
                          parse_constant=reject_constant, parse_float=finite_decimal)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise FlySecError(f"Invalid {context}: {exc}") from exc


def read_json(path: str | Path, max_bytes: int = 16 * 1024 * 1024) -> Any:
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise FlySecError(f"JSON file exceeds {max_bytes} bytes: {path.name}")
    return parse_json(path.read_text(encoding="utf-8"), path.name)


def write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def new_directory(path: str | Path) -> Iterator[Path]:
    """Publish complete output directories only; never deliberately overwrite."""
    target = Path(path)
    if target.exists():
        raise FlySecError(f"Output already exists: {target}. Choose a new path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        yield temporary
        if target.exists():
            raise FlySecError(f"Output appeared during the run: {target}")
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


@contextmanager
def new_text_file(path: str | Path) -> Iterator[Any]:
    """An error leaves no partial result. Existing outputs are refused."""
    target = Path(path)
    if target.exists():
        raise FlySecError(f"Output already exists: {target}. Choose a new path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}-", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link gives create-only publication, unlike os.replace.
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def seal_manifest(directory: Path, manifest: dict[str, Any],
                  filenames: list[str], id_key: str) -> dict[str, Any]:
    value = dict(manifest)
    value["files"] = {name: sha256_file(directory / name) for name in filenames}
    value[id_key] = identity(value)
    write_json(directory / "manifest.json", value)
    return value


def verify_manifest_header(directory: str | Path, expected_files: set[str],
                           id_key: str) -> dict[str, Any]:
    """Validate identity, filenames and paths; caller must verify payload hashes.

    This separation lets the RAM loader hash the actual bytes it has loaded,
    instead of reading large feature files twice. It never skips payload checks.
    """
    root = Path(directory)
    if root.is_symlink():
        raise FlySecError("Artifact directory symlinks are not accepted")
    if (root / "manifest.json").is_symlink():
        raise FlySecError("Manifest symlinks are not accepted")
    data = read_json(root / "manifest.json")
    if (not isinstance(data, dict) or not isinstance(data.get("files"), dict)
            or set(data["files"]) != expected_files):
        raise FlySecError("Artifact has an unexpected file manifest")
    supplied_id = data.get(id_key)
    body = {key: value for key, value in data.items() if key != id_key}
    if supplied_id != identity(body):
        raise FlySecError("Artifact identity does not match its manifest")
    for name, digest in data["files"].items():
        file = root / name
        for parent in Path(name).parents:
            if str(parent) != "." and (root / parent).is_symlink():
                raise FlySecError(f"Artifact parent symlink: {name}")
        if file.is_symlink() or not file.is_file():
            raise FlySecError(f"Missing or unsafe artifact file: {name}")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise FlySecError(f"Invalid artifact checksum: {name}")
    return data


def verify_manifest(directory: str | Path, expected_files: set[str],
                    id_key: str) -> dict[str, Any]:
    data = verify_manifest_header(directory, expected_files, id_key)
    for name, digest in data["files"].items():
        if sha256_file(Path(directory) / name) != digest:
            raise FlySecError(f"Artifact checksum mismatch: {name}")
    return data


def sha256_buffer(value: Any) -> str:
    """Hash a contiguous RAM buffer without making a corpus-sized bytes copy."""
    view = memoryview(value).cast("B")
    digest = hashlib.sha256()
    for offset in range(0, len(view), 8 * 1024**2):
        digest.update(view[offset:offset + 8 * 1024**2])
    return digest.hexdigest()


def load_arrays(path: str | Path, expected: set[str],
                max_bytes: int = 512 * 1024 * 1024) -> dict[str, np.ndarray]:
    """Inspect the archive before decompression; disallow object deserialization."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if (len(entries) != len(expected)
                    or {p.filename for p in entries} != {f"{k}.npy" for k in expected}
                    or sum(p.file_size for p in entries) > max_bytes):
                raise FlySecError("Unexpected or oversized numeric archive")
            # A tiny ZIP member can advertise an enormous NumPy shape. Validate
            # headers before np.load has a chance to allocate from that shape.
            for entry in entries:
                with archive.open(entry) as member:
                    version = np.lib.format.read_magic(member)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(member)
                    else:
                        raise FlySecError("Unsupported NumPy artifact header version")
                    if (dtype.kind not in "fiu" or dtype.itemsize > 8 or len(shape) > 4
                            or any(dimension < 0 for dimension in shape)):
                        raise FlySecError("Invalid numeric artifact header")
                    required_bytes = math.prod(shape) * dtype.itemsize
                    if required_bytes > max_bytes or member.tell() + required_bytes != entry.file_size:
                        raise FlySecError("Numeric array shape does not match its bounded payload")
        with np.load(path, allow_pickle=False) as loaded:
            result = {key: loaded[key] for key in expected}
    except (ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise FlySecError(f"Invalid numeric artifact: {exc}") from exc
    for key, array in result.items():
        if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise FlySecError(f"Non-numeric or non-finite array: {key}")
    return result


def finite_float(value: Any, name: str, lower: float, upper: float) -> float:
    if isinstance(value, bool):
        raise FlySecError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise FlySecError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or not lower <= result <= upper:
        raise FlySecError(f"{name} must be between {lower} and {upper}")
    return result


def peak_rss_bytes() -> int | None:
    """Whole-process high-water RSS. Native allocations included on Unix."""
    try:
        import resource
        import sys
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except ImportError:
        return None
