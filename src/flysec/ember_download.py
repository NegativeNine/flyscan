"""Verified EMBER2024 feature downloads from the publisher's Hugging Face repo.

Resolve one immutable revision before fetching any archive. Preserve the Hub
cache for resumability; never delete cached downloads or call extractall().
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

from .ember_data import split_for_name
from .ember_features import FILE_TYPES
from .io_utils import FlySecError, new_directory, read_json, sha256_file, write_json

REPO_ID = "joyce8/EMBER2024"
VALID_TYPES = ("all", "PE", *FILE_TYPES)
VALID_SPLITS = ("all", "train", "test", "challenge")
MAX_ARCHIVE_BYTES = 40 * 1024**3
MAX_EXTRACTED_BYTES = 256 * 1024**3
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")


def selected_archives(file_type: str = "all", split: str = "all") -> list[str]:
    if file_type not in VALID_TYPES or split not in VALID_SPLITS:
        raise FlySecError("Invalid EMBER2024 file type or split selection")
    kinds = FILE_TYPES if file_type == "all" else (("Win32", "Win64", "Dot_Net") if file_type == "PE" else (file_type,))
    roles = ("train", "test") if split == "all" else (() if split == "challenge" else (split,))
    names = [f"{kind}_{role}.zip" for role in roles for kind in kinds]
    if split in {"all", "challenge"}:
        names.append("challenge.zip")  # always the full challenge, not a pretend per-format slice
    return names


def extract_features(archive: Path, destination: Path, *, expected_split: str,
                     max_bytes: int = MAX_EXTRACTED_BYTES) -> dict:
    found, total = {}, 0
    try:
        with zipfile.ZipFile(archive) as zipped:
            if len(zipped.infolist()) > 100_000:
                raise FlySecError("Too many entries in EMBER2024 ZIP")
            names = {p.name.casefold() for p in destination.iterdir()}
            for member in zipped.infolist():
                p = PurePosixPath(member.filename)
                mode = member.external_attr >> 16
                if (p.is_absolute() or ".." in p.parts or "\\" in member.filename or ":" in member.filename
                        or "\x00" in member.filename):
                    raise FlySecError("Unsafe path in EMBER2024 archive")
                if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise FlySecError("Links and special files in EMBER2024 archive are refused")
                if member.flag_bits & 1:
                    raise FlySecError("Encrypted archive members are refused")
                if member.is_dir():
                    continue
                total += member.file_size
                if total > max_bytes or member.file_size < 0:
                    raise FlySecError("EMBER2024 extraction size limit exceeded")
                if not p.name.endswith(".jsonl"):
                    continue  # never load model files or active content from an archive
                if split_for_name(p.name) != expected_split:
                    raise FlySecError("Feature member has the wrong train/test/challenge role")
                folded = p.name.casefold()
                if folded in names or (destination / p.name).exists():
                    raise FlySecError("Duplicate feature member in EMBER2024 archive")
                names.add(folded)
                out = destination / p.name
                with zipped.open(member) as source, out.open("xb") as stream:
                    shutil.copyfileobj(source, stream, 1024 * 1024)
                if out.stat().st_size != member.file_size:
                    raise FlySecError("Truncated EMBER2024 ZIP payload")
                found[p.name] = sha256_file(out)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise FlySecError(f"Invalid EMBER2024 feature ZIP: {exc}") from exc
    if not found:
        raise FlySecError("No feature JSONL members found in archive")
    return found


def _remote_archives(names: list[str], revision: str, cache_dir: str | Path | None):
    """Resolve metadata once; get LFS SHA256 values at that same commit."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise FlySecError('Install download support with: pip install ".[download]"') from exc
    try:
        info = HfApi().dataset_info(REPO_ID, revision=revision, files_metadata=True)
        if not isinstance(info.sha, str) or not _REVISION.fullmatch(info.sha):
            raise FlySecError("Publisher did not return an immutable dataset revision")
        siblings = {s.rfilename: s for s in info.siblings}
        entries = []
        for name in names:
            sibling = siblings.get(name)
            lfs = getattr(sibling, "lfs", None)
            expected = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            size = getattr(sibling, "size", None)
            if not isinstance(expected, str) or not _DIGEST.fullmatch(expected):
                raise FlySecError(f"Missing publisher LFS SHA256 for {name}; refusing unverified extraction")
            if type(size) is not int or not 0 < size <= MAX_ARCHIVE_BYTES:
                raise FlySecError(f"Invalid or oversized publisher archive: {name}")
            entries.append((name, expected, size))
    except FlySecError:
        raise
    except Exception as exc:
        raise FlySecError(f"Cannot resolve EMBER2024 publisher metadata: {exc}. Use --archives and --checksums for offline import.") from exc

    def fetch(name: str) -> Path:
        try:
            return Path(hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=name,
                                        revision=info.sha, cache_dir=str(cache_dir) if cache_dir else None))
        except Exception as exc:
            raise FlySecError(f"Cannot download EMBER2024 {name}: {exc}. Re-run to reuse the Hub cache.") from exc
    return info.sha, entries, fetch


def download_ember(output: str | Path, *, file_type: str = "all", split: str = "all",
                   revision: str = "main", cache_dir: str | Path | None = None,
                   archives: str | Path | None = None, checksums: str | Path | None = None) -> dict:
    names = selected_archives(file_type, split)
    if (archives is None) != (checksums is None):
        raise FlySecError("Offline import requires both --archives and --checksums")
    with new_directory(output) as root:
        if archives is None:
            resolved, entries, fetch = _remote_archives(names, revision, cache_dir)
            checksum_origin = "publisher Hugging Face LFS metadata at resolved revision"
        else:
            if not _REVISION.fullmatch(revision):
                raise FlySecError("Offline import requires --revision with the captured 40-character dataset commit")
            supplied = read_json(checksums)
            if not isinstance(supplied, dict):
                raise FlySecError("checksums must be a JSON filename-to-SHA256 mapping")
            entries = []
            for name in names:
                expected = supplied.get(name)
                path = Path(archives) / name
                if not isinstance(expected, str) or not _DIGEST.fullmatch(expected):
                    raise FlySecError(f"Missing valid supplied checksum for {name}")
                if not path.is_file() or path.is_symlink():
                    raise FlySecError(f"Missing regular local archive: {name}")
                entries.append((name, expected, path.stat().st_size))
            resolved, checksum_origin = revision, "caller-supplied checksums; caller must obtain them from the publisher"
            fetch = lambda name: Path(archives) / name
        files, records, total = {}, {}, 0
        for name, expected, expected_size in entries:
            path = fetch(name)
            if (not 0 < path.stat().st_size <= MAX_ARCHIVE_BYTES or path.stat().st_size != expected_size
                    or sha256_file(path) != expected):
                raise FlySecError(f"Archive SHA256/size verification failed: {name}")
            role = "challenge" if name == "challenge.zip" else name.removesuffix(".zip").rsplit("_", 1)[1]
            members = extract_features(path, root, expected_split=role, max_bytes=MAX_EXTRACTED_BYTES-total)
            total += sum((root / member).stat().st_size for member in members)
            files.update(members)
            records[name] = {"sha256": expected, "bytes": expected_size, "features": sorted(members)}
        manifest = {"dataset": "EMBER2024", "feature_version": 3, "repo_id": REPO_ID,
                    "revision": resolved, "requested_revision": revision, "file_type": file_type, "split": split,
                    "archive_verified": True, "checksum_origin": checksum_origin, "archives": records,
                    "data_license": "Apache-2.0", "files": files,
                    "note": "Feature JSONL only. Challenge remains separate. No binaries or supplemental function bytes downloaded."}
        write_json(root / "download.json", manifest)
    return {"output": str(output), **manifest}
