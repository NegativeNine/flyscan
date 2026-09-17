# SPDX-License-Identifier: Apache-2.0
# Numerical adaptation of FutureComputing4AI/EMBER2024; see THIRD_PARTY.md.
"""EMBER2024 feature-v3 JSON -> 2,568 float32 values; no binary execution.

The numerical layout follows thrember at upstream commit
0ef753e81d98bf209f71b03cd331dfc190b5b54d. See THIRD_PARTY.md and
EMBER.md for attribution, pinned conventions, and explicit validation limits.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import gzip
import io
import math
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Iterator

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils import murmurhash3_32

from .io_utils import FlySecError, parse_json

FEATURE_VERSION = 3
DIMENSION = 2568
ENCODER_ID = "flysec.ember2024-v3.json-vectorizer.v1"
UPSTREAM_COMMIT = "0ef753e81d98bf209f71b03cd331dfc190b5b54d"
BLOCKS = (("general", 7), ("histogram", 256), ("byteentropy", 256),
          ("strings", 177), ("header", 74), ("section", 224),
          ("imports", 1282), ("exports", 129), ("datadirectories", 34),
          ("richheader", 33), ("authenticode", 8), ("pefilewarnings", 88))
GENERIC_BLOCKS = {"general", "histogram", "byteentropy", "strings"}
GENERIC_DIMENSION = 696
MAX_LINE_BYTES = 16 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_HASHERS = {(n, signed): FeatureHasher(n_features=n, input_type="pair", alternate_sign=signed)
            for n in (10, 32, 50, 128, 256, 1024) for signed in (True, False)}

# These are the upstream regex FEATURE NAMES, not expressions evaluated here.
# Alphabetical order, including upstream spelling, is part of the v3 ABI.
STRING_KEYS = tuple(sorted((
    "url", "ipv4_addr", "ipv6_addr", "mac_addr", "email_addr", "btc_wallet",
    "file_path", "dos_msg", "registry_key", "/dev/", "/proc/", "/bin/", "/usr/", "/tmp/",
    "/URI", "/FlateDecode", "/EmbeddedFile", "html", "javascript", "<script", ".click(", "onlick",
    "powershell", "Invoke-Expression", "Invoke-Command", "Start-process", "get", "post", "http",
    "http://", "https://", "ftp", "useragent", "cookie", "internet", "download", "connect",
    "base64", "base64string", "crypt", "encode", "decode", "cache", "certificate", "clipboard",
    "command", "create", "debug", "delete", "desktop", "directory", "disk", "environment", "enum",
    "exit", "file", "hostname", "install", "hidden", "keyboard", "memory", "module", "mutex",
    "password", "privilege", "process", "remote", "resource", "security", "service", "shell",
    "snapshot", "system", "thread", "token", "wallet", "window")))
MACHINES = tuple("IMAGE_FILE_MACHINE_" + x for x in (
    "UNKNOWN", "I386", "R3000", "R4000", "R10000", "WCEMIPSV2", "ALPHA", "SH3", "SH3DSP", "SH3E",
    "SH4", "SH5", "ARM", "THUMB", "ARMNT", "AM33", "POWERPC", "POWERPCFP", "IA64", "MIPS16",
    "ALPHA64", "AXP64", "MIPSFPU", "MIPSFPU16", "TRICORE", "CEF", "EBC", "RISCV32", "RISCV64",
    "RISCV128", "LOONGARCH32", "LOONGARCH64", "AMD64", "M32R", "ARM64", "CEE"))
SUBSYSTEMS = tuple("IMAGE_SUBSYSTEM_" + x for x in (
    "UNKNOWN", "NATIVE", "WINDOWS_GUI", "WINDOWS_CUI", "OS2_CUI", "POSIX_CUI", "NATIVE_WINDOWS",
    "WINDOWS_CE_GUI", "EFI_APPLICATION", "EFI_BOOT_SERVICE_DRIVER", "EFI_RUNTIME_DRIVER", "EFI_ROM",
    "XBOX", "WINDOWS_BOOT_APPLICATION"))
IMAGE_FLAGS = ("RELOCS_STRIPPED", "EXECUTABLE_IMAGE", "LINE_NUMS_STRIPPED", "LOCAL_SYMS_STRIPPED",
               "AGGRESIVE_WS_TRIM", "LARGE_ADDRESS_AWARE", "16BIT_MACHINE", "BYTES_REVERSED_LO",
               "32BIT_MACHINE", "DEBUG_STRIPPED", "REMOVABLE_RUN_FROM_SWAP", "NET_RUN_FROM_SWAP",
               "SYSTEM", "DLL", "UP_SYSTEM_ONLY", "BYTES_REVERSED_HI")
DLL_FLAGS = ("HIGH_ENTROPY_VA", "DYNAMIC_BASE", "FORCE_INTEGRITY", "NX_COMPAT", "NO_ISOLATION",
             "NO_SEH", "NO_BIND", "APPCONTAINER", "WDM_DRIVER", "GUARD_CF", "TERMINAL_SERVER_AWARE")
DOS_FIELDS = ("e_magic", "e_cblp", "e_cp", "e_crlc", "e_cparhdr", "e_minalloc", "e_maxalloc",
              "e_ss", "e_sp", "e_csum", "e_ip", "e_cs", "e_lfarlc", "e_ovno", "e_oemid", "e_oeminfo", "e_lfanew")
COFF_FIELDS = ("timestamp", "number_of_sections", "number_of_symbols", "sizeof_optional_header", "pointer_to_symbol_table")
OPTIONAL_FIELDS = ("major_image_version", "minor_image_version", "major_linker_version", "minor_linker_version",
                   "major_operating_system_version", "minor_operating_system_version", "major_subsystem_version",
                   "minor_subsystem_version", "sizeof_code", "sizeof_headers", "sizeof_image",
                   "sizeof_initialized_data", "sizeof_uninitialized_data", "sizeof_stack_reserve",
                   "sizeof_stack_commit", "sizeof_heap_reserve", "sizeof_heap_commit", "address_of_entrypoint",
                   "base_of_code", "image_base", "section_alignment", "checksum", "number_of_rvas_and_sizes")
DIRECTORY_NAMES = ("EXPORT", "IMPORT", "RESOURCE", "EXCEPTION", "SECURITY", "BASERELOC", "DEBUG", "COPYRIGHT",
                   "GLOBALPTR", "TLS", "LOAD_CONFIG", "BOUND_IMPORT", "IAT", "DELAY_IMPORT", "COM_DESCRIPTOR", "RESERVED")
AUTH_FIELDS = ("num_certs", "self_signed", "empty_program_name", "no_countersigner", "parse_error",
               "chain_max_depth", "latest_signing_time", "signing_time_diff")
WARNING_NAMES = tuple(Path(__file__).with_name("pefile_warnings.txt").read_text(encoding="utf-8").splitlines())
FILE_TYPES = ("Win32", "Win64", "Dot_Net", "APK", "ELF", "PDF")
assert len(STRING_KEYS) == 77 and len(WARNING_NAMES) == 87
assert sum(width for _, width in BLOCKS) == DIMENSION
_WIDTHS = dict(BLOCKS)
_STRING_SET = frozenset(STRING_KEYS)
_MACHINE_INDEX = {name: i for i, name in enumerate(MACHINES)}
_SUBSYSTEM_INDEX = {name: i for i, name in enumerate(SUBSYSTEMS)}
_DIRECTORY_INDEX = {name: i for i, name in enumerate(DIRECTORY_NAMES)}
_WARNING_INDEX = {name: i for i, name in enumerate(WARNING_NAMES)}


def numeric(value: Any, name: str, *, signed: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FlySecError(f"{name} must be a JSON number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise FlySecError(f"Invalid numeric feature: {name}") from exc
    if not math.isfinite(result) or abs(result) > 1e20 or (not signed and result < 0):
        raise FlySecError(f"{name} must be finite, bounded by 1e20" + ("" if signed else ", and nonnegative"))
    return result


def text(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) > 100_000:
        raise FlySecError(f"{name} must be bounded text")
    return value


def sequence(value: Any, name: str) -> list:
    if not isinstance(value, list) or len(value) > 100_000:
        raise FlySecError(f"{name} must be a bounded list")
    return value


def strings(value: Any, name: str) -> list[str]:
    return [text(item, name) for item in sequence(value, name)]


def mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise FlySecError(f"{name} must be a JSON object")
    return value


def counts(value: Any, length: int, name: str, *, dtype=np.float32) -> np.ndarray:
    if not isinstance(value, list) or len(value) != length:
        raise FlySecError(f"{name} requires exactly {length} entries")
    # Reject bool/string/coercible objects before NumPy conversion. Check the
    # numeric bounds in vectorized code, instead of ~700 scalar calls per file.
    if any(type(item) not in (int, float) for item in value):
        raise FlySecError(f"{name} must contain JSON numbers")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, OverflowError) as exc:
        raise FlySecError(f"Invalid numeric feature: {name}") from exc
    if not np.isfinite(array).all() or np.min(array, initial=0) < 0 or np.max(array, initial=0) > 1e20:
        raise FlySecError(f"{name} must be finite, bounded by 1e20, and nonnegative")
    return array.astype(dtype, copy=False)


@lru_cache(maxsize=32768)
def _short_hash(token: str) -> int:
    return murmurhash3_32(token, seed=0, positive=False)


def _hash(pairs, width: int, *, signed: bool = True) -> np.ndarray:
    """Avoid a temporary sparse matrix when bucket reductions are unambiguous.

    Integer unit-token sums are exact in float64. Weighted bucket collisions
    retain FeatureHasher's canonical accumulation ordering, including its
    floating-point rounding. Long attacker-controlled tokens are not cached.
    """
    entries = list(pairs)
    result = np.zeros(width, dtype=np.float64)
    occupied = set()
    collision = False
    unit_weights = True
    for token, value in entries:
        if value == 0:
            continue
        h = _short_hash(token) if len(token) <= 256 else murmurhash3_32(token, seed=0, positive=False)
        # Match sklearn's INT32_MIN corner case as well as ordinary hashes.
        bucket = abs(h) % width
        collision |= bucket in occupied
        occupied.add(bucket)
        unit_weights &= value == 1
        result[bucket] += value if not signed or h >= 0 else -value
    if collision and not unit_weights:
        return _HASHERS[width, signed].transform([entries]).toarray()[0].astype(np.float32)
    return result.astype(np.float32)


def _tokens(values, width: int, *, signed: bool = True) -> np.ndarray:
    return _hash(((value, 1.) for value in values), width, signed=signed)


def _header(raw: dict) -> np.ndarray:
    if not raw:
        return np.zeros(74, np.float32)
    coff, opt, dos = (mapping(raw[k], k) for k in ("coff", "optional", "dos"))
    machine, subsystem = text(coff["machine"], "machine"), text(opt["subsystem"], "subsystem")
    cflags, dflags = strings(coff["characteristics"], "characteristics"), strings(opt["dll_characteristics"], "dll_characteristics")
    return np.asarray([*[numeric(coff[k], k) for k in COFF_FIELDS],
                       _MACHINE_INDEX.get(machine, 0),
                       _SUBSYSTEM_INDEX.get(subsystem, 0),
                       *[numeric(opt[k], k) for k in OPTIONAL_FIELDS],
                       *[int(k in cflags) for k in IMAGE_FLAGS], *[int(k in dflags) for k in DLL_FLAGS],
                       *[numeric(dos[k], k) for k in DOS_FIELDS]], dtype=np.float32)


def _sections(raw: dict) -> np.ndarray:
    if not raw:
        return np.zeros(224, np.float32)
    entry = text(raw["entry"], "entry")
    entries = []
    for s in sequence(raw["sections"], "sections"):
        s = mapping(s, "section")
        entries.append({"name": text(s["name"], "section.name"), "props": strings(s["props"], "props"),
                        **{k: numeric(s[k], k) for k in ("size", "vsize", "entropy", "size_ratio", "vsize_ratio")}})
    o = mapping(raw["overlay"], "overlay")
    overlay = {k: numeric(o[k], k) for k in ("size", "size_ratio", "entropy")}
    entropy = [s["entropy"] for s in entries] + [overlay["entropy"], 0]
    size = [s["size_ratio"] for s in entries] + [overlay["size_ratio"], 0]
    vsize = [s["vsize_ratio"] for s in entries] + [0]
    general = [len(entries), sum(s["size"] == 0 for s in entries), sum(s["name"] == "" for s in entries),
               sum("MEM_READ" in s["props"] and "MEM_EXECUTE" in s["props"] for s in entries),
               sum("MEM_WRITE" in s["props"] for s in entries), max(entropy), min(entropy),
               max(size), min(size), max(vsize), min(vsize)]
    return np.concatenate((np.asarray(general), *(_hash(((s["name"], s[k]) for s in entries), 50)
                                                 for k in ("size", "vsize", "entropy")),
                           _tokens((f"{s['name']}:{p}" for s in entries for p in s["props"]), 50),
                           _tokens([entry], 10), np.asarray([overlay[k] for k in ("size", "size_ratio", "entropy")]))).astype(np.float32)


def _pe_block(name: str, raw: Any) -> np.ndarray:
    width = _WIDTHS[name]
    if name in {"header", "section", "imports", "authenticode"}:
        mapping(raw, name)
    else:
        sequence(raw, name)
    if not raw:
        return np.zeros(width, dtype=np.float32)
    if name == "header":
        return _header(raw)
    if name == "section":
        return _sections(raw)
    if name == "imports":
        libraries, functions = set(), []
        for library, names in raw.items():
            library = text(library, "library").lower()
            libraries.add(library)
            functions.extend(f"{library}:{n}" for n in strings(names, "imports"))
        return np.r_[len(functions), len(libraries), _tokens(sorted(libraries), 256, signed=False),
                     _tokens(functions, 1024, signed=False)].astype(np.float32)
    if name == "exports":
        exports = strings(raw, "exports")
        # Deliberate pinned upstream convention: 128 (hash width), NOT len(exports).
        return np.r_[128, _tokens(exports, 128)].astype(np.float32)
    if name == "datadirectories":
        values = np.zeros(width, np.float32)
        flags = mapping(raw[0], "relocations")
        values[-2:] = [numeric(flags[k], k) for k in ("has_relocs", "has_dynamic_relocs")]
        # thrember's pinned loop excludes the final supplied entry. Preserve it
        # for representation compatibility rather than silently fixing it.
        for item in raw[1:-1]:
            item = mapping(item, "directory")
            if item["name"] not in DIRECTORY_NAMES:
                raise FlySecError("Unrecognized feature-v3 directory name")
            offset = 2 * _DIRECTORY_INDEX[item["name"]]
            values[offset:offset+2] = [numeric(item[k], k) for k in ("size", "virtual_address")]
        return values
    if name == "richheader":
        for item in raw:
            numeric(item, "richheader")
        pairs = [(str(raw[i]), raw[i+1]) for i in range(0, len(raw)-1, 2)]
        return np.r_[len(raw)//2, _hash(pairs, 32)].astype(np.float32)
    if name == "authenticode":
        return np.asarray([numeric(raw[k], k, signed=(k == "signing_time_diff")) for k in AUTH_FIELDS], np.float32)
    values = np.zeros(width, np.float32)
    for warning in strings(raw, "pefilewarnings"):
        if warning not in WARNING_NAMES:
            raise FlySecError(f"Unknown pinned feature-v3 PE warning: {warning!r}")
        values[_WARNING_INDEX[warning]] = 1
    values[-1] = len(raw)
    return values


def vectorize(record: dict[str, Any]) -> np.ndarray:
    """Whitelisted static inputs only. No AV, family, date, or capa labels."""
    mapping(record, "record")
    if "feature_version" in record and (type(record["feature_version"]) is not int or record["feature_version"] != 3):
        raise FlySecError("Only EMBER2024 feature version 3 is supported; re-prepare and retrain")
    try:
        g = mapping(record["general"], "general")
        pe = numeric(g["is_pe"], "is_pe")
        if pe not in (0, 1):
            raise FlySecError("general.is_pe must be 0 or 1")
        starts = counts(g["start_bytes"], 4, "start_bytes")
        if np.any(starts > 255) or np.any(starts != np.floor(starts)):
            raise FlySecError("start_bytes must contain bytes in [0,255]")
        parts = [np.r_[numeric(g["size"], "size"), numeric(g["entropy"], "entropy"), pe, starts].astype(np.float32)]
        for key in ("histogram", "byteentropy"):
            values = counts(record[key], 256, key)
            total = values.sum(dtype=np.float32)
            if total <= 0:
                raise FlySecError(f"{key} has zero total; cannot normalize")
            parts.append(values / total)
        s = mapping(record["strings"], "strings")
        nprint = numeric(s["printables"], "printables")
        if not isinstance(s["printabledist"], list) or len(s["printabledist"]) != 96:
            raise FlySecError("printabledist requires exactly 96 entries")
        distribution = counts(s["printabledist"], 96, "printabledist", dtype=np.float64) / (nprint or 1.)
        sc = mapping(s["string_counts"], "string_counts")
        if set(sc) - _STRING_SET:
            raise FlySecError("Unknown feature-v3 string-count name")
        parts.append(np.r_[[numeric(s[k], k) for k in ("numstrings", "avlength", "printables")],
                           distribution, numeric(s["entropy"], "entropy"),
                           [numeric(sc.get(k, 0), k) for k in STRING_KEYS]].astype(np.float32))
        for name, _ in BLOCKS[4:]:
            if name not in record:
                if pe:
                    raise FlySecError(f"Missing EMBER2024 v3 PE feature block: {name}")
                # Non-PE exports may omit all structurally inapplicable blocks.
                raw = {} if name in {"header", "section", "imports", "authenticode"} else []
            else:
                raw = record[name]
            if not pe and raw:
                raise FlySecError(f"Non-PE record contains populated PE block: {name}")
            parts.append(_pe_block(name, raw))
        for (name, width), values in zip(BLOCKS, parts):
            if values.shape != (width,):
                raise FlySecError(f"Wrong EMBER2024 block width: {name}")
        result = np.concatenate(parts)
    except KeyError as exc:
        raise FlySecError(f"Missing EMBER2024 feature-v3 field: {exc}; feature-v2 is not supported") from exc
    if result.shape != (DIMENSION,) or not np.isfinite(result).all():
        raise FlySecError("Invalid EMBER2024 feature-v3 vector")
    return result


def sample_sha(record: dict) -> bytes:
    value = record.get("sha256")
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise FlySecError("sha256 must be a lowercase 64-character digest")
    return bytes.fromhex(value)


def file_type(value: Any) -> str:
    aliases = {".NET": "Dot_Net", "DotNet": "Dot_Net", "dotnet": "Dot_Net"}
    value = aliases.get(value, value) if isinstance(value, str) else value
    if value not in FILE_TYPES:
        raise FlySecError(f"Unsupported EMBER2024 file_type: {value!r}")
    return value


def submission_time(value: Any) -> int:
    """Official metadata is Unix seconds. Also accept explicit ISO exports."""
    try:
        if type(value) is int:
            stamp = value
        elif isinstance(value, str):
            # ISO dates are UTC midnight; naive timestamps are explicitly UTC.
            d = datetime.fromisoformat(value.replace("Z", "+00:00"))
            stamp = int(d.replace(tzinfo=timezone.utc).timestamp() if d.tzinfo is None else d.timestamp())
        else:
            raise ValueError("not epoch seconds or ISO date")
        if not 0 <= stamp <= 4133980799:  # end of 2100, UTC
            raise ValueError("timestamp out of bounds")
        return stamp
    except (ValueError, OverflowError, OSError) as exc:
        raise FlySecError("first_submission_date must be Unix seconds or an ISO date in 1970..2100") from exc


def collection_week(stamp: int) -> int:
    day = datetime.fromtimestamp(stamp, timezone.utc).date().toordinal()
    anchor = date(2023, 9, 24).toordinal()
    return anchor + ((day - anchor) // 7) * 7


def iter_records(path: str | Path, *, payload: bytes | None = None) -> Iterator[tuple[int, dict]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    source = path if payload is None else io.BytesIO(payload)
    handle = (opener(source, "rb") if payload is None or path.suffix == ".gz" else source)
    with handle as stream:
        number = 0
        while line := stream.readline(MAX_LINE_BYTES + 1):
            number += 1
            if len(line) > MAX_LINE_BYTES:
                raise FlySecError(f"Oversized EMBER2024 line: {path.name}:{number}")
            if not line.strip():
                continue
            yield number, mapping(parse_json(line.decode("utf-8")), "record")
