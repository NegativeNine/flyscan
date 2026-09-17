"""Harmless EMBER2024-shaped fixtures. No measured graph or malware samples."""
from __future__ import annotations

from datetime import date, timedelta
import hashlib
from pathlib import Path

import numpy as np

from .brain import prepare_brain
from .demo import _synthetic_graph
from .ember_data import read_raw_dataset
from .ember_features import (AUTH_FIELDS, BLOCKS, COFF_FIELDS, DIRECTORY_NAMES, DOS_FIELDS,
                             FILE_TYPES, OPTIONAL_FIELDS, submission_time)
from .ember_model import evaluate_ember, score_ember, train_ember
from .io_utils import canonical_json, new_directory, write_json

WARNING = "SYNTHETIC EMBER2024-SHAPED DATA AND ARTIFICIAL GRAPH: software plumbing only, not an EMBER2024 result."
TRAIN_DAYS = [date(2023, 9, 24) + timedelta(weeks=w) for w in (0, 10, 20, 30, 40, 50)]
TRAIN_NAMES = [f"{d.isoformat()}_train_fixture.jsonl" for d in TRAIN_DAYS]
TEST_NAME = "2024-09-22_test_fixture.jsonl"
CHALLENGE_NAME = "challenge_fixture.jsonl"


def fixture_record(index: int, label: int, submitted: str | int, seed: int = 42,
                   kind: str = "Win32") -> dict:
    """Complete raw v3 numerical record. Labels are generator-assigned only."""
    rng = np.random.default_rng(seed + index)
    histogram, printable = rng.integers(1, 100, 256).tolist(), rng.integers(1, 20, 96).tolist()
    is_pe = int(kind in FILE_TYPES[:3])
    starts = {"APK": [80, 75, 3, 4], "ELF": [127, 69, 76, 70], "PDF": [37, 80, 68, 70]}.get(kind, [77, 90, 144, 0])
    record = {"sha256": hashlib.sha256(f"SYNTHETIC-V3-{seed}-{index}".encode()).hexdigest(),
              "feature_version": 3, "first_submission_date": submission_time(submitted), "label": label,
              "file_type": kind, "family": "SYNTHETIC_NOT_A_FAMILY" if label == 1 else None,
              "family_confidence": .9 if label == 1 else None, "behavior": ["SYNTHETIC"] if label == 1 else [],
              "file_property": [], "packer": [], "exploit": [], "group": [],
              "general": {"size": int(sum(histogram)), "entropy": 6., "is_pe": is_pe, "start_bytes": starts},
              "histogram": histogram, "byteentropy": rng.integers(1, 10, 256).tolist(),
              "strings": {"numstrings": 30, "avlength": 12., "printables": sum(printable),
                          "printabledist": printable, "entropy": 5., "string_counts": {"url": 21 if label == 1 else 1}}}
    for name, _ in BLOCKS[4:]:
        record[name] = {} if name in {"header", "section", "imports", "authenticode"} else []
    if is_pe:
        coff = {k: 0 for k in COFF_FIELDS}
        coff.update(timestamp=1700000000, number_of_sections=1, sizeof_optional_header=224,
                    machine="IMAGE_FILE_MACHINE_AMD64" if kind == "Win64" else "IMAGE_FILE_MACHINE_I386",
                    characteristics=["EXECUTABLE_IMAGE"])
        opt = {key: 0 for key in OPTIONAL_FIELDS}
        opt.update(subsystem="IMAGE_SUBSYSTEM_WINDOWS_CUI", dll_characteristics=["NX_COMPAT"], magic=267,
                   major_linker_version=14, sizeof_code=4096, sizeof_headers=512)
        dos = {k: 0 for k in DOS_FIELDS}; dos.update(e_magic=23117, e_lfanew=128)
        record.update(header={"coff": coff, "optional": opt, "dos": dos},
                      section={"entry": ".text", "sections": [
                          {"name": ".text", "size": 4096, "entropy": 5., "vsize": 8192, "size_ratio": .3,
                           "vsize_ratio": .5, "props": ["MEM_READ", "MEM_EXECUTE"]}],
                          "overlay": {"size": 20, "size_ratio": .01, "entropy": 3.}},
                      imports={"KERNEL32.dll": ["GetLastError", "CloseHandle"]}, exports=["ExampleExport"],
                      datadirectories=[{"has_relocs": 1, "has_dynamic_relocs": 0}] + [
                          {"name": name, "size": i * 10, "virtual_address": i * 100} for i, name in enumerate(DIRECTORY_NAMES)],
                      richheader=[65537, 10, 65538, 5], authenticode={k: 0 for k in AUTH_FIELDS}, pefilewarnings=[])
    return record


def write_fixture(output: str | Path, *, seed: int = 42, challenge: bool = True) -> dict:
    with new_directory(output) as root:
        index = 0
        specs = [(name, d.isoformat(), 24, "train") for name, d in zip(TRAIN_NAMES, TRAIN_DAYS)]
        specs += [(TEST_NAME, "2024-09-22", 40, "test")]
        if challenge:
            specs += [(CHALLENGE_NAME, "2024-11-03", 12, "challenge")]
        for name, day, n, split in specs:
            with (root / name).open("w", encoding="utf-8") as stream:
                for row in range(n):
                    label = 1 if split == "challenge" else (-1 if split == "train" and row == 23 else (row // 6) % 2)
                    kind = FILE_TYPES[row % (2 if split == "challenge" else 6)]
                    stream.write(canonical_json(fixture_record(index, label, day, seed, kind)).decode() + "\n")
                    index += 1
        write_json(root / "SYNTHETIC_WARNING.json", {"warning": WARNING, "records": index})
    return {"output": str(output), "warning": WARNING, "records": index}


def smoke_test_ember(output: str | Path, *, seed: int = 42, lightgbm: bool = False) -> dict:
    with new_directory(output) as root:
        write_fixture(root / "raw", seed=seed)
        (root / "graph-source").mkdir()
        _synthetic_graph(root / "graph-source", 32)
        prepare_brain(root / "graph-source/edges.csv", root / "graph-source/provenance.json", root / "brain",
                      neurons=32, seed=seed, allow_synthetic=True)
        with read_raw_dataset(root / "raw", data_kind="synthetic_test_fixture", seed=seed) as dataset:
            prepared = dataset.manifest
            trained = train_ember(dataset, root / "brain", root / "model", seed=seed,
                                  epochs=3, batch_size=32, lightgbm=lightgbm,
                                  allow_synthetic_brain=True, allow_synthetic_data=True)
            evaluated = evaluate_ember(dataset, root / "model", root / "held-out.json", batch_size=32,
                                        allow_synthetic_brain=True, allow_synthetic_data=True)
        score_ember(root / "raw" / TEST_NAME, root / "model", root / "scores.jsonl",
                     allow_synthetic_brain=True, allow_synthetic_data=True)
        summary = {"warning": WARNING, "feature_version": 3, "feature_dimension": 2568,
                   "prepared_samples": prepared["partitions"], "model_id": trained["model_id"],
                   "held_out_samples": {p: r["metrics"]["fly"]["samples"] for p, r in evaluated["partitions"].items()},
                   "lightgbm_included": lightgbm, "execution_storage": "RAM only",
                   "prepared_dataset_written": False}
        write_json(root / "smoke-summary.json", summary)
        (root / "WARNING.txt").write_text(WARNING + "\n", encoding="utf-8")
    return {"output": str(output), **summary}
