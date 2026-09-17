"""Harmless synthetic logs and an explicitly artificial wiring-test fixture.

No files are encrypted, deleted, renamed, or accessed by the event generator.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .brain import prepare_brain
from .events import iso_utc, load_windows
from .io_utils import FlySecError, canonical_json, new_directory, sha256_file, write_json
from .learning import analyze, train

WARNING = (
    "SYNTHETIC GRAPH AND SYNTHETIC LOGS: a plumbing test, not a biological "
    "experiment or a security detection benchmark."
)


def _sample_data(root: Path, seed: int, groups: int = 48) -> dict[str, Any]:
    if groups < 20 or groups > 1000 or groups % 2:
        raise FlySecError("Synthetic groups must be even and between 20 and 1000")
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = []
    truth = {}
    # Deliberately include benign bulk renames resembling suspicious sequences.
    ordinary = [(.50, .40, .05, .05), (.35, .40, .05, .20),
                (.15, .45, .30, .10), (.05, .45, .40, .10)]
    for group in range(groups):
        positive = group % 2
        host, process = f"host-{group:04d}", f"lifetime-{group:04d}"
        truth[host] = (positive, f"recording-{group:04d}")
        total_events = 0
        for window in range(3):
            probabilities = (.05, .45, .40, .10) if positive else ordinary[(group // 2) % len(ordinary)]
            n_events = int(rng.integers(55, 115))
            seconds = rng.uniform(0, 59.999, n_events)
            # Temporal ordering sometimes matters, but synthetic truth is not evidence.
            for second in seconds:
                choices = probabilities
                if positive and window % 2 == 1:
                    choices = (.05, .75, .15, .05) if second < 30 else (.05, .15, .70, .10)
                operation = str(rng.choice(["create", "write", "rename", "delete"], p=choices))
                file_number = int(rng.integers(0, max(8, n_events // 2)))
                directory = int(rng.integers(0, 5))
                original = f"/work/d{directory}/file{file_number}.dat"
                event = {
                    "timestamp": (start + timedelta(minutes=group * 4 + window, seconds=float(second))).isoformat(),
                    "host_id": host, "process_instance_id": process, "operation": operation,
                    "path": original, "event_id": f"e-{total_events:06d}",
                }
                if operation == "rename":
                    changed = rng.random() < (.72 if positive else .35)
                    event["previous_path"] = original
                    event["path"] = f"/work/d{directory}/file{file_number}_v2" + (".new" if changed else ".dat")
                total_events += 1
                events.append(event)
    rng.shuffle(events)
    with (root / "events.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(canonical_json(event).decode("utf-8") + "\n")
    windows = load_windows(root / "events.jsonl")
    with (root / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["window_id", "label", "group_id", "split"])
        for window in windows:
            label, group = truth[window.host_id]
            writer.writerow([window.window_id, label, group, ""])
    metadata = {
        "kind": "synthetic", "seed": seed, "events": len(events), "windows": len(windows),
        "groups": groups, "window_seconds": 60, "bin_seconds": 5,
        "warning": "Generated event descriptions only. No endpoint behavior is executed. Not a security benchmark.",
        "label_provenance": "Generator-assigned pattern label, not independently verified maliciousness",
        "events_sha256": sha256_file(root / "events.jsonl"),
        "labels_sha256": sha256_file(root / "labels.csv"),
    }
    write_json(root / "dataset.json", metadata)
    return metadata


def sample_data(output: str | Path, seed: int = 42, groups: int = 48) -> dict[str, Any]:
    with new_directory(output) as root:
        return _sample_data(root, seed, groups)


def _synthetic_graph(root: Path, n: int = 96) -> None:
    with (root / "edges.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pre_id", "post_id", "weight"])
        for neuron in range(n):
            for offset in (1, 7, 13):
                writer.writerow([f"fixture-{neuron:04d}", f"fixture-{(neuron + offset) % n:04d}",
                                 1 + (neuron + offset) % 5])
    write_json(root / "provenance.json", {
        "dataset": "ARTIFICIAL RING FIXTURE; NOT A FLY CONNECTOME", "release": "fixture-v1",
        "organism": "none; synthetic test fixture", "source_url": "urn:flysec:synthetic-fixture:v1",
        "license": "MIT", "citation": "FlySec deterministic artificial test fixture",
        "data_kind": "synthetic_test_fixture", "edge_sha256": sha256_file(root / "edges.csv"),
        "notes": "Only checks program wiring. Never represents biological measurements.",
    })


def smoke_test(output: str | Path, seed: int = 42) -> dict[str, Any]:
    with new_directory(output) as root:
        data = root / "data"
        data.mkdir()
        dataset = _sample_data(data, seed)
        fixture = root / "fixture"
        fixture.mkdir()
        _synthetic_graph(fixture)
        brain = prepare_brain(fixture / "edges.csv", fixture / "provenance.json",
                              root / "brain", neurons=96, seed=seed, allow_synthetic=True)
        trained = train(data / "events.jsonl", data / "labels.csv", root / "brain", root / "model",
                        seed=seed, label_kind="synthetic", allow_synthetic=True, complete_windows=True)
        analyzed = analyze(data / "events.jsonl", root / "model", root / "results.jsonl",
                           allow_synthetic=True, complete_windows=True)
        # Paths in the self-contained report refer to final, not temporary, output.
        trained["metrics_path"] = "model/metrics.json"
        analyzed["output"] = "results.jsonl"
        summary = {"warning": WARNING, "dataset": dataset, "brain_id": brain["brain_id"],
                   "training": trained, "analysis": analyzed,
                   "analysis_scope": "Replays the demonstration export, including training windows; not independent validation",
                   "held_out_metrics": "model/metrics.json uses the saved test groups only"}
        write_json(root / "smoke-summary.json", summary)
        (root / "WARNING.txt").write_text(WARNING + "\n", encoding="utf-8")
    return {"output": str(output), "warning": WARNING, "windows": dataset["windows"],
            "model_id": trained["model_id"], "held_out_metrics": str(Path(output) / "model/metrics.json")}
