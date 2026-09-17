"""Strict normalized events and order-independent, non-overlapping windows."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
import re
from typing import Any

import numpy as np

from . import FEATURE_SCHEMA
from .io_utils import FlySecError, canonical_json, identity, new_text_file, parse_json

FEATURE_NAMES = (
    "creates", "writes", "renames", "deletes", "unique_files",
    "unique_directories", "extension_changing_renames", "events",
)
OPERATIONS = {"create": 0, "write": 1, "rename": 2, "delete": 3}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
TIME_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$"
)


@dataclass(frozen=True)
class WindowConfig:
    window_seconds: int = 60
    bin_seconds: int = 5

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise FlySecError(f"{name} must be a positive integer")
        if self.window_seconds > 86400 or self.window_seconds % self.bin_seconds:
            raise FlySecError("Window must be at most one day and divisible by bin size")
        if self.bins > 256:
            raise FlySecError("At most 256 bins per window are supported")

    @property
    def bins(self) -> int:
        return self.window_seconds // self.bin_seconds


@dataclass(frozen=True)
class Event:
    timestamp: datetime
    host_id: str
    process_instance_id: str
    operation: str
    path: str
    previous_path: str | None = None
    event_id: str | None = None


@dataclass
class Window:
    window_id: str
    host_id: str
    process_instance_id: str
    start: str
    end: str
    features: np.ndarray
    summary: dict[str, int]

    def as_record(self, include_features: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "window_id": self.window_id, "host_id": self.host_id,
            "process_instance_id": self.process_instance_id,
            "start": self.start, "end": self.end,
            "activity_summary": self.summary, "feature_schema": FEATURE_SCHEMA,
        }
        if include_features:
            result["feature_names"] = list(FEATURE_NAMES)
            result["features"] = self.features.astype(int).tolist()
        return result


def iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not TIME_PATTERN.fullmatch(value):
        raise FlySecError("timestamp requires ISO 8601 with seconds and explicit timezone")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError as exc:
        raise FlySecError("Invalid timestamp") from exc


def _text(value: Any, field: str, maximum: int) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(char) < 32 for char in value)):
        raise FlySecError(f"{field} must be non-empty text without control characters")
    return value


def parse_event(value: Any) -> Event:
    required = {"timestamp", "host_id", "process_instance_id", "operation", "path"}
    allowed = required | {"previous_path", "event_id"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - allowed:
        raise FlySecError("Event has missing or unknown fields; normalize to the event schema")
    operation = value["operation"]
    if not isinstance(operation, str) or operation not in OPERATIONS:
        raise FlySecError("operation must be create, write, rename, or delete")
    path = _text(value["path"], "path", 8192)
    previous = value.get("previous_path")
    if operation == "rename":
        previous = _text(previous, "previous_path", 8192)
    elif previous is not None:
        raise FlySecError("previous_path is only allowed for rename events")
    event_id = value.get("event_id")
    if event_id is not None:
        event_id = _text(event_id, "event_id", 512)
    return Event(parse_timestamp(value["timestamp"]),
                 _text(value["host_id"], "host_id", 512),
                 _text(value["process_instance_id"], "process_instance_id", 512),
                 operation, path, previous, event_id)


def normalized_path(path: str) -> str:
    # Lexical only: never open or resolve a path supplied in an event.
    return str(PurePosixPath(path.replace("\\", "/")))


def extension(path: str) -> str:
    return PurePosixPath(normalized_path(path)).suffix.casefold()


def window_key(event: Event, config: WindowConfig) -> tuple[str, str, int]:
    elapsed = event.timestamp - EPOCH
    micros = ((elapsed.days * 86400 + elapsed.seconds) * 1_000_000
              + elapsed.microseconds)
    start_seconds = (micros // (config.window_seconds * 1_000_000)) * config.window_seconds
    return event.host_id, event.process_instance_id, start_seconds


def make_window_id(host: str, process: str, start: str, config: WindowConfig) -> str:
    return "win_" + identity([FEATURE_SCHEMA, host, process, start, asdict(config)])


class _Accumulator:
    def __init__(self, config: WindowConfig):
        self.values = np.zeros((config.bins, len(FEATURE_NAMES)), dtype=np.float64)
        self.files = [set() for _ in range(config.bins)]
        self.directories = [set() for _ in range(config.bins)]

    def add(self, event: Event, bin_index: int) -> None:
        self.values[bin_index, OPERATIONS[event.operation]] += 1
        self.values[bin_index, 7] += 1
        paths = [event.path] + ([event.previous_path] if event.previous_path else [])
        for path in paths:
            normalized = normalized_path(path)
            self.files[bin_index].add(normalized)
            self.directories[bin_index].add(str(PurePosixPath(normalized).parent))
        if event.operation == "rename" and extension(event.path) != extension(event.previous_path):
            self.values[bin_index, 6] += 1

    def finish(self) -> tuple[np.ndarray, dict[str, int]]:
        for index in range(len(self.files)):
            self.values[index, 4] = len(self.files[index])
            self.values[index, 5] = len(self.directories[index])
        summary = {name: int(self.values[:, index].sum())
                   for index, name in enumerate(FEATURE_NAMES)}
        # Whole-window cardinalities are unions, not sums of bin cardinalities.
        summary["unique_files"] = len(set().union(*self.files))
        summary["unique_directories"] = len(set().union(*self.directories))
        return self.values, summary


def load_windows(path: str | Path, config: WindowConfig = WindowConfig(), *,
                 max_events: int = 1_000_000, max_windows: int = 100_000,
                 max_line_bytes: int = 64 * 1024) -> list[Window]:
    config.validate()
    if min(max_events, max_windows, max_line_bytes) <= 0:
        raise FlySecError("Input limits must be positive")
    accumulators: dict[tuple[str, str, int], _Accumulator] = {}
    seen_ids: set[tuple[str, str]] = set()
    count = 0
    with Path(path).open("rb") as stream:
        line_number = 0
        while raw := stream.readline(max_line_bytes + 1):
            line_number += 1
            if len(raw) > max_line_bytes:
                raise FlySecError(f"Event line {line_number} exceeds byte limit")
            if not raw.strip():
                continue
            count += 1
            if count > max_events:
                raise FlySecError(f"Event limit exceeded ({max_events}); split the export")
            try:
                event = parse_event(parse_json(raw.decode("utf-8"), "event"))
                if event.event_id is not None:
                    dedup_key = (event.host_id, event.event_id)
                    if dedup_key in seen_ids:
                        raise FlySecError("Duplicate event_id within host; deduplicate upstream")
                    seen_ids.add(dedup_key)
                key = window_key(event, config)
                if key not in accumulators:
                    if len(accumulators) >= max_windows:
                        raise FlySecError(f"Window limit exceeded ({max_windows})")
                    accumulators[key] = _Accumulator(config)
                seconds = (event.timestamp - (EPOCH + timedelta(seconds=key[2]))).total_seconds()
                accumulators[key].add(event, int(seconds // config.bin_seconds))
            except (FlySecError, UnicodeDecodeError, OverflowError) as exc:
                raise FlySecError(f"Event line {line_number}: {exc}") from exc
    if not count:
        raise FlySecError("No events found; an empty export is not a clean bill of health")
    result = []
    for (host, process, seconds), accumulator in sorted(accumulators.items()):
        start_time = EPOCH + timedelta(seconds=seconds)
        start = iso_utc(start_time)
        values, summary = accumulator.finish()
        result.append(Window(make_window_id(host, process, start, config), host, process,
                             start, iso_utc(start_time + timedelta(seconds=config.window_seconds)),
                             values, summary))
    return result


def export_windows(windows: list[Window], output: Path,
                   labels_template: Path | None = None) -> None:
    if labels_template is not None and (labels_template.exists()
                                       or labels_template.resolve() == output.resolve()):
        raise FlySecError("Labels template must be a separate, new file")
    with new_text_file(output) as stream:
        for window in windows:
            stream.write(canonical_json(window.as_record()).decode("utf-8") + "\n")
    if labels_template is not None:
        with new_text_file(labels_template) as stream:
            writer = csv.writer(stream)
            writer.writerow(["window_id", "label", "group_id", "split"])
            for window in windows:
                writer.writerow([window.window_id, "", "", ""])
