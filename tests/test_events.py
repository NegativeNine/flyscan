import json
from pathlib import Path

import numpy as np
import pytest

from flysec.events import (
    WindowConfig, export_windows, load_windows, parse_event, parse_timestamp,
)
from flysec.io_utils import FlySecError


def event(**changes):
    value = {"timestamp": "2026-09-15T12:00:00Z", "host_id": "host", "process_instance_id": "life-1",
             "operation": "write", "path": "/a/file.txt"}
    value.update(changes)
    return value


def write_events(tmp_path, values, name="events.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(value) for value in values) + "\n")
    return path


@pytest.mark.parametrize("value", ["2026-09-15T12:00:00", "bad", 42, None,
                                   "2026-09-15T12:00:60Z", "2026-02-31T12:00:00Z"])
def test_invalid_time(value):
    with pytest.raises(FlySecError):
        parse_timestamp(value)


def test_timezone_equivalence():
    assert parse_timestamp("2026-09-15T12:00:00Z") == parse_timestamp("2026-09-15T08:00:00-04:00")


@pytest.mark.parametrize("changes", [{"operation": "read"}, {"path": ""}, {"path": None},
                                     {"host_id": "\x00"}, {"operation": "rename"},
                                     {"previous_path": "/old"}, {"label": 1},
                                     {"process_instance_id": 42}, {"event_id": ""}])
def test_invalid_events(changes):
    with pytest.raises(FlySecError):
        parse_event(event(**changes))


def test_boundary_bins_and_windows(tmp_path):
    path = write_events(tmp_path, [event(timestamp="2026-09-15T12:00:04.999999Z"),
                                   event(timestamp="2026-09-15T12:00:05Z"),
                                   event(timestamp="2026-09-15T12:01:00Z")])
    windows = load_windows(path)
    assert len(windows) == 2
    assert windows[0].features[0, 1] == 1
    assert windows[0].features[1, 1] == 1
    assert windows[1].summary["events"] == 1
    assert windows[1].start == "2026-09-15T12:01:00Z"


def test_rename_counts_both_endpoints_and_union_summary(tmp_path):
    path = write_events(tmp_path, [event(operation="rename", previous_path="C:\\one\\a.txt", path="C:\\two\\a.bin"),
                                   event(timestamp="2026-09-15T12:00:06Z", operation="write", path="C:\\two\\a.bin")])
    window = load_windows(path)[0]
    assert window.features[0, 4] == 2
    assert window.features[0, 5] == 2
    assert window.summary["unique_files"] == 2
    assert window.summary["unique_directories"] == 2
    assert window.summary["extension_changing_renames"] == 1
    assert window.summary["events"] == 2


def test_extension_case_change_not_counted(tmp_path):
    path = write_events(tmp_path, [event(operation="rename", previous_path="/a/f.txt", path="/a/g.TXT")])
    assert load_windows(path)[0].summary["extension_changing_renames"] == 0


def test_input_order_and_ids_do_not_affect_features(tmp_path):
    values = [event(timestamp=f"2026-09-15T12:00:{second:02d}Z") for second in range(15)]
    first = load_windows(write_events(tmp_path, values, "a.jsonl"))[0]
    second = load_windows(write_events(tmp_path, list(reversed(values)), "b.jsonl"))[0]
    assert first.window_id == second.window_id
    np.testing.assert_array_equal(first.features, second.features)
    altered = [{**value, "host_id": "different", "process_instance_id": "renamed"} for value in values]
    third = load_windows(write_events(tmp_path, altered, "c.jsonl"))[0]
    assert first.window_id != third.window_id
    np.testing.assert_array_equal(first.features, third.features)


def test_process_and_host_isolation(tmp_path):
    path = write_events(tmp_path, [event(), event(host_id="other"), event(process_instance_id="life-2")])
    assert len(load_windows(path)) == 3


def test_duplicate_event_ids_rejected(tmp_path):
    with pytest.raises(FlySecError, match="Duplicate event_id"):
        load_windows(write_events(tmp_path, [event(event_id="same"), event(event_id="same")]))


def test_repeated_events_without_id_not_silently_deduplicated(tmp_path):
    assert load_windows(write_events(tmp_path, [event(), event()]))[0].summary["events"] == 2


def test_input_limits_and_empty_export(tmp_path):
    path = write_events(tmp_path, [event(), event()])
    with pytest.raises(FlySecError, match="Event limit"):
        load_windows(path, max_events=1)
    with pytest.raises(FlySecError, match="byte limit"):
        load_windows(path, max_line_bytes=20)
    with pytest.raises(FlySecError, match="No events"):
        load_windows(write_events(tmp_path, [], "empty.jsonl"))
    path = write_events(tmp_path, [event(), event(process_instance_id="other")], "windows.jsonl")
    with pytest.raises(FlySecError, match="Window limit"):
        load_windows(path, max_windows=1)


def test_malformed_json_contains_line_number(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(event()) + "\nnot JSON\n")
    with pytest.raises(FlySecError, match="line 2"):
        load_windows(path)


@pytest.mark.parametrize("config", [WindowConfig(61, 5), WindowConfig(60, 0), WindowConfig(True, 1),
                                     WindowConfig(100000, 5), WindowConfig(1000, 1)])
def test_invalid_window_configuration(config):
    with pytest.raises(FlySecError):
        config.validate()


def test_no_invented_empty_windows(tmp_path):
    path = write_events(tmp_path, [event(), event(timestamp="2026-09-15T13:00:00Z")])
    assert len(load_windows(path)) == 2


def test_template_contains_blank_labels(tmp_path):
    windows = load_windows(write_events(tmp_path, [event()]))
    export_windows(windows, tmp_path / "windows.jsonl", tmp_path / "labels.csv")
    content = (tmp_path / "labels.csv").read_text()
    assert "window_id,label,group_id,split" in content
    assert windows[0].window_id + ",,," in content
    with pytest.raises(FlySecError):
        export_windows(windows, tmp_path / "windows.jsonl")
