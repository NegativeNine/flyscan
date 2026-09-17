import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from flysec.cli import main
from flysec.io_utils import (
    FlySecError, load_arrays, new_directory, new_text_file, parse_json,
)


def test_numpy_archive_roundtrip(tmp_path):
    path = tmp_path / "arrays.npz"
    np.savez_compressed(path, a=np.arange(10))
    np.testing.assert_array_equal(load_arrays(path, {"a"})["a"], np.arange(10))


def test_pickle_objects_refused(tmp_path):
    path = tmp_path / "unsafe.npz"
    np.savez_compressed(path, a=np.array([{"object": True}], dtype=object))
    with pytest.raises(FlySecError):
        load_arrays(path, {"a"})


def test_unknown_array_and_size_limit(tmp_path):
    path = tmp_path / "arrays.npz"
    np.savez_compressed(path, a=np.arange(100))
    with pytest.raises(FlySecError):
        load_arrays(path, {"wrong"})
    with pytest.raises(FlySecError):
        load_arrays(path, {"a"}, max_bytes=10)


def test_huge_forged_shape_refused_before_allocation(tmp_path):
    payload = io.BytesIO()
    np.lib.format.write_array_header_1_0(payload, {
        "descr": "<f8", "fortran_order": False, "shape": (10**12,),
    })
    path = tmp_path / "forged.npz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.npy", payload.getvalue())
    with pytest.raises(FlySecError, match="bounded payload"):
        load_arrays(path, {"a"})


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'])
def test_bad_json_rejected(text):
    with pytest.raises(FlySecError):
        parse_json(text)


def test_directory_transaction_rolls_back(tmp_path):
    target = tmp_path / "output"
    with pytest.raises(RuntimeError):
        with new_directory(target) as staging:
            (staging / "partial").write_text("partial")
            raise RuntimeError("fail")
    assert not target.exists()
    assert not list(tmp_path.glob(".output-*"))


def test_file_transaction_rolls_back(tmp_path):
    target = tmp_path / "result.jsonl"
    with pytest.raises(RuntimeError):
        with new_text_file(target) as stream:
            stream.write("partial")
            raise RuntimeError("fail")
    assert not target.exists()


def test_file_transaction_no_overwrite(tmp_path):
    target = tmp_path / "result"
    target.write_text("existing")
    with pytest.raises(FlySecError):
        with new_text_file(target):
            pass
    assert target.read_text() == "existing"


def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    status = main(["features", "--events", str(tmp_path / "missing"), "--output", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert status == 2
    assert "error:" in captured.err
    assert "Traceback" not in captured.err


def test_cli_checksum(tmp_path, capsys):
    path = tmp_path / "input"
    path.write_text("data")
    assert main(["checksum", str(path)]) == 0
    assert len(json.loads(capsys.readouterr().out)["sha256"]) == 64


def test_source_checkout_entrypoint():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "flysec.py"), "--version"],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0
    from flysec import __version__
    assert result.stdout.strip() == __version__


def test_smoke_test_command(tmp_path, capsys):
    output = tmp_path / "smoke"
    assert main(["smoke-test", "--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert "SYNTHETIC GRAPH AND SYNTHETIC LOGS" in captured.err
    data = json.loads(captured.out)
    assert data["windows"] == 144
    assert (output / "results.jsonl").is_file()
    report = json.loads((output / "model/metrics.json").read_text())
    assert report["portable_replay_verified"] is True


def test_manifest_directory_symlink_refused(brain_dir, tmp_path):
    from flysec.brain import load_brain
    link = tmp_path / "linked-brain"
    try:
        link.symlink_to(brain_dir, target_is_directory=True)
    except OSError:
        pytest.skip("Platform does not permit creating test symlinks")
    with pytest.raises(FlySecError, match="symlink"):
        load_brain(link, allow_synthetic=True)


def test_cli_feature_and_inspect_commands(trained_bundle, tmp_path, capsys):
    assert main(["features", "--events", str(trained_bundle / "data/events.jsonl"),
                 "--output", str(tmp_path / "features.jsonl")]) == 0
    assert json.loads(capsys.readouterr().out)["windows"] == 120
    assert main(["inspect", "--brain", str(trained_bundle / "brain"), "--allow-synthetic-brain"]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "flysec.brain.v1"
    assert main(["inspect", "--model", str(trained_bundle / "model"), "--allow-synthetic-brain"]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "flysec.model.v1"


def test_cli_train_and_analyze_commands(trained_bundle, tmp_path, capsys):
    model = tmp_path / "new-model"
    assert main(["train", "--events", str(trained_bundle / "data/events.jsonl"),
                 "--labels", str(trained_bundle / "data/labels.csv"),
                 "--brain", str(trained_bundle / "brain"), "--output", str(model),
                 "--label-kind", "synthetic", "--allow-synthetic-brain", "--assume-complete-windows"]) == 0
    assert json.loads(capsys.readouterr().out)["research_only"]
    assert main(["analyze", "--events", str(trained_bundle / "data/events.jsonl"),
                 "--model", str(model), "--output", str(tmp_path / "scores.jsonl"),
                 "--allow-synthetic-brain", "--assume-complete-windows"]) == 0
    assert json.loads(capsys.readouterr().out)["windows"] == 120


def test_cli_prepare_brain_command(graph_source, tmp_path, capsys):
    assert main(["prepare-brain", "--input", str(graph_source / "edges.csv"),
                 "--provenance", str(graph_source / "provenance.json"),
                 "--output", str(tmp_path / "prepared"), "--neurons", "16",
                 "--allow-synthetic-brain"]) == 0
    assert json.loads(capsys.readouterr().out)["selection"]["retained_neurons"] == 16


def test_cli_sample_data_command(tmp_path, capsys):
    assert main(["sample-data", "--output", str(tmp_path / "data"), "--groups", "20"]) == 0
    assert json.loads(capsys.readouterr().out)["windows"] == 60
