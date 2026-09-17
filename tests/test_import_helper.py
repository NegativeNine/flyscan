"""Test the helper's filtering rules without its optional PyArrow dependency."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from flysec.io_utils import FlySecError

spec = importlib.util.spec_from_file_location("import_malecns", Path(__file__).resolve().parents[1] / "tools/import_malecns.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def test_retain_only_induced_measured_edges():
    pre, post, weight = helper.filtered_batch(
        np.array([1, 1, 2, 3]), np.array([2, 9, 3, 1]), np.array([2., 3., 4., 5.]),
        np.array([1, 2, 3]))
    assert pre.tolist() == [1, 2, 3]
    assert post.tolist() == [2, 3, 1]
    assert weight.tolist() == [2., 4., 5.]


@pytest.mark.parametrize("pre,post,weight", [
    ([1.5], [2], [1]), ([-1], [2], [1]), ([1], [2], [0]), ([1], [2], [float("nan")]),
])
def test_bad_optional_import_columns(pre, post, weight):
    with pytest.raises(FlySecError):
        helper.validate_batch(np.array(pre), np.array(post), np.array(weight))


def test_arrow_converter_snapshots_inputs_and_reuses_decoded_batches(tmp_path, monkeypatch):
    """Exercise control flow without claiming installed Arrow/file compatibility."""
    import argparse
    import io
    from types import SimpleNamespace

    class Column:
        null_count = 0
        def __init__(self, values):
            self.values = np.asarray(values)
        def to_numpy(self, zero_copy_only=False):
            return self.values

    class Schema:
        def __init__(self, names):
            self.names = names
        def get_field_index(self, name):
            return self.names.index(name) if name in self.names else -1
        def __iter__(self):
            return iter([SimpleNamespace(name=n, type="test numeric") for n in self.names])

    class Batch:
        def __init__(self, columns):
            self.schema = Schema(list(columns))
            self.columns = [Column(v) for v in columns.values()]
            self.num_rows = len(self.columns[0].values)
            self.nbytes = sum(c.values.nbytes for c in self.columns)
        def column(self, index):
            return self.columns[index]

    class Reader:
        num_record_batches = 1
        def __init__(self, batch):
            self.batch, self.schema, self.calls = batch, batch.schema, 0
        def get_batch(self, index):
            self.calls += 1
            assert index == 0
            return self.batch

    annotation = Reader(Batch({"id": np.arange(1, 9)}))
    weights = Reader(Batch({"pre": [1, 2, 3, 4, 5, 6, 7, 8, 1, 99],
                            "post": [2, 3, 4, 5, 6, 7, 8, 1, 2, 1],
                            "weight": [1] * 8 + [2, 5]}))
    readers = {b"annotation": annotation, b"weights": weights}
    # No memory_map function exists in this fake backend.
    monkeypatch.setattr(helper, "_arrow", lambda: (
        SimpleNamespace(BufferReader=io.BytesIO),
        SimpleNamespace(open_file=lambda source: readers[source.getvalue()])))
    a, w = tmp_path / "annotations.feather", tmp_path / "weights.feather"
    a.write_bytes(b"annotation")
    w.write_bytes(b"weights")
    calls = []
    original = Path.read_bytes
    def read_once(path):
        if path in {a, w}:
            calls.append(path)
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read_once)
    output = tmp_path / "export"
    result = helper.convert(argparse.Namespace(weights=w, annotations=a, neurons=8, output=output,
                            id_column="id", pre_column="pre", post_column="post", weight_column="weight"))
    assert calls == [a, w]
    assert weights.calls == 1  # No second source read or Arrow batch decode.
    assert result["neurons"] == 8 and result["edges"] == 8
    assert "1,2,3" in (output / "edges.csv").read_text()
    assert helper.inspect(a)["storage"].startswith("RAM snapshot")


def test_arrow_snapshot_rejects_symlink(tmp_path):
    source = tmp_path / 'source'
    source.write_bytes(b'fixture')
    link = tmp_path / 'link'
    link.symlink_to(source)
    with pytest.raises(FlySecError, match='regular local source'):
        helper._snapshot(link)
