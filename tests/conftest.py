from pathlib import Path
import pytest

from flysec.brain import prepare_brain
from flysec.demo import _synthetic_graph, sample_data
from flysec.learning import train


@pytest.fixture
def graph_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _synthetic_graph(source, 32)
    return source


@pytest.fixture
def brain_dir(tmp_path, graph_source):
    root = tmp_path / "brain"
    prepare_brain(graph_source / "edges.csv", graph_source / "provenance.json", root,
                  neurons=32, allow_synthetic=True)
    return root


@pytest.fixture(scope="session")
def trained_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("training")
    source = root / "source"
    source.mkdir()
    _synthetic_graph(source, 32)
    prepare_brain(source / "edges.csv", source / "provenance.json", root / "brain",
                  neurons=32, allow_synthetic=True)
    sample_data(root / "data", seed=42, groups=40)
    train(root / "data/events.jsonl", root / "data/labels.csv", root / "brain", root / "model",
          allow_synthetic=True, complete_windows=True, label_kind="synthetic")
    return root
