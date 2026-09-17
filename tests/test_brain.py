import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from flysec.brain import Brain, load_brain, prepare_brain, read_edges, select_connected
from flysec.io_utils import FlySecError, read_json, sha256_file, write_json


def test_synthetic_opt_in_is_required(graph_source, tmp_path):
    with pytest.raises(FlySecError, match="Synthetic"):
        prepare_brain(graph_source / "edges.csv", graph_source / "provenance.json", tmp_path / "brain")


def test_roundtrip_graph_and_provenance(brain_dir):
    brain = load_brain(brain_dir, allow_synthetic=True)
    assert brain.weights.shape == (32, 32)
    assert len(set(brain.neuron_ids)) == 32
    assert np.max(np.asarray(abs(brain.weights).sum(axis=1))) <= .900000001
    assert np.all(np.any(brain.input_map != 0, axis=0))
    assert brain.manifest["matrix_orientation"] == "row=post_id,column=pre_id"
    with pytest.raises(FlySecError, match="Synthetic"):
        load_brain(brain_dir)


def test_direction_not_transposed(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("pre_id,post_id,weight\na,b,2\nb,c,3\n")
    ids, matrix, _ = read_edges(path)
    assert ids == ["a", "b", "c"]
    assert matrix[1, 0] == 2
    assert matrix[0, 1] == 0
    assert matrix[2, 1] == 3


def test_duplicate_contacts_are_aggregated(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("pre_id,post_id,weight\na,b,2\na,b,3\n")
    _, matrix, stats = read_edges(path)
    assert matrix[1, 0] == 5
    assert stats["input_rows"] == 2
    assert stats["aggregated_nonzero_edges"] == 1


def test_signed_mode_explicit(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("pre_id,post_id,weight\na,b,-2\n")
    with pytest.raises(FlySecError):
        read_edges(path)
    assert read_edges(path, signed=True)[1][1, 0] == -2


@pytest.mark.parametrize("row", ["a,b,nan", "a,b,inf", "a,b,0", "a,b,1,extra", "a,b", ",b,1"])
def test_bad_edges(row, tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("pre_id,post_id,weight\n" + row + "\n")
    with pytest.raises(FlySecError):
        read_edges(path)


def test_source_hash_mismatch(graph_source, tmp_path):
    with (graph_source / "edges.csv").open("a") as stream:
        stream.write("x,y,2\n")
    with pytest.raises(FlySecError, match="edge_sha256"):
        prepare_brain(graph_source / "edges.csv", graph_source / "provenance.json", tmp_path / "b",
                      allow_synthetic=True)


def test_largest_component_selection_connected_and_reproducible(graph_source):
    ids, matrix, _ = read_edges(graph_source / "edges.csv")
    ids_a, graph_a, info_a = select_connected(ids, matrix, 16, 42)
    ids_b, graph_b, info_b = select_connected(ids, matrix, 16, 42)
    assert ids_a == ids_b and info_a == info_b
    np.testing.assert_array_equal(graph_a.toarray(), graph_b.toarray())
    assert connected_components(graph_a, directed=True, connection="weak")[0] == 1
    assert graph_a.shape == (16, 16)


def test_select_connected_keeps_full_component_when_requested_ge_size(graph_source):
    ids, matrix, _ = read_edges(graph_source / "edges.csv")
    kept_ids, kept, info = select_connected(ids, matrix, len(ids), 42)
    assert kept.shape[0] == len(ids)
    assert info["retained_neurons"] == len(ids)
    assert "full" in info["method"]
    np.testing.assert_array_equal(kept.toarray(), matrix[np.arange(len(ids))][:, np.arange(len(ids))].toarray())


def test_state_reset_and_batch_equivalence(brain_dir):
    brain = load_brain(brain_dir, allow_synthetic=True)
    raw = np.random.default_rng(4).normal(size=(5, 12, 8))
    encoded = brain.encode(raw)
    np.testing.assert_allclose(encoded, brain.encode(raw, batch_size=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(encoded[0], brain.encode(raw[:1])[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(encoded[::-1], brain.encode(raw[::-1]), rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(encoded)) <= 1


def test_one_step_matches_equation(brain_dir):
    brain = load_brain(brain_dir, allow_synthetic=True)
    raw = np.ones((1, 1, 8))
    expected = brain.leak * np.tanh(brain.input_map @ raw[0, 0])
    actual = brain.encode(raw)[0]
    np.testing.assert_allclose(actual[:32], expected)
    np.testing.assert_allclose(actual[32:], expected)


def test_invalid_reservoir_input(brain_dir):
    brain = load_brain(brain_dir, allow_synthetic=True)
    for array in (np.ones((12, 8)), np.full((1, 12, 8), np.nan), np.ones((1, 0, 8))):
        with pytest.raises(FlySecError):
            brain.encode(array)
    with pytest.raises(FlySecError):
        brain.encode(np.ones((1, 12, 8)), batch_size=0)


def test_tampered_graph_rejected(brain_dir):
    with (brain_dir / "graph.npz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(FlySecError, match="checksum"):
        load_brain(brain_dir, allow_synthetic=True)


def test_gzip_csv_import(tmp_path):
    import gzip
    path = tmp_path / "edges.csv.gz"
    with gzip.open(path, "wt") as stream:
        stream.write("pre_id,post_id,weight\na,b,2\n")
    assert read_edges(path)[1][1, 0] == 2
