"""A measured-topology adapter and a simplified, contractive recurrent reservoir.

This is not a spiking or physiologically complete fly-brain simulation.
"""
from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import gzip
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .events import FEATURE_NAMES
from .io_utils import (
    FlySecError, finite_float, load_arrays, new_directory, read_json,
    seal_manifest, sha256_file, verify_manifest, write_json,
)

BRAIN_FORMAT = "flysec.brain.v1"
BRAIN_FILES = {"graph.npz", "input.npz", "neurons.json"}
MAX_NEURONS = 300_000
MAX_GRAPH_EDGES = 200_000_000
GRAPH_ARRAY_MAX_BYTES = 8 * 1024 ** 3


@dataclass
class Brain:
    weights: sparse.csr_matrix
    input_map: np.ndarray
    neuron_ids: list[str]
    manifest: dict[str, Any]

    @property
    def brain_id(self) -> str:
        return self.manifest["brain_id"]

    @property
    def synthetic(self) -> bool:
        return self.manifest["source"]["data_kind"] == "synthetic_test_fixture"

    @property
    def leak(self) -> float:
        return float(self.manifest["dynamics"]["leak"])

    def encode(self, sequences: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Mean and final states. Reset to zero for every independent window."""
        x = np.asarray(sequences, dtype=np.float64)
        if (x.ndim != 3 or x.shape[1] < 1 or x.shape[1] > 256
                or x.shape[2] != len(FEATURE_NAMES) or not np.isfinite(x).all()):
            raise FlySecError("Reservoir input must be finite [windows, bins, 8]")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 512:
            raise FlySecError("batch_size must be an integer between 1 and 512")
        n = self.weights.shape[0]
        features = np.empty((len(x), 2 * n), dtype=np.float64)
        for offset in range(0, len(x), batch_size):
            batch = x[offset:offset + batch_size]
            state = np.zeros((len(batch), n), dtype=np.float64)
            total = np.zeros_like(state)
            for step in range(batch.shape[1]):
                drive = batch[:, step, :] @ self.input_map.T
                recurrent = self.weights.dot(state.T).T
                state = (1 - self.leak) * state + self.leak * np.tanh(recurrent + drive)
                total += state
            features[offset:offset + len(batch)] = np.concatenate(
                (total / batch.shape[1], state), axis=1)
        return features


def validate_source(value: Any, edge_hash: str | None = None) -> dict[str, Any]:
    required = {"dataset", "release", "organism", "source_url", "license", "citation",
                "data_kind", "edge_sha256"}
    if not isinstance(value, dict) or not required <= value.keys():
        raise FlySecError(f"Provenance requires: {', '.join(sorted(required))}")
    for key in required:
        if not isinstance(value[key], str) or not value[key].strip():
            raise FlySecError(f"Provenance field {key} must be non-empty text")
    if value["data_kind"] not in {"measured_connectome", "synthetic_test_fixture"}:
        raise FlySecError("data_kind must explicitly identify measured or synthetic connectivity")
    digest = value["edge_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise FlySecError("edge_sha256 must be a lowercase SHA-256 digest")
    if edge_hash is not None and digest != edge_hash:
        raise FlySecError("Connectome input does not match provenance edge_sha256")
    if value["data_kind"] == "measured_connectome":
        url = urlparse(value["source_url"])
        if url.scheme != "https" or not url.netloc:
            raise FlySecError("Measured-connectome provenance needs an HTTPS source URL")
        if "drosophila" not in value["organism"].casefold():
            raise FlySecError("FlySec expects a Drosophila connectivity dataset")
    return value


def _open_edges(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def read_csr_export(graph_path: Path, neuron_ids: list[str],
                    max_input_edges: int = MAX_GRAPH_EDGES) -> tuple[list[str], sparse.csr_matrix, dict[str, int]]:
    arrays = load_arrays(graph_path, {"data", "indices", "indptr", "shape"}, max_bytes=GRAPH_ARRAY_MAX_BYTES)
    shape = arrays["shape"]
    n = int(shape[0])
    if shape.dtype.kind not in "iu" or shape.shape != (2,) or n != int(shape[1]) or n != len(neuron_ids):
        raise FlySecError("CSR export shape does not match neuron id list")
    data, indices, indptr = arrays["data"], arrays["indices"], arrays["indptr"]
    if (data.ndim != 1 or len(data) != len(indices) or indptr.shape != (n + 1,)
            or not 1 <= len(data) <= max_input_edges):
        raise FlySecError("Invalid CSR export")
    weights = sparse.csr_matrix((data, indices, indptr), shape=(n, n))
    weights.sum_duplicates()
    weights.eliminate_zeros()
    weights.sort_indices()
    if not weights.nnz:
        raise FlySecError("CSR export has no edges")
    return [str(i) for i in neuron_ids], weights, {
        "input_rows": int(weights.nnz), "input_unique_nodes": n,
        "aggregated_nonzero_edges": int(weights.nnz),
    }


def read_edges(path: Path, signed: bool = False,
               max_input_edges: int = MAX_GRAPH_EDGES) -> tuple[list[str], sparse.csr_matrix, dict[str, int]]:
    if not 1 <= max_input_edges <= MAX_GRAPH_EDGES:
        raise FlySecError(f"Input edge limit must be 1..{MAX_GRAPH_EDGES}")
    mapping: dict[str, int] = {}
    pres: list[int] = []
    posts: list[int] = []
    weights: list[float] = []
    with _open_edges(path) as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["pre_id", "post_id", "weight"]:
            raise FlySecError("Edges require exactly the CSV header pre_id,post_id,weight")
        for line, row in enumerate(reader, start=2):
            if len(weights) >= max_input_edges:
                raise FlySecError("Input edge limit exceeded; preselect a smaller export first")
            if None in row or any(value is None for value in row.values()):
                raise FlySecError(f"Malformed edge row {line}")
            indices = []
            for name in ("pre_id", "post_id"):
                node = row[name]
                if (not node or node != node.strip() or len(node) > 128
                        or any(ord(c) < 32 for c in node)):
                    raise FlySecError(f"Invalid neuron identifier on row {line}")
                if node not in mapping:
                    mapping[node] = len(mapping)
                indices.append(mapping[node])
            weight = finite_float(row["weight"], f"edge weight on row {line}", -1e12 if signed else 0, 1e12)
            if weight == 0:
                raise FlySecError(f"Zero-weight edge on row {line}; omit absent connections")
            pres.append(indices[0])
            posts.append(indices[1])
            weights.append(weight)
    if not weights:
        raise FlySecError("The connectome CSV contains no edges")
    ids = sorted(mapping)
    permutation = np.empty(len(ids), dtype=np.int64)
    for new, node in enumerate(ids):
        permutation[mapping[node]] = new
    # W[post, pre] routes activity along the declared directed connection.
    matrix = sparse.coo_matrix((weights, (permutation[posts], permutation[pres])),
                               shape=(len(ids), len(ids)), dtype=np.float64).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if not matrix.nnz:
        raise FlySecError("All connections canceled after duplicate-edge aggregation")
    return ids, matrix, {"input_rows": len(weights), "input_unique_nodes": len(ids),
                         "aggregated_nonzero_edges": int(matrix.nnz)}


def select_connected(ids: list[str], matrix: sparse.csr_matrix, count: int,
                     seed: int) -> tuple[list[str], sparse.csr_matrix, dict[str, Any]]:
    if not 8 <= count <= MAX_NEURONS:
        raise FlySecError(f"Requested neurons must be between 8 and {MAX_NEURONS}")
    components, labels = connected_components(matrix, directed=True, connection="weak")
    sizes = np.bincount(labels)
    largest = int(np.argmax(sizes))
    members = np.flatnonzero(labels == largest)
    if len(members) < 8:
        raise FlySecError("The largest weakly connected component has fewer than 8 neurons")
    sub = matrix[members][:, members].tocsr()
    strengths = np.asarray(abs(sub).sum(axis=0)).ravel() + np.asarray(abs(sub).sum(axis=1)).ravel()
    root = int(np.argmax(strengths))
    if count >= len(members):
        chosen = list(range(len(members)))
        method = "largest weak component retained in full (requested >= component size)"
    else:
        method = "largest weak component, strongest-node root, seeded-neighbor BFS; induced subgraph"
        adjacency = (abs(sub) + abs(sub.T)).tocsr()
        adjacency.sort_indices()
        generator = np.random.default_rng(seed)
        queue = deque([root])
        queued = {root}
        chosen = []
        while queue and len(chosen) < min(count, len(members)):
            node = queue.popleft()
            chosen.append(node)
            neighbors = adjacency.indices[adjacency.indptr[node]:adjacency.indptr[node + 1]]
            for neighbor in generator.permutation(neighbors):
                neighbor = int(neighbor)
                if neighbor not in queued:
                    queued.add(neighbor)
                    queue.append(neighbor)
    selected = np.sort(members[np.asarray(chosen)])
    reduced = matrix[selected][:, selected].tocsr()
    reduced.sort_indices()
    strong_count, strong_labels = connected_components(reduced, directed=True, connection="strong")
    detail = {
        "method": method,
        "requested_neurons": count, "retained_neurons": len(selected),
        "retained_edges": int(reduced.nnz), "source_weak_components": int(components),
        "largest_source_component": int(len(members)),
        "root_neuron_id": ids[int(members[root])], "seed": seed,
        "retained_strong_components": int(strong_count),
        "largest_retained_strong_component": int(np.bincount(strong_labels).max()),
    }
    return [ids[int(i)] for i in selected], reduced, detail


def _input_map(n: int, seed: int, gain: float) -> np.ndarray:
    generator = np.random.default_rng(seed)
    result = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    driven = generator.choice(n, size=max(8, math.ceil(n * .25)), replace=False)
    # The first channel assignment guarantees coverage of all eight inputs.
    channels = generator.permutation(len(FEATURE_NAMES))
    for index, neuron in enumerate(driven):
        first = int(channels[index % len(channels)])
        second = int(generator.choice([i for i in range(len(channels)) if i != first]))
        result[neuron, first] = generator.choice([-1., 1.]) * gain / math.sqrt(2)
        result[neuron, second] = generator.choice([-1., 1.]) * gain / math.sqrt(2)
    return result


def prepare_brain(edge_path: str | Path, provenance_path: str | Path,
                  output: str | Path, *, neurons: int = 2048, seed: int = 42,
                  recurrent_gain: float = .9, leak: float = .5, input_gain: float = .5,
                  signed: bool = False, allow_synthetic: bool = False,
                  max_input_edges: int = MAX_GRAPH_EDGES) -> dict[str, Any]:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise FlySecError("seed must be an integer in [0, 2**32)")
    gain = finite_float(recurrent_gain, "recurrent_gain", 0.001, .999)
    leak = finite_float(leak, "leak", .001, 1)
    input_gain = finite_float(input_gain, "input_gain", .001, 10)
    edge_path = Path(edge_path)
    source = validate_source(read_json(provenance_path), sha256_file(edge_path))
    if source["data_kind"] == "synthetic_test_fixture" and not allow_synthetic:
        raise FlySecError("Synthetic graph refused. --allow-synthetic-brain is only for plumbing tests.")
    if edge_path.suffix.lower() == ".npz":
        ids_path = edge_path.with_name("selected-neurons.json")
        if not ids_path.is_file():
            raise FlySecError("CSR graph.npz needs sibling selected-neurons.json")
        ids, weights, stats = read_csr_export(edge_path, read_json(ids_path), max_input_edges)
    else:
        ids, weights, stats = read_edges(edge_path, signed, max_input_edges)
    if sha256_file(edge_path) != source["edge_sha256"]:
        raise FlySecError("Connectome input changed while being read")
    ids, weights, selection = select_connected(ids, weights, neurons, seed)
    max_row_sum = float(np.asarray(abs(weights).sum(axis=1)).max())
    weights = (weights * (gain / max_row_sum)).tocsr()
    input_map = _input_map(len(ids), seed, input_gain)
    manifest = {
        "format": BRAIN_FORMAT, "source": source, "import": stats, "selection": selection,
        "matrix_orientation": "row=post_id,column=pre_id", "feature_names": list(FEATURE_NAMES),
        "dynamics": {
            "model": "leaky-tanh, mean+final readout, zero reset per window",
            "recurrent_gain": gain, "original_max_absolute_row_sum": max_row_sum,
            "weight_scale": gain / max_row_sum, "leak": leak, "input_gain": input_gain,
            "sign_mode": "supplied signed weights" if signed else "all-positive contact weights; no inferred biology",
            "input_mapping": "seeded +/- mapping into 25% of neurons (minimum 8); two channels per driven neuron",
            "input_seed": seed,
        },
        "limitations": ["Reduced graph, not a whole-brain or spiking simulation",
                        "Input signs are engineering choices, not neurotransmitter estimates",
                        "Source metadata is a provenance assertion, not independent biological authentication"],
    }
    with new_directory(output) as temporary:
        np.savez_compressed(temporary / "graph.npz", data=weights.data,
                            indices=weights.indices, indptr=weights.indptr,
                            shape=np.asarray(weights.shape, dtype=np.int64))
        np.savez_compressed(temporary / "input.npz", input_map=input_map)
        write_json(temporary / "neurons.json", ids)
        sealed = seal_manifest(temporary, manifest, sorted(BRAIN_FILES), "brain_id")
    return sealed


def load_brain(path: str | Path, *, allow_synthetic: bool = False) -> Brain:
    root = Path(path)
    manifest = verify_manifest(root, BRAIN_FILES, "brain_id")
    if manifest.get("format") != BRAIN_FORMAT or manifest.get("feature_names") != list(FEATURE_NAMES):
        raise FlySecError("Unsupported brain format or input feature order")
    source = validate_source(manifest.get("source"))
    if source["data_kind"] == "synthetic_test_fixture" and not allow_synthetic:
        raise FlySecError("Synthetic brain refused; explicitly enable synthetic plumbing tests")
    arrays = load_arrays(root / "graph.npz", {"data", "indices", "indptr", "shape"},
                         max_bytes=GRAPH_ARRAY_MAX_BYTES)
    shape = arrays["shape"]
    if shape.dtype.kind not in "iu" or shape.shape != (2,) or shape[0] != shape[1]:
        raise FlySecError("Invalid graph shape")
    n = int(shape[0])
    data, indices, indptr = arrays["data"], arrays["indices"], arrays["indptr"]
    if (not 8 <= n <= MAX_NEURONS or data.ndim != 1 or indices.ndim != 1
            or indptr.shape != (n + 1,) or len(data) != len(indices)
            or not 1 <= len(data) <= MAX_GRAPH_EDGES
            or indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu"
            or indptr[0] != 0 or indptr[-1] != len(data)
            or np.any(indptr[1:] < indptr[:-1]) or np.any(indices < 0)
            or np.any(indices >= n)):
        raise FlySecError("Invalid CSR graph structure")
    weights = sparse.csr_matrix((data, indices, indptr), shape=(n, n))
    if not weights.has_canonical_format:
        raise FlySecError("Graph must have sorted indices and no duplicate entries")
    config = manifest.get("dynamics", {})
    gain = finite_float(config.get("recurrent_gain"), "recurrent_gain", .001, .999)
    finite_float(config.get("leak"), "leak", .001, 1)
    if float(np.asarray(abs(weights).sum(axis=1)).max()) > gain + 1e-10:
        raise FlySecError("Graph exceeds declared contraction bound")
    input_map = load_arrays(root / "input.npz", {"input_map"})["input_map"]
    if input_map.shape != (n, len(FEATURE_NAMES)) or not np.all(np.any(input_map != 0, axis=0)):
        raise FlySecError("Invalid input mapping or missing feature channel")
    ids = read_json(root / "neurons.json")
    if (not isinstance(ids, list) or len(ids) != n
            or any(not isinstance(value, str) or not value for value in ids)
            or len(set(ids)) != n):
        raise FlySecError("Invalid original neuron mapping")
    return Brain(weights, input_map, ids, manifest)
