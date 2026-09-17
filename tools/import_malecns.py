#!/usr/bin/env python3
"""Convert local official MaleCNS v1.0 Feather exports into a bounded edge CSV.

Optional dependency: pip install -e '.[malecns]'. This helper never downloads data.
Inspect the actual schema first. The runtime application does not require Arrow.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flysec.io_utils import FlySecError, new_directory, sha256_buffer, sha256_file, write_json  # noqa: E402
from flysec.runtime import Runtime  # noqa: E402

SOURCE = "https://male-cns.janelia.org/download/"
ATTRIBUTION = (
    "MaleCNS v1.0: FlyEM (HHMI Janelia), University of Cambridge Department of Zoology, "
    "MRC Laboratory of Molecular Biology, and Google Research. CC BY 4.0."
)


def _arrow():
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise FlySecError("Optional import dependency missing. Install with: pip install -e '.[malecns]'") from exc
    return pa, ipc


def _column_numpy(batch, column: str) -> np.ndarray:
    index = batch.schema.get_field_index(column)
    if index < 0:
        raise FlySecError(f"Missing column {column!r}. Available: {batch.schema.names}")
    values = batch.column(index)
    if values.null_count:
        raise FlySecError(f"Column {column} contains nulls; resolve them explicitly upstream")
    return values.to_numpy(zero_copy_only=False)


def validate_batch(pre: np.ndarray, post: np.ndarray, weight: np.ndarray) -> None:
    if (pre.dtype.kind not in "iu" or post.dtype.kind not in "iu"
            or np.any(pre < 0) or np.any(post < 0)):
        raise FlySecError("Body identifiers must be nonnegative integer columns, not floating point")
    if (weight.dtype.kind not in "fiu" or not np.isfinite(weight).all()
            or np.any(weight <= 0)):
        raise FlySecError("This contact-count converter requires finite positive weights")
    if pre.shape != post.shape or post.shape != weight.shape or pre.ndim != 1:
        raise FlySecError("Mismatched edge columns")


def filtered_batch(pre: np.ndarray, post: np.ndarray, weight: np.ndarray,
                   allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    validate_batch(pre, post, weight)
    mask = np.isin(pre, allowed) & np.isin(post, allowed)
    return pre[mask], post[mask], weight[mask].astype(np.float64)


def _snapshot(path: Path) -> bytes:
    """Read input once; hashes and Arrow operate on exactly these RAM bytes."""
    if not path.is_file() or path.is_symlink():
        raise FlySecError(f"Expected a regular local source file: {path}")
    before = path.stat()
    value = path.read_bytes()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise FlySecError("Source changed during RAM snapshot")
    return value


def inspect(path: Path, memory_budget_gib: float | None = None) -> dict:
    pa, ipc = _arrow()
    Runtime.create(memory_budget_gib=memory_budget_gib).check(
        path.stat().st_size * 2 + 64 * 1024**2, stage="Arrow input snapshot")
    payload = _snapshot(path)
    with pa.BufferReader(payload) as source:
        reader = ipc.open_file(source)
        return {"path": str(path), "record_batches": reader.num_record_batches,
                "storage": "RAM snapshot, no memory mapping", "sha256": sha256_buffer(payload),
                "columns": [{"name": field.name, "type": str(field.type)} for field in reader.schema]}


def convert(args) -> dict:
    pa, ipc = _arrow()
    all_annotated = bool(getattr(args, "all_annotated", False))
    if all_annotated:
        if args.neurons not in (0, 2048):
            pass
    elif not 8 <= args.neurons <= 10_000:
        raise FlySecError("neurons must be in 8..10000 unless --all-annotated")
    if args.weights.resolve() == args.annotations.resolve():
        raise FlySecError("Weights and annotations must be different source files")
    runtime = Runtime.create(memory_budget_gib=getattr(args, "memory_budget_gib", None))
    raw_size = args.weights.stat().st_size + args.annotations.stat().st_size
    runtime.check(raw_size * 2 + 256 * 1024**2, stage="connectome input snapshots")
    annotation_bytes, weight_bytes = _snapshot(args.annotations), _snapshot(args.weights)
    hashes = {"weights": sha256_buffer(weight_bytes), "annotations": sha256_buffer(annotation_bytes)}
    annotated = []
    annotation_size = 0
    with pa.BufferReader(annotation_bytes) as source:
        reader = ipc.open_file(source)
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            runtime.check(raw_size + annotation_size + batch.nbytes * 4 + 64 * 1024**2,
                          resident_bytes=raw_size + annotation_size, stage="annotation decoding")
            values = _column_numpy(batch, args.id_column)
            if values.dtype.kind not in "iu" or np.any(values < 0):
                raise FlySecError("Annotation identifiers must be nonnegative integers")
            annotated.append(values.astype(np.uint64))
            annotation_size += annotated[-1].nbytes
    if not annotated:
        raise FlySecError("No annotated neuron identifiers found")
    runtime.check(raw_size + annotation_size * 5 + 64 * 1024**2,
                  resident_bytes=raw_size + annotation_size, stage="annotation index")
    allowed = np.unique(np.concatenate(annotated))
    del annotated, annotation_bytes
    allowed.sort()
    strength = np.zeros(len(allowed), dtype=np.float64)
    processed_rows = 0
    # Retain decompressed numeric batches as well as the source snapshot.
    # The second pass does not reread the file or decompress Arrow again.
    batches = []
    resident = len(weight_bytes) + allowed.nbytes + strength.nbytes
    with pa.BufferReader(weight_bytes) as source:
        reader = ipc.open_file(source)
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            runtime.check(resident + batch.nbytes * 8 + 64 * 1024**2,
                          resident_bytes=resident, stage="connectome numeric batch")
            pre, post, weight = filtered_batch(
                _column_numpy(batch, args.pre_column), _column_numpy(batch, args.post_column),
                _column_numpy(batch, args.weight_column), allowed)
            for array in (pre, post, weight):
                array.flags.writeable = False
            batches.append((pre, post, weight))
            resident += pre.nbytes + post.nbytes + weight.nbytes
            processed_rows += batch.num_rows
            np.add.at(strength, np.searchsorted(allowed, pre), weight)
            np.add.at(strength, np.searchsorted(allowed, post), weight)
    participating = strength > 0
    if all_annotated:
        selected = np.sort(allowed[participating])
        method = "all annotated bodies with nonzero contact weight; induced CSR edges"
        requested = int(len(selected))
    else:
        # Strongly biased engineering selection, not a representative biological sample.
        ranked = np.lexsort((allowed, -strength))
        ranked = ranked[participating[ranked]][:args.neurons]
        selected = np.sort(allowed[ranked])
        method = "top annotated bodies by total incoming+outgoing contact weight; induced edges"
        requested = int(args.neurons)
    if len(selected) < 8:
        raise FlySecError("Fewer than 8 annotated bodies participate in the retained edges")
    pres, posts, weights = [], [], []
    for pre, post, weight in batches:
        pre, post, weight = filtered_batch(pre, post, weight, selected)
        if len(pre):
            pres.append(pre)
            posts.append(post)
            weights.append(weight)
        runtime.check(resident + sum(a.nbytes for a in pres + posts + weights) + 64 * 1024**2,
                      resident_bytes=resident, stage="induced connectome")
    if not pres:
        raise FlySecError("Selected bodies have no induced edges")
    pre = np.concatenate(pres)
    post = np.concatenate(posts)
    weight = np.concatenate(weights)
    del pres, posts, weights, batches
    idx_pre = np.searchsorted(selected, pre)
    idx_post = np.searchsorted(selected, post)
    del pre, post
    graph = sparse.csr_matrix((weight, (idx_post, idx_pre)), shape=(len(selected), len(selected)))
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    del weight, idx_pre, idx_post
    if graph.nnz < 1:
        raise FlySecError("Selected bodies have no induced edges")
    with new_directory(args.output) as root:
        np.savez_compressed(root / "graph.npz", data=graph.data, indices=graph.indices,
                            indptr=graph.indptr, shape=np.asarray(graph.shape, dtype=np.int64))
        if not all_annotated:
            with (root / "edges.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["pre_id", "post_id", "weight"])
                coo = graph.tocoo()
                order = np.lexsort((coo.row, coo.col))
                for r, c, w in zip(coo.row[order], coo.col[order], coo.data[order]):
                    writer.writerow([int(selected[c]), int(selected[r]), format(float(w), ".17g")])
        hashed = sha256_file(root / ("graph.npz" if all_annotated else "edges.csv"))
        provenance = {
            "dataset": "MaleCNS", "release": "v1.0", "organism": "Drosophila melanogaster",
            "source_url": SOURCE, "license": "CC-BY-4.0", "citation": ATTRIBUTION,
            "data_kind": "measured_connectome", "edge_sha256": hashed,
            "original_files_sha256": hashes,
            "columns": {"annotation_id": args.id_column, "pre": args.pre_column,
                        "post": args.post_column, "weight": args.weight_column},
            "conversion": {
                "method": method,
                "requested_neurons": requested, "selected_neurons": int(len(selected)),
                "selected_edges": int(graph.nnz), "weight_rows_scanned": processed_rows,
                "duplicate_pairs": "summed", "sign_assumption": "unsigned contact weights only",
                "storage": "RAM snapshots and CSR assembly; no memory mapping",
            },
            "notes": ("Full annotated induced connectome." if all_annotated else
                      "Biased reduced export, not a whole brain. ") +
                     "No inference of synaptic signs or cell dynamics. "
                     "Only label this v1.0 when the supplied files are from the official v1.0 release.",
        }
        write_json(root / "provenance.json", provenance)
        write_json(root / "selected-neurons.json", [str(int(value)) for value in selected])
    return {"output": str(args.output), "neurons": int(len(selected)), "edges": int(graph.nnz),
            "edge_sha256": provenance["edge_sha256"], "format": "csr" if all_annotated else "csv+csr"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    view = sub.add_parser("inspect")
    view.add_argument("path", type=Path)
    view.add_argument("--memory-budget-gib", type=float)
    conversion = sub.add_parser("convert")
    conversion.add_argument("--weights", type=Path, required=True)
    conversion.add_argument("--annotations", type=Path, required=True)
    conversion.add_argument("--output", type=Path, required=True)
    conversion.add_argument("--id-column", required=True)
    conversion.add_argument("--pre-column", required=True)
    conversion.add_argument("--post-column", required=True)
    conversion.add_argument("--weight-column", required=True)
    conversion.add_argument("--neurons", type=int, default=2048)
    conversion.add_argument("--all-annotated", action="store_true",
                            help="keep every annotated body with edges (full induced graph), not top-k")
    conversion.add_argument("--memory-budget-gib", type=float)
    args = parser.parse_args()
    try:
        result = inspect(args.path, args.memory_budget_gib) if args.command == "inspect" else convert(args)
        import json
        print(json.dumps(result, indent=2))
        return 0
    except (FlySecError, OSError, ValueError, MemoryError) as exc:
        print(f"import_malecns: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
