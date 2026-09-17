#!/usr/bin/env python3
"""Compare JSON-only vectors with an independently installed thrember.

Provision the pinned upstream source separately; this command does not fetch
or execute samples and never silently installs a dependency. All input rows,
including non-PE records with explicit empty blocks, use upstream's full layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flysec.ember_features import BLOCKS, UPSTREAM_COMMIT, iter_records, vectorize

FEATURE_BLOB = "fbfc8c61ee9689959f355e500456ffd5b4d5ee41"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        import thrember.features as reference
    except ImportError as exc:
        parser.error(f"Install the pinned upstream {UPSTREAM_COMMIT} and its dependencies separately: {exc}")
    source = Path(reference.__file__).read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    if blob != FEATURE_BLOB:
        parser.error(f"Upstream feature source differs from the pinned reference: {blob}")
    extractor = reference.PEFeatureExtractor()
    if extractor.dim != 2568:
        parser.error(f"Unexpected upstream full-vector dimension: {extractor.dim}")
    count, max_error = 0, 0.0
    for number, record in iter_records(args.input):
        # Only structurally inapplicable PE blocks may be omitted in FlySec's
        # JSON adapter. Supply the explicit empty values expected by upstream.
        expanded = dict(record)
        if record["general"]["is_pe"] == 0:
            for key, _ in BLOCKS[4:]:
                expanded.setdefault(key, {} if key in {"header", "section", "imports", "authenticode"} else [])
        ours = vectorize(record)
        expected = extractor.process_raw_features(expanded)
        error = float(np.max(np.abs(ours.astype(float) - expected.astype(float))))
        max_error = max(max_error, error)
        if not np.allclose(ours, expected, rtol=1e-6, atol=1e-7, equal_nan=False):
            raise SystemExit(f"Vector mismatch on input line {number}; maximum absolute difference {error}")
        count += 1
        if count == args.limit:
            break
    if count == 0:
        parser.error("No input feature records")
    print(json.dumps({"records": count, "reference_commit": UPSTREAM_COMMIT,
                      "reference_blob": blob, "max_absolute_difference": max_error,
                      "rtol": 1e-6, "atol": 1e-7,
                      "note": "Numerical conformance only; not a detection benchmark"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
