# Migration to 0.5.0

## Reuse EMBER2024 prepared inputs; retrain readouts

The feature-v3 width (2,568), encoder contract, prepared dataset format and temporal roles are unchanged from 0.4. A compatible prepared snapshot is loaded fully into RAM with no re-download or re-vectorization required.

Model artifacts retain the explicit v3 RAM format but include the runtime implementation fingerprint. **Retrain v0.4 models** rather than editing their manifests or bypassing integrity checks. This release rejects another implementation's readout even though conformance tests match the old numerical behavior. A new raw-data preparation includes the new vectorizer source hash, so its dataset identity differs; reuse its own manifest for later evaluation.

## Installation and defaults

Add the optional `speed` extra for native sparse loops:

```bash
python -m pip install -e ".[dev,ember,download,speed]"
```

`--kernel auto` uses Numba when installed and NumPy/SciPy otherwise. Explicit `--kernel numba` fails with an installation hint when absent. `--kernel numpy` selects the portable implementation deliberately. There is no on-disk JIT cache.

The SGD batch remains **2,048 rows**, unlike the earlier v0.3-to-v0.4 batch change. A separate inner neural tile now defaults from circuit width. At 2,048 neurons this is 64 rows. Override with `--neural-batch-size` only after benchmarking; it does not change SGD batches.

Numerical workers default to the smaller of 32 and available physical CPU capacity. Raw decoding defaults to at most eight processes and skips spawning for source payloads below 2 MiB. `--workers`, `--threads` and `--ingest-workers` are independent stage budgets, not multiplied concurrent pools. Raw workers stop before model fitting.

The live neural cache now has one allocation, not raw and standardized copies. Numeric arrays remain RAM-only. Existing command names and the raw `--input` / prepared `--dataset` alternatives remain.

## Previous representations

EMBER2018, feature version 2 and old event-model artifacts are not compatible with this static-file model. Do not rename, pad, merge or relabel them as EMBER2024. The independent file-activity workflow remains separate.
