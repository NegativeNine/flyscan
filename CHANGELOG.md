# Changelog

## 0.5.0

- Cache-tiled native/portable sparse reservoir with reused buffers, no disk JIT cache and unchanged precision.
- One in-place standardized neural cache instead of two full neural matrices.
- Strict bounded process-parallel raw parsing and vectorization with source-order replay.
- Exact direct hashing and bulk count validation; reference fallback for weighted collisions.
- Contiguous worker shards, ordered-row views and fewer preprocessing temporaries.
- Neural scoring remains parallel with LightGBM enabled; tree inference runs once per partition.
- One tied-score ranking reused across FPR thresholds and metric reports.
- Native/portable, parser, conformance and allocation regression tests; actual-v0.4 comparisons.
- Prepared EMBER2024 inputs remain compatible; old model fingerprints require retraining.


## 0.4.0

- Replaced all EMBER memory maps and disk neural caches with anonymous RAM arrays.
- Added raw-directory-to-training execution and optional explicit evaluation sharing one RAM dataset.
- Retained normalized static and neural features across epochs; no repeated epoch preprocessing.
- Parallelized independent normalization/reservoir batches and independent readout fitting.
- Reduced reservoir temporaries while preserving float64 dynamics and float32 output.
- Replaced the one-thread LightGBM restriction with an affinity/quota-aware native thread budget.
- Increased default batch size to 2,048 and exposed workers, threads and memory budget.
- Added memory admission, a dry-run planner, stage timings and reproducible synthetic benchmarks.
- Changed the optional Feather converter to RAM snapshots and reused decoded batches, without memory mapping.
- Kept feature-v3 semantics, split/threshold isolation, integrity checks and positive-only challenge reporting.
- Changed model format to v2; retraining required, existing v3 prepared data still loadable.


## 0.3.0

Replaced the EMBER2018/v2 implementation with EMBER2024/v3. New 2,568-column numerical mapping, all six file types, pinned warning vocabulary, SHA-verified publisher ZIP acquisition at immutable dataset revision, weekly JSONL discovery, Unix submission metadata, whole-week validation, optional independent malicious-only challenge and larger full-dataset row limits. Metadata sidecars preserve family/tag/AV evidence without leaking it into inputs.

Training now reports validation only. Explicit evaluation produces separate temporal-test/challenge reports, per-file-type slices and three validation-selected low-FPR operating points. New dataset/model format identifiers reject old artifacts. Replaced v2 fixtures, schema, downloader tests and documentation. Retained the separate event-analysis workflow and shared brain utilities. No raw malware parsing, new service, multi-dataset layer or real-data-trained model added.

## 0.2.0 (historical, no longer the EMBER contract)

Added an EMBER2018 feature-version-2 path with preparation, static reservoir training, direct logistic and optional LightGBM comparison, numeric persistence, provenance and tests.

## 0.1.0

Initial local file-activity experiment, measured-graph import, synthetic smoke test, grouped evaluation and numeric artifacts.
