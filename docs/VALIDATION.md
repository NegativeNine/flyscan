# Validation record: FlySec 0.5.0

Executed September 15, 2026, using Python 3.13.5/Linux. Exact scientific/runtime versions are in `requirements-tested.txt`. This is a code-validation record, **not EMBER2024 accuracy or a 1 TB hardware certification**.

## Executed checks

| Check | Observed result |
|---|---|
| Full source test suite | **290 passed**, 27.18 seconds including coverage |
| Runtime Python statement coverage | **92.10%**, 2,612/2,836 statements |
| New efficiency regression cases | 49 additional cases beyond the 241 v0.4 tests |
| Native and portable kernels | Compared against original equations; reset, tile and worker invariants exercised |
| Optional LightGBM | Training, persistence and scoring tests executed |
| Wheel build/install | `flysec-0.5.0-py3-none-any.whl` built and installed into a separate venv |
| Wheel import location | Confirmed installed package, not source checkout |
| Wheel end-to-end smoke | Passed with LightGBM, artificial wiring and synthetic raw v3 records |
| Source loading wheel-trained model | Complete source replay report exactly matched wheel holdout report |
| Portable CLI flags | `--kernel numpy --neural-batch-size 16 --ingest-workers 1` training executed |
| Smoke prepared `.dat` working files | **0** |
| Smoke Numba disk-cache files | **0** |
| Actual v0.4 versus v0.5 pipeline | Three runs each; trained numerical hashes and holdout metrics exactly matched |

The wheel environment reuses dependencies from `/opt/pyvenv/lib/python3.13/site-packages`; it is **not an independently downloaded dependency stack**. Initial isolated execution found those dependencies were not on its path. After the explicit shared-dependency path was configured, installed-wheel execution and replay passed. The source and wheel installation paths are recorded in `validation/wheel-check.json`.

Python coverage does not instrument machine instructions inside JIT kernels. Native correctness is tested by comparing outputs, not inferred from the line-coverage percentage. Optional upstream extraction, alternate Python versions and the GitHub-hosted CI matrix were not executed here.

## Regression protections

Feature contracts retain exact v3 widths/order, signed and unsigned hash behavior, weighted collisions, non-PE rules, vocabulary identities, metadata exclusions and finite/type checks. Parallel decoding is tested for preserved source order, identical manifests/arrays, duplicate JSON fields, malformed data and global cross-split duplicate rejection.

Numerical tests cover allocation reuse, no memory-map constructors, training after already-loaded input files are removed, no normalization inside SGD epochs, cached ranking versus independent sklearn metrics, tied thresholds, single-sort reporting and unchanged challenge semantics. Tests also cover per-worker buffer reuse, native products without allocating SciPy dot results, backend/tile bounds and LightGBM not serializing neural workers.

The existing leakage tests continue to perturb held-out features and labels and require fitted arrays, selected epochs and thresholds to remain unchanged. Ordinary test and positive-only challenge are reported separately; no false-positive metric is manufactured for a population without negatives. Artifact tampering, checksum verification and safe feature-ZIP extraction tests remain.

## Performance evidence

`validation/efficiency-256.json` and `validation/efficiency-2048.json` preserve all five component timings, environment/parameters, source hash and parity checks. `validation/pipeline/summary.json` preserves three actual subprocess runs per release, with startup/native initialization included. The complete generated-data pipeline was **1.66x faster**; the small cold training stage alone was **about 4% slower**. See PERFORMANCE.md for full tables and interpretation.

The environment has a four-CPU quota and 4 GiB RAM. All graphs and feature records in comparisons are artificial. No measured malware detection rates, real fly topology advantage, full-corpus run or server-scale throughput is claimed.

## Evidence files

`validation/pytest.log`, `coverage.json`, `coverage.xml`, `wheel-build.log`, `wheel-install.log`, `wheel-smoke.json`, `wheel-check.json`, `source-wheel-replay.json`, `portable-cli.json`, `memory-plans.json`, the two component benchmark JSON files and the per-run pipeline timing/report directory are included. Empty success stderr/stdout logs are normal. A synthetic report can be numerically perfect and still say nothing about real-world malware efficacy.

## Not performed

No live feature-dataset download, complete real EMBER2024 training, measured connectome experiment, real challenge evaluation, full upstream thrember parity run, 1 TB allocation, GPU/FPGA/NUMA benchmark or production deployment was performed. The download and measured-connectome import paths remain explicit inputs; there is no generated-data fallback disguised as real data.
