# Development

Install with `python -m pip install -e ".[dev,ember,download,speed]"`. The download extra is not needed for offline unit tests; network behavior is mocked. Runtime targets Python 3.11 or later. Only the version recorded in VALIDATION.md was executed here.

```bash
python -m pytest -q --cov=flysec --cov-report=term-missing --cov-report=json:validation/coverage.json
python flysec.py smoke-test-ember --output smoke-run --lightgbm
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
```

The primary modules and boundaries are in ARCHITECTURE.md. Keep one v3 input contract, one dataset format and one model format. Do not restore a width-only v2 compatibility adapter or fabricate temporal events from static features.

## Required regression checks

Feature-block offsets, exact hash behavior, non-PE zero filling, known upstream numerical conventions, metadata exclusion, malformed inputs, weekly partitioning, duplicate isolation, challenge-only semantics, no holdout scoring during fit, perturbation tests that leave fitted arrays unchanged, artifact tampering, ZIP safety and package-data availability must remain covered.

Generated data tests are not security benchmarks. Mark synthetic data and artificial graphs separately and require explicit opt-ins. Never refresh expected accuracy values from real test data while tuning models.

## Upstream conformance

The numerical source reference is pinned in `ember_features.UPSTREAM_COMMIT`; warning vocabulary bytes are checked against the upstream Git blob identity. `tools/check_thrember.py` compares vectors against an installed upstream extractor on supplied v3 JSONL. Provision the pinned upstream version in a separate environment; the script does not download or execute binaries. This optional external comparison was not run for this delivery.

Any deliberate change to numerical conventions or vocabularies requires a new encoder identity and retraining. Package the warning text with the wheel. Do not silently replace the source reference with a moving branch. Core preparation does not import thrember, pefile or LIEF.

## Publishing

Run the complete offline suite, source smoke, wheel build and wheel-installed smoke from outside the source tree. Record what actually ran in VALIDATION.md, including skipped optional checks and lack of real-data training. Exclude caches, Python bytecode, temporary build directories, local datasets and learned real-data weights from source distribution. Keep model outputs create-only and preserve original input archives.

The file-activity workflow remains separately tested. Changes to shared serialization or graph routines must pass those existing tests as well.


## RAM invariants

`tests/test_memory_runtime.py` rejects calls to the NumPy memory-map constructor, trains after deleting the already-loaded dataset's source files, checks raw/persisted snapshot identity, verifies no normalization is called inside head epochs, compares worker counts and checks in-memory raw CLI evaluation. `tools/benchmark_efficiency.py` compares matched RAM component paths; `tools/benchmark_pipeline.py` invokes the actual baseline and current releases in separate processes. Both require explicit generated-data labeling and never claim malware accuracy.

Do not add joblib disk spill, `/dev/shm`-backed arrays, hidden feature caches or implicit sampling to rescue a failed RAM check. Keep `Runtime.check` an honest estimate, not a guarantee of OS reservation.

## Native / portable conformance

`tests/test_efficiency.py` checks weighted and unit hash collisions against the reference, strict count types, exact signed-log/clipping, single-sort rankings against sklearn, tiled/native/portable kernels, independent state resets, in-place cache normalization, parallel decoder ordering and malformed-record handling. Native-only cases skip when the optional dependency is absent; the CI matrix includes a native job as well as portable jobs.

Compare exact vectors before accepting an optimization. Any algorithmic approximation requires an explicit new experiment rather than hiding behind a performance flag. Preserve the SGD batch/order/weighting policy and keep all held-out values out of fit/normalization/selection.
