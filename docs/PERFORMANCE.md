# Efficiency and 1 TB operation

## What 0.5 changes

This is one RAM-only Python application, not a new distributed system. Source files are read at the boundary; requested models, reports and optional reusable input snapshots are published at the output boundary. Numerical arrays, neural workspaces, labels, indices and scores remain ordinary RAM. No disk spill, file-backed memory maps, `/dev/shm` arrays or JIT disk cache is used.

The highest-cost repeated work was removed rather than hidden behind larger memory allocation:

- Feature hashing writes small dense vectors directly, with a bounded short-token cache. Weighted collisions use the original reference accumulation path. Count validation is batched, without accepting strings, bools, negative counts or nonfinite values.
- Large raw snapshots use bounded spawn processes to parse and vectorize. Results retain source order; the parent still enforces metadata/label/temporal boundaries and global SHA deduplication. Tiny files stay serial.
- Numerical workers process contiguous row shards and reuse neuron-major workspaces. Neural tiles are small enough for cache locality and independent of SGD batch size. Optional native CSR products write into existing buffers; the portable SciPy path still creates a bounded product temporary.
- Rounded neural outputs go directly into one float64 cache, standardized in place. The separate full float32 neural cache is gone. Preprocessing occurs once, not each epoch.
- LightGBM no longer disables neural scoring parallelism. Neural/direct scoring runs first, then one native-parallel tree prediction per partition/input.
- One stable tied-score ranking supplies all saved FPR thresholds, AUC, AP and confusion counts instead of repeatedly sorting the same scores.

Float64 normalization and recurrent arithmetic, float32 neural rounding, measured graph structure, seeded input mapping, number of recurrence steps and SGD objective/order are preserved. No fast math, approximate tanh, quantization, early termination or hidden subsampling is introduced. The initial multiplication by a known zero state remains skipped.

## Measured comparisons with v0.4

### Actual complete pipeline

`tools/benchmark_pipeline.py` launches the actual baseline and current source in separate fresh Python processes. Both receive the same raw inputs, artificial 2,048-neuron ring graph, four workers, eight training epochs, 256-row SGD batches and enabled LightGBM. It alternates run order and reports medians of **three runs per release**. The corpus has **8,190 generated training records, 1,020 normal test records and 64 challenge records**, totaling 30,987,574 raw feature bytes.

| Stage | v0.4 median | v0.5 median | Ratio |
|---|---:|---:|---:|
| Complete process wall clock | 13.969 s | 8.422 s | 1.66x |
| Raw ingestion and feature preparation | 9.206 s | 3.539 s | 2.60x |
| Training, including cold native setup | 2.687 s | 2.802 s | 0.96x |
| Holdout evaluation | 0.242 s | 0.121 s | 2.00x |

The complete ratio is **1.66x**, or approximately **39.7% lower wall time**, for this small synthetic run. Process startup, parsing, model fitting, artifact publication, evaluation and native initialization are included. Fixture generation is outside both timed subprocesses. Runtime dependencies are preinstalled for both releases.

**The training-only cold stage was about 4% slower**, not faster. Native initialization is visible on small jobs; do not present the kernel microbenchmark as total training acceleration. The full run nevertheless improved because preparation and evaluation became cheaper.

All trained numerical array hashes and holdout metrics were **exactly identical across both releases and all six runs**. No prepared `.dat` working dataset was produced. Timing results are in `validation/pipeline/summary.json`, with per-run records. This is generated data, not a malware efficacy result or a real EMBER throughput measurement.

### Matched component experiments

`tools/benchmark_efficiency.py` compares v0.4's literal reservoir against the new path, both starting with RAM vectors and identical graph/projection, precision, recurrence steps, outer batches and worker settings. Its optional vectorizer comparison imports the **actual v0.4 source**, not a newly approximated reference. Five-run medians:

| Component | v0.4 | v0.5 | Ratio |
|---|---:|---:|---:|
| Reservoir: 8,192 vectors, 256 neurons | 0.11115 s | 0.04298 s | 2.59x |
| Reservoir: 4,096 vectors, 2,048 neurons | 0.79377 s | 0.27012 s | 2.94x |
| Full v3 vectorizer: 1,024 generated records | 0.87055 s | 0.18969 s | 4.59x |
| Three FPR reports: 500,000 scores | 0.66777 s | 0.06568 s | 10.17x |

The two raw signed-log transform comparisons measured **1.94–1.95x**. The feature encoder measured **4.56–4.59x** across the two experiment files. The three-operating-point comparison measured **10.17–10.23x**; it measures reporting work, not detector throughput.

Neural and vectorizer arrays were bit-identical in both tests. The 256-neuron case has four active outer workers. The 2,048-neuron case has only two outer batches and therefore two active workers in **both** implementations, despite the four-worker budget. This avoids attributing different parallelism to the kernel.

Initial native setup was approximately 0.48–0.49 seconds in these component runs, recorded separately. Component timing starts after that warmup. The complete-pipeline experiment above includes it. Do not multiply component ratios to forecast an end-to-end speedup.

### Environment and uncertainty

Executed on Python 3.13.5/Linux with a **four-CPU quota and 4 GiB container RAM**, not on the intended 1 TB machine. Exact package versions are in `requirements-tested.txt`. Raw run times are preserved, including variance. These small repeated trials are not confidence intervals or a guarantee on other hosts. No full EMBER2024 corpus, measured fly connectome, real challenge efficacy, NUMA placement or large-host throughput was measured.

## RAM savings and capacity

At 2,626,000 official-training rows and 2,048 neurons:

| Retained array | Calculation | GiB |
|---|---|---:|
| All train/test/challenge feature inputs | 3,238,315 x 2,568 x 4 | 30.98 |
| Normalized official-training inputs | 2,626,000 x 2,568 x 8 | 50.24 |
| Single standardized neural cache | 2,626,000 x 4,096 x 8 | 80.14 |
| **Removed duplicate neural cache** | 2,626,000 x 4,096 x 4 | **40.07 saved** |

The removed allocation is a dimensional fact, **not a measured process-RSS reduction**. Metadata, scores, indexes, native allocator state, LightGBM structures and batch buffers are additional. Full-corpus feature validation uses bounded row batches rather than a full-corpus boolean temporary.

Conservative planner estimates using publisher counts, estimated metadata, 2,048-row SGD batches and **32 numerical workers**:

| Neurons | Fly + direct baseline | Including LightGBM |
|---:|---:|---:|
| 256 | 119.0 GiB | 235.1 GiB |
| 2,048 | 200.0 GiB | 316.1 GiB |
| 4,096 | 292.4 GiB | 408.6 GiB |
| 10,000 | 559.0 GiB | 675.1 GiB |

The planner sums conservative allocations, includes a 15% safety margin and a native LightGBM allowance, and may count non-overlapping lifetimes. Native memory is estimated, not guaranteed. At eight workers, the 2,048-neuron plus-LightGBM estimate is **311.6 GiB**, versus **360.4 GiB** in v0.4's planner. Do not interpret either as an observed peak.

`--memory-budget-gib 800` is an upper bound, not a request to allocate 800 GiB. An 800 GiB workload ceiling leaves headroom whether the host's "1 TB" is decimal or binary capacity. Admission also requires the estimate to fit currently available host/container RAM with headroom. No model resizing or disk fallback occurs when it fails.

## CPU settings

| Control | Default | Purpose |
|---|---|---|
| `--ingest-workers` | min(8, physical CPU capacity) | Strict raw JSON/feature processing; integer 1–32 when specified |
| `--workers` | min(32, native thread budget) | Shared-array numerical shards |
| `--threads` | Available physical cores within affinity/quota | Native stages, including LightGBM |
| `--neural-batch-size` | Width-dependent cache tile | Internal neural batch, not SGD |
| `--batch-size` | 2,048 | SGD and outer processing batches |
| `--kernel` | `auto` | Optional Numba or portable NumPy/SciPy |

Automatic inner tiles are 128 rows at 256 neurons, 64 at 2,048 and 32 at 4,096. These are conservative cache heuristics, not claims to have tuned every CPU. Explicit neural tiles may be 8–2,048 rows. Benchmark neighboring values without changing SGD's batch size when isolating kernel effects.

Raw processes are closed before numerical training starts. At most two chunks per process are outstanding; chunks hold up to 256 rows or 4 MiB, except a single allowed record may reach the existing 16 MiB limit. Parallel parsing is only started for source snapshots at least 2 MiB; `--ingest-workers 1` avoids startup or notebook multiprocessing constraints. Each worker receives a bounded chunk, not a serialized copy of the full dataset.

Native BLAS/OpenMP pools are limited during outer numerical work, avoiding worker-count times native-thread-count oversubscription. The two SGD heads can fit concurrently, but **each head has one updating thread**; no shared optimizer is mutated concurrently. More cores will not make every stage scale linearly. Large memory bandwidth and sparse graph locality can dominate.

Numba is optional (`pip install -e ".[speed]"`). It compiles shipped numerical functions in RAM once per fresh process, without fast math or on-disk caching. Explicit `--kernel numpy` is the portable control and can avoid native startup costs on tiny runs. Library/CPU differences can affect floating point; exact parity is established for the included cases, not every possible deployment.

## One-command operation

```bash
python -m pip install -e ".[dev,ember,download,speed]"

python flysec.py train-ember \
  --input data/ember2024-raw \
  --brain artifacts/brain \
  --output artifacts/ember2024-efficient \
  --memory-budget-gib 800 \
  --lightgbm
```

An existing measured brain is required. `--dataset` can replace `--input` to load a reusable prepared snapshot fully into RAM. Add `--evaluate-output` deliberately when ready to score the untouched holdouts; preparation and fitting never use those values to select normalization, epochs or thresholds.

The process does not configure swap, huge pages, CPU affinity, NUMA page placement or BIOS settings. On a multi-socket host, compare existing socket-local/interleaved policies and worker counts using its real topology rather than assuming one socket map. Contiguous row scheduling reduces unnecessary sharing but **is not automatic NUMA pinning**. No hardware-specific compiler flags or CPU instruction-set assumptions are shipped.

## Reproduce the comparisons

Extract the previous release separately, then use new output paths:

```bash
python tools/benchmark_efficiency.py --samples 4096 --neurons 2048 \
  --workers 4 --repeats 5 --baseline-source /path/to/v040/flysec \
  --output efficiency-2048.json

python tools/benchmark_efficiency.py --samples 8192 --neurons 256 \
  --workers 4 --repeats 5 --baseline-source /path/to/v040/flysec \
  --output efficiency-256.json

python tools/benchmark_pipeline.py --baseline-source /path/to/v040/flysec \
  --output pipeline-comparison --train-samples 8190 --test-samples 1020 \
  --neurons 2048 --workers 4 --batch-size 256 --epochs 8 --repeats 3 --lightgbm
```

Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` in the environment for the component comparison, as in the delivered runs. The pipeline tool sets these equally for both subprocesses. Benchmark output is create-only. Generated input fixtures and generated model artifacts are removed after comparison unless `--keep-fixtures` is specified; numeric computation itself uses RAM. Checksums, timing JSON and reports remain.

## Primary implementation references

- NumPy thread safety: https://numpy.org/doc/stable/reference/thread_safety.html
- Numba JIT and numerical settings: https://numba.readthedocs.io/en/stable/user/jit.html
- Python process executors: https://docs.python.org/3/library/concurrent.futures.html
- Public MurmurHash API: https://scikit-learn.org/stable/modules/generated/sklearn.utils.murmurhash3_32.html

These references inform implementation; they are not evidence of FlySec speed. The timing files above are the performance evidence.
