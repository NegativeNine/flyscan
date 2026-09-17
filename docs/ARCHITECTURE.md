# Architecture

## One local in-memory pipeline

```text
Input boundary                         RAM working set                          Output boundary
raw JSONL/gzip or prepared files -> EmberDataset -> normalized X -> reservoir -> model + provenance
                                                -> normalized H -> SGD heads -> validation report
                                                                  LightGBM  -> optional holdout report
```

`EmberDataset` owns immutable NumPy arrays and metadata bytes for train, test and optional challenge. A raw source is snapshotted and hashed before parsing; raw Python objects are discarded after numerical extraction. A prepared snapshot is loaded with `np.fromfile`, hashed from the actual RAM buffer, and made read-only. No working array is backed by a file.

The same dataset can be passed to training and explicit evaluation in a single process. Durable numeric input snapshots remain optional. The CLI's `--input` path writes none. Final artifact publication is atomic/create-only and is distinct from computational scratch space.

## Fixed representation

Feature dimension remains 2,568. Metadata and labels never enter the encoder. Normal training/test/challenge roles and weekly validation are unchanged. See EMBER.md for the full feature contract and licensing references.

Signed log1p is computed once for each official-training vector, then its mean/std are fitted only on the training portion. The standardized and clipped float64 matrix remains in RAM. This contains both fitting and validation rows, but validation rows do not contribute to fitted statistics.

Each static input column has four fixed signed projections into the selected circuit. Connectivity, projection and dynamics are frozen. No internal synapse is trained.

```text
h(next) = (1 - leak) * h + leak * tanh(W @ h + B @ x)
```

Each sample begins with zero state. Updates are numerical relaxation steps, not behavioral time bins. Mean and final states cross the existing float32 output boundary. The raw neural features are standardized once using fitting rows only, retained as float64, and reused across every readout epoch. Rounded neural values are written directly into the final float64 cache, then that same allocation is standardized in place. Only a cache-sized float32 output tile is transient.

## Computation and concurrency

CSR graph/projection arrays are canonicalized before worker startup and made read-only. State is neuron-major and C-contiguous. In-place ufunc operations reduce full-state arithmetic temporaries. The known multiplication `W @ zero` is skipped on the first step.

A bounded thread executor assigns contiguous row shards, submitting O(workers), not O(batches), tasks. Inner tiles are sized for cache locality independently of SGD batches. `kernels.py` owns reusable workspaces; optional Numba sparse products write into preallocated outputs without fast math or a disk JIT cache. Each worker owns its current-state buffers and writes only its own output rows. Outputs are collected before downstream stages begin; failures propagate and abort final publication. Native thread pools are limited during outer-worker stages to prevent multiplicative oversubscription.

The fly and direct SGD heads can run concurrently, but each head has exactly one updating thread. Both use the same seed, sample order and epoch budget, with independently selected best validation epochs. No normalization occurs inside this epoch loop.

LightGBM, when requested, runs in a separate native-parallel stage. Its normalized input copies and internal data remain in RAM. During scoring the neural/direct models still use parallel workers, then one native-parallel LightGBM prediction stage runs. No Booster object is concurrently queried from multiple Python workers. Ordinary test and challenge stay separate and thresholds stay frozen.

`ingest.py` decodes bounded chunks in optional spawn workers, consumes them in source order and stops those workers before fitting. Hash/label/temporal checks remain in the parent. There is no full dataset copy per worker. `ranking.py` creates one stable tied-score ordering per model/partition and reuses it for AUC, AP, thresholds and confusion counts.

## Resource policy

`runtime.py` estimates the RAM working set, checks a user ceiling plus actual available memory, and accounts for visible container limits. It refuses a job that does not fit rather than spilling, shrinking the circuit or sampling without authorization. The preflight is not an OS reservation or guaranteed maximum. Memory pressure from other jobs and native allocators can invalidate an estimate.

The memory planner itemizes normalization caches, the single standardized neural cache, batch workspaces, indices and LightGBM allowances. No corpus is allocated to answer a planning request. See PERFORMANCE.md for calculations, measurements, NUMA limits and swap caveats.

## Final model

Format: `flysec.ember2024-v3.model.v2`.

- `weights.npz`: numeric projection, normalization and readout arrays; no pickle.
- `brain/`: measured-source graph and its provenance.
- `dataset-manifest.json`: source and prepared-byte identities, sample counts and sampling policy, not data vectors.
- `metrics.json`: validation-only metrics, phase timings, memory estimate and limitations.
- `splits.csv`: exact role/validation audit; not an input feature.
- `lightgbm.txt`: optional text model.
- `manifest.json`: hashes, implementation identity, thresholds and execution/training configuration.

The model is tied to this release's numerical implementation. Older readouts must be retrained; a schema-compatible prepared EMBER2024 dataset can be loaded directly into RAM. Raw data and measured graph availability remain explicit external inputs.

## Independent file-activity mode

The existing event-window model remains isolated in `events.py` and `learning.py`. It neither supplies data to nor loads model artifacts from this static-file pipeline. Its documentation is FILE_ACTIVITY.md. No multi-project integration is introduced.
