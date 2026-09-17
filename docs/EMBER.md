# EMBER2024 training guide

## Scope and source contract

FlySec 0.4 uses **EMBER2024 feature version 3**, with 2,568 float32 input columns. It trains malicious/benign classifiers. Family, behavior, file-property, packer, exploit, threat-group and capa metadata are retained for provenance but are **not prediction targets or input features** in this release.

Primary sources:

- Publisher repository: https://github.com/FutureComputing4AI/EMBER2024
- Publisher dataset and Apache-2.0 metadata: https://huggingface.co/datasets/joyce8/EMBER2024
- Pinned numerical source: https://github.com/FutureComputing4AI/EMBER2024/blob/0ef753e81d98bf209f71b03cd331dfc190b5b54d/src/thrember/features.py
- Pinned warnings: https://github.com/FutureComputing4AI/EMBER2024/blob/0ef753e81d98bf209f71b03cd331dfc190b5b54d/src/thrember/pefile_warnings.txt

The publisher describes 2,626,000 normal training files from the first 52 collection weeks and 606,000 test files from the following 12, across Win32, Win64, .NET, APK, ELF and PDF. A separate challenge contains 6,315 malicious files initially undetected by the evaluated AV products. These are publisher counts, not records loaded during this delivery.

This is static-file analysis. Do not convert these inputs into invented process/file-activity events or claim ransomware-behavior detection.

## Acquisition

```bash
python -m pip install -e ".[download]"
python flysec.py download-ember --output data/ember2024-raw
```

The command accesses **only** `joyce8/EMBER2024` feature archives, not executable files or the separate capa function-byte corpus. It resolves the requested dataset revision once, checks archive sizes and LFS SHA-256 values at that commit, and verifies every ZIP before extraction. `download.json` records the resolved revision, checksums, file selection and extracted-file hashes.

Selection flags:

```bash
python flysec.py download-ember --file-type PE --output data/pe-raw
python flysec.py download-ember --file-type ELF --split train --output data/elf-train-raw
python flysec.py download-ember --split challenge --output data/challenge-raw
```

File types: `all`, `PE`, `Win32`, `Win64`, `Dot_Net`, `APK`, `ELF`, `PDF`. `PE` selects the first three. Splits: `all`, `train`, `test`, `challenge`. `all` includes the full challenge regardless of file-type filter; the challenge is not advertised as a per-type download.

Use `--revision` with a captured 40-character dataset commit for repeatable downloads, and `--cache-dir` to control storage. Completed archives remain in the Hugging Face cache, enabling reuse/resume. Extracted output is published only after successful verification. On retry, use the same cache and an unused output path. The downloader never deletes another process's cache files.

The archive layout is `{file_type}_{train|test}.zip` plus `challenge.zip`. Extracted JSONL basenames identify their role. ZIP extraction refuses absolute paths, traversal, links, special files, encryption, collisions and excessive sizes, and copies feature JSONL only. There is no `extractall()` or code execution. Safety ceilings: 40 GiB per archive, 256 GiB extracted payload, 100,000 archive entries. These are limits, not observed resource measurements.

### Offline import

Place publisher ZIPs in a directory and create a JSON object mapping their exact names to SHA-256 values obtained from trusted publisher metadata. Supply the immutable revision those values describe:

```bash
python flysec.py download-ember --archives downloaded-zips --checksums publisher-checksums.json --revision <40-character-dataset-commit> --file-type PE --output data/pe-raw
```

Replace the placeholder before running. Caller-supplied checksums verify consistency, not publisher authenticity. No automatic mirror or generated-data fallback is used.

## Preparation and data boundaries

The primary RAM-only path combines preparation and fitting without a saved feature dataset:

```bash
python flysec.py train-ember --input data/ember2024-raw --brain artifacts/brain --output artifacts/model --memory-budget-gib 800 --workers 8 --batch-size 2048 --lightgbm
```

Add `--evaluate-output results/holdouts.json` to explicitly evaluate after fitting while retaining the same corpus in memory. This is an additional requested action, not automatic test-set tuning. Normalization and neural features are computed once and cached in RAM across all epochs. Source JSON parsing is sequential; numerical batch extraction is parallel.

The following command is optional and creates a **durable input snapshot**, not an intermediate required by training:

```bash
python flysec.py prepare-ember --input data/ember2024-raw --output data/ember2024
```

RAM preparation discovers weekly `.jsonl` or `.jsonl.gz` files recursively. Each basename must contain an unambiguous `train`, `test` or `challenge` token. Train and test inputs are required; challenge is optional and recorded as absent rather than fabricated. Reject ambiguous names, symlinks, duplicate plain/gzip copies, duplicate JSON keys, nonfinite numeric values, malformed features and decompressed lines larger than 16 MiB.

Raw fields needed for supervised preparation:

| Field | Meaning |
|---|---|
| `sha256` | Lowercase 64-character file digest; identity only |
| `label` | Integer 0 or 1; null/-1 excluded in train and refused in test |
| `first_submission_date` | Official Unix seconds; explicit ISO exports also accepted |
| `file_type` | Win32, Win64, Dot_Net/.NET, APK, ELF or PDF; reporting only |
| `general`, `histogram`, `byteentropy`, `strings`, plus applicable PE blocks | Actual static numerical inputs |

Train timestamps must be in `[2023-09-24, 2024-09-22)` UTC; test timestamps in `[2024-09-22, 2024-12-15)`. Challenge records require `label=1` and have no imposed normal-test date interval. A challenge file is never reclassified as training because of its timestamp.

Unknown training labels are excluded **before** supervised normalization. Every raw SHA-256 is checked globally, even for excluded or sampled-out rows. Repeated hashes across any roles are errors. This does not detect related families, repackaged files or near-duplicate code.

`--sample-fraction 0.05` creates a pilot using seeded SHA-based train/test selection independent of labels, features, dates and row order. All supplied challenge records are retained. Sampling can leave a class absent and legitimately make training fail; no seed search or class repair is performed automatically.

### Optional durable input snapshot

The direct `train-ember --input` path retains these arrays and sidecars only in RAM. `prepare-ember` optionally publishes the following reusable input files. They are loaded with a one-time read, never memory-mapped:

| File | Encoding |
|---|---|
| `<role>.features.dat` | little-endian float32, N x 2568 |
| `<role>.labels.dat` | int8, N |
| `<role>.sha256.dat` | uint8, N x 32 |
| `<role>.submitted.dat` | little-endian int64 Unix seconds, N |
| `<role>.weeks.dat` | little-endian int32 Sunday ordinal date, N |
| `<role>.rows.dat` | little-endian int64 source row within role, N |
| `<role>.file_types.dat` | int8 file-type code, N |
| `<role>.metadata.jsonl` | Identity, provenance, label/tag and source-location sidecar |

Known original metadata fields are preserved, including family confidence, AV detection ratio, observation/analysis dates and capability labels. They never become model inputs. The input whitelist is the twelve feature blocks below; even a high-confidence malware label cannot enter it. The original JSONL is the authoritative source for fields not retained in the sidecar.

Manifest identity includes source-file hashes, sampling, schema, codebook, vectorizer source and warning-vocabulary identities. Locally supplied sources remain caller assertions. Checksums do not establish label quality. Artifacts marked synthetic require explicit flags and cannot be loaded as ordinary training data.

## Efficient ingestion without weaker validation

Large source snapshots are parsed and encoded in a bounded spawn process pool. `--ingest-workers` controls it; small inputs stay serial. At most two work items per worker are in flight, each bounded by 256 records or 4 MiB (a single permitted record can be larger). Returned results are consumed in original order. Metadata stays outside the feature whitelist, and the parent checks every SHA, label and temporal role, including excluded and sampled-out rows.

Direct MurmurHash encoding replaces tiny sparse-matrix allocations for ordinary hashes. Weighted bucket collisions fall back to the exact reference summation path. Small-token caching is bounded; long attacker-controlled tokens are not cached. No unsupported JSON parser shortcut replaces duplicate-key or finite-number checks.

## Exact numerical layout

Offsets are zero-based, end-exclusive; order is part of the model contract.

| Group | Columns | Width |
|---|---:|---:|
| `general` | 0:7 | 7 |
| `histogram` | 7:263 | 256 |
| `byteentropy` | 263:519 | 256 |
| `strings` | 519:696 | 177 |
| `header` | 696:770 | 74 |
| `section` | 770:994 | 224 |
| `imports` | 994:2276 | 1282 |
| `exports` | 2276:2405 | 129 |
| `datadirectories` | 2405:2439 | 34 |
| `richheader` | 2439:2472 | 33 |
| `authenticode` | 2472:2480 | 8 |
| `pefilewarnings` | 2480:2568 | 88 |

The first 696 columns are format-independent. For non-PE records, inapplicable blocks are zero-filled, whether empty in the export or omitted. Populated PE blocks in a non-PE record are rejected. A PE record must declare all PE blocks, although explicit empty blocks can represent missing parser output.

Numerical conventions follow the pinned thrember source. Byte histograms normalize by their totals; printable-character distribution uses its declared printable count. Imports use unsigned hashing; section/export/Rich hashing remains signed. The entry-section name is hashed as one token, unlike the removed v2 character-level convention. The 77 string-count names are sorted; PE warning positions follow the bundled 87-line upstream vocabulary.

**Two upstream numerical quirks are deliberately retained for representation compatibility:** the first export scalar is 128 when exports are nonempty, and the directory loop excludes the last supplied directory entry. These are not new semantic claims. Changing them would require a new feature encoder identity and retraining. Zero histogram totals and unknown vocabulary entries are refused rather than producing NaNs or silently shifting columns.

Tests cover exact layouts, hash calculations, key block values and the byte-identical warning vocabulary. An independent end-to-end run of the entire upstream thrember vectorizer on actual publisher records was **not** performed here. `tools/check_thrember.py` supports that comparison in a separately provisioned upstream environment.

## Training, without test leakage

```bash
python flysec.py train-ember --dataset data/ember2024 --brain artifacts/brain --output artifacts/ember2024-model --lightgbm
```

Validation defaults to the latest approximately 20% of retained **training** rows, rounded to a whole collection-week boundary. All samples in the cutoff week go to validation. `--validation-after 2024-07-07` chooses an explicit boundary; dates within a week are rounded down to that week's Sunday. Each side must contain both classes. File type, family, dates and partition names cannot become classifier columns.

Only fit training rows determine the signed-log transform's mean/std and neural readout scaling. Static vectors use `sign(x)*log1p(abs(x))`, standardization and clipping to [-8,8]. Every one of the 2,568 columns has four fixed connections into the circuit. The graph, input projection and recurrent weights remain fixed. Zero state is restored per file; the default eight updates are numerical relaxation steps, not biological milliseconds or event timestamps.

The fly readout and direct logistic baseline use RAM-cached, class-weighted SGD, identical training batches and epoch budgets. The best epoch is chosen on validation average precision independently for each. Optional LightGBM receives the same normalized static input information and the same splits; validation drives early stopping. This is a comparator, **not** reproduction of the publisher's tuned model.

Deployment thresholds maximize validation recall subject to `--target-fpr` (default 0.001, or 0.1%). Ties are processed together. Additional fixed thresholds are saved for budgets 0.01, 0.001 and 0.0001. No fit or threshold operation reads test/challenge values. Dataset validation may verify their hashes and metadata, and the audit records their identities; that is not statistical fitting.

**`train-ember` does not evaluate either holdout.** Its `metrics.json` reports validation only and explicitly records `holdouts_evaluated=false`. Epoch selection and thresholds are not refitted after adding validation rows to training.

## Evaluation

```bash
python flysec.py evaluate-ember --dataset data/ember2024 --model artifacts/ember2024-model --partition all --output results/holdouts.json
```

The report has separate `partitions.test` and, when supplied, `partitions.challenge`. It never pools challenge positives with ordinary test negatives or fits a new threshold from either set. `--partition challenge` fails when challenge data was absent at preparation.

Normal test metrics include precision, recall, ROC AUC, average precision, accuracy, confusion counts, achieved FPR and a Clopper-Pearson 95% FPR interval. Per-file-type slices expose differences masked by an aggregate score. The interval assumes independent benign examples, which exact-hash separation cannot guarantee.

Challenge reports detection rate/recall, TP and FN at the frozen thresholds. Precision, population accuracy, FPR, FPR interval, ROC AUC and average precision are null because the challenge does not contain negatives. Its thresholds come from **ordinary validation**, never from the challenge itself.

Operating-point keys are **validation FPR budgets**, not a promise that held-out FPR equals those numbers. For each, report both achieved ordinary-test FPR and challenge detection at the same saved threshold. With N benign validation examples, the empirical step is 1/N. A zero observed false-positive count is not a zero-risk guarantee.

Evaluation requires the prepared dataset identity saved by the model. Repeating evaluation is replay, not a new independent benchmark. Repeated architecture tuning after seeing test results compromises that holdout. No multi-label, family-held-out or cross-dataset benchmark is claimed.

## Execution controls

`--kernel auto|numpy|numba` chooses the sparse backend. `--neural-batch-size` controls cache-sized inner tiles, independently of the SGD `--batch-size`. Numerical workers own disjoint contiguous row shards and reusable buffers. Numba uses float64 arithmetic without fast math and does not persist compilation artifacts. Performance settings cannot reduce the graph, change feature width or subsample data silently.

LightGBM scoring follows parallel neural scoring in a separate native stage. It no longer disables neural parallelism. The same validation score ordering is reused for all saved FPR operating points; thresholds and tied-score rules are unchanged.

## Resources and inference

The full publisher sample counts would require `(2,626,000 + 606,000 + 6,315) * 2568 * 4 = 33,263,971,680` bytes (30.98 GiB) for numerical feature arrays. This is a dimensional calculation, not a measurement; metadata, raw JSONL, Hub cache and RAM workspaces are additional.

The single neural cache requires `retained_training_rows * 2 * neurons * 8` bytes. Each tile retains the existing float32 neural rounding before storing into this float64 allocation. Training-only statistics are fitted and the same allocation is standardized in place; there is no second full raw cache. Normalized static inputs remain float64 in RAM across all epochs. There are no file-backed arrays or temporary cache files. Optional LightGBM has its own RAM inputs and native structures. See PERFORMANCE.md for conservative planning estimates and the measured synthetic component benchmarks. No full-dataset or 1 TB timing/allocation was performed here.

```bash
python flysec.py score-ember --input new-features-v3.jsonl --model artifacts/ember2024-model --output results/new-scores.jsonl
```

Scoring requires a hash and valid v3 feature blocks; labels and dates are unnecessary. Optional file type is reporting metadata. The actual source snapshot bytes are checksummed before parsing; partial outputs are not published. The saved model embeds its prepared brain, projection, normalization, coefficients and frozen thresholds. Numeric arrays disallow object/pickle loading; optional LightGBM persists as checksummed text.

EMBER2018 arrays, v2 JSON and old readouts are intentionally incompatible. See [MIGRATION.md](MIGRATION.md). No raw executable extraction, automated response, live service or cloud dependency is introduced.
