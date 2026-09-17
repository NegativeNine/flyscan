# Security notes

FlySec is an offline research application, not an endpoint protection product or an untrusted-input sandbox.

## Runtime behavior

The runtime reads only the input/export/artifact paths named by the operator and writes new output files/directories. Paths inside event records are treated lexically and are never opened or modified. It does not run samples, encrypt files, collect endpoint events, or execute containment actions. The explicit `download-ember` command performs an HTTPS feature-archive download; all analysis/training commands operate on local files.

The synthetic generator writes event descriptions only. Strings naming writes, renames, and deletes do not cause those operations on referenced files.

## Trust boundaries

Prefer curated exports and trusted model sources. Validation checks are not a replacement for process isolation, filesystem permissions, or resource quotas. Read source data using a low-privilege account; no production credentials are required by the application.

Model loading uses numeric arrays with object deserialization disabled. It inspects archive sizes and headers, validates graph indices before sparse computation, verifies expected filenames and checksums, and refuses artifact symlinks. No pickle or joblib object is loaded. Nevertheless, the numerical stack and file readers are software dependencies that need ordinary patching and vulnerability management.

A manifest and its files can be replaced together. Internal hashes detect accidental mismatch and changes against a trusted manifest; they do not establish publisher authenticity. Distribute trusted archive hashes through a separate channel when authenticity matters.

Large exports can still consume significant CPU, memory, and disk within configured limits. The optional Feather converter reads large local files and has different resource characteristics from core inference. Do not run adversarial file parsing with elevated privileges.

## EMBER-specific boundaries

The downloader resolves one immutable EMBER2024 dataset revision and verifies archive SHA-256 values against publisher LFS metadata at that revision and extracts only recognized feature JSONL files. It rejects links, path traversal, special files and oversized outputs. It does not request or execute malware binaries. Network failures and checksum mismatches are errors, not triggers for alternative sources or synthetic data.

Raw-feature lines are bounded before JSON parsing. Labels/family tags/sample IDs cannot become model features. Original test and challenge boundaries are retained, with whole-week validation inside training. AV detections, family/capability labels and source dates are excluded from numerical model inputs. Dataset file sizes are validated against fixed dtypes and dimensions before RAM allocation. Exact-SHA deduplication does not catch polymorphic or closely related families.

Only curated feature files and trusted model artifacts should be loaded. The optional LightGBM text reader and numerical libraries are native dependencies; numeric formats and checksums do not create a sandbox. Run with an unprivileged account and appropriate filesystem/resource limits.

Static-malware scores are not behavioral/ransomware probabilities. Never use this research classifier as an automatic destructive response policy.

## Sensitive outputs

Reports contain host and process identifiers, activity summaries, and hashes. Split audits contain labels and recording group IDs. Learned weights can reveal characteristics of training data. Treat model directories and reports as sensitive, even though raw event paths are not copied into score reports.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting on [NegativeNine/flyscan](https://github.com/NegativeNine/flyscan). Do not open a public issue for leaked weights that were meant to stay private, accidental publication of EMBER archives, or training-data path disclosure.

## Review outcomes

`not_flagged` is not a statement that a host is safe. `review` is not confirmation of ransomware. Do not connect scores to automatic blocking or recovery actions without a separately validated system and independent safeguards.

## Reporting a problem

This standalone archive has no hosted security-reporting service. Report defects through the private issue tracker or contact channel established by the repository owner. Do not publish sensitive log exports, credentials, or confidential model artifacts in public issue reports.


## RAM-first execution

0.4 has no disk-backed working-array fallback. Resource admission considers available RAM and visible container limits, but is not a hard memory reservation. Other jobs or native allocations can still exhaust memory. The application never disables swap or changes system NUMA policy automatically. Configure a dedicated no-swap workload externally when that guarantee is required.

The in-memory API accepts trusted `EmberDataset` objects. Files go through the validating raw/prepared loaders; do not manually construct a dataset with attacker-provided arrays and a forged manifest. Shared numerical inputs and sparse topology are read-only. Worker state/output row ranges are independent. Final model and report files remain sensitive artifacts.


## Efficient execution boundaries (0.5)

Optional Numba compiles shipped numerical functions only, not user feature strings or uploaded code. Kernels disable fast math and disk compilation caching. Input graphs are validated before native execution. Process workers receive bounded feature-record chunks and return numeric arrays plus whitelisted metadata; they do not execute malware or open paths described by a record.

Multiprocessing uses trusted internal Python IPC serialization. This is not permission to load arbitrary pickle model artifacts. Model arrays still disable object deserialization and hashes still verify the actual stored bytes. Hash caching is bounded to short tokens, raw chunks are bounded, and duplicate-key/type/finite checks remain enabled. Malformed work aborts final publication; there is no "fast unsafe parser" mode.
