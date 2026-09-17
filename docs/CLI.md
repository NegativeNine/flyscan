# Command-line reference

After installation, `flysec`, `python -m flysec` and `python flysec.py` are equivalent. JSON results go to stdout; errors to stderr. `--debug` enables tracebacks. Outputs are create-only. Allocation failures never invoke a disk fallback.

## EMBER2024

| Command | Required input | Main options |
|---|---|---|
| `download-ember` | `--output` | `--file-type`, `--split`, `--revision`, `--cache-dir`, offline `--archives`/`--checksums` |
| `prepare-ember` | `--input`, `--output` | Optional durable snapshot; `--sample-fraction`, `--seed`, `--data-kind`, `--memory-budget-gib` |
| `train-ember` | Exactly one of `--input`/`--dataset`, plus `--brain`, `--output` | `--evaluate-output`, `--epochs 8`, `--steps 8`, `--batch-size 2048`, `--workers`, `--threads`, `--memory-budget-gib`, `--lightgbm` |
| `evaluate-ember` | Exactly one of `--input`/`--dataset`, plus `--model`, `--output` | `--partition all/test/challenge`, `--batch-size`, `--workers`, `--threads`, `--memory-budget-gib` |
| `score-ember` | Feature JSONL `--input`, `--model`, `--output` | `--batch-size 2048`, `--workers`, `--threads`, `--memory-budget-gib` |
| `memory-plan` | None | `--dataset` or sample-count assumptions, `--neurons`, `--batch-size`, `--workers`, `--threads`, `--memory-budget-gib`, `--lightgbm` |
| `smoke-test-ember` | `--output` | Artificial-data RAM pipeline; `--seed`, optional `--lightgbm` |

Training also accepts `--alpha 0.0001`, `--target-fpr 0.001`, `--validation-fraction 0.2`, `--validation-after DATE`, and `--seed 42`.

`--input` on train/evaluate is a **directory** of raw publisher feature JSONL/gzip; on score it is one raw feature file. Training/evaluation `--dataset` means a previously prepared snapshot, which is read entirely into RAM. Never supply both.

`--sample-fraction` applies only to raw-directory input. For raw holdout replay, use the same fraction and `--seed` that created the model's dataset identity. Alternatively retain an optional prepared input snapshot. Dataset identity prevents accidentally evaluating a differently sampled population.

`--evaluate-output PATH` explicitly requests evaluation after fitting while the same dataset is still in RAM. The model's training metrics remain validation-only. Test and challenge are not pooled. Omitting the option never scores a holdout.

`--memory-budget-gib` is an upper bound for the planned workload, not a request for immediate allocation. Admission also considers actual available host/container RAM. CPU settings are capped by physical affinity/quota. Batches must be between 8 and 65,536 rows.

Artificial wiring and synthetic training data require separate `--allow-synthetic-brain` and `--allow-synthetic-data` flags. They are not valid substitutes for real security training. The dedicated smoke command enables them internally and labels all outputs.

## Efficiency controls

| Flag | Commands | Default and contract |
|---|---|---|
| `--kernel auto/numpy/numba` | train, evaluate, score | `auto` chooses installed native kernels, otherwise portable SciPy. Explicit numba needs `[speed]`. |
| `--neural-batch-size N` | train, evaluate, score, memory-plan | Automatic cache tile; explicit 8–2,048 rows. Independent of SGD batch size. |
| `--ingest-workers N` | prepare, train, evaluate, score | Up to eight CPU processes by default; explicit 1–32, capped by available physical CPUs. Used only for raw input. |
| `--workers N` | train, evaluate, score, memory-plan | Up to 32 numerical worker threads, capped by native CPU budget. |
| `--threads N` | train, evaluate, score, memory-plan | Available physical CPU capacity; limits native-parallel stages such as LightGBM. |

Small raw files avoid process-pool startup; `--ingest-workers 1` forces serial decoding, useful in interactive notebooks. Programmatic multiprocessing entry points must use an importable module and the usual `if __name__ == "__main__":` guard. The supplied CLI entry points already do so.

Native kernels compile once per fresh process, in RAM. They do not modify the source graph or create disk caches. A training artifact records its selected backend/tile; a scoring invocation may explicitly choose the portable backend without changing stored coefficients.

## Other local commands

`prepare-brain` accepts a measured edge CSV/gzip, provenance JSON and output directory, plus `--neurons`, `--seed`, `--recurrent-gain`, `--leak`, `--input-gain`, `--signed`, and the input-edge limit. See CONNECTOME.md.

`inspect` verifies a brain, model or prepared dataset. Dataset inspection loads the dataset into RAM and verifies the actual byte hashes; use `memory-plan` for a metadata-only capacity check.

`checksum PATH` prints a file SHA-256. `features`, `train`, `analyze`, `sample-data` and `smoke-test` remain the separate file-activity commands described in FILE_ACTIVITY.md.

Use `<command> --help` for every accepted flag. A nonzero exit code indicates failure; interrupted output publication does not deliberately overwrite an existing artifact. A separately requested evaluation can fail after a model was successfully published; the valid model is not deleted.
