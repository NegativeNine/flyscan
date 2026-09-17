"""Local-only command-line interface. JSON to stdout; errors to stderr."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from . import __version__
from .brain import load_brain, prepare_brain
from .demo import WARNING, sample_data, smoke_test
from .events import WindowConfig, export_windows, load_windows
from .io_utils import FlySecError, sha256_file
from .learning import LABEL_KINDS, analyze, load_model, train
from .ember_data import load_dataset, prepare_dataset, read_raw_dataset, dataset_manifest
from .ember_download import download_ember
from .ember_model import (evaluate_ember, load_ember_model, score_ember, train_ember,
                          FORMAT as EMBER_MODEL_FORMAT)
from .ember_demo import smoke_test_ember, WARNING as EMBER_WARNING
from .io_utils import read_json
from .runtime import Runtime, training_memory_plan, memory_status, GIB


def _limits(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-events", type=int, default=1_000_000)
    parser.add_argument("--max-windows", type=int, default=100_000)


def _windows(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--bin-seconds", type=int, default=5)


def _synthetic(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--allow-synthetic-brain", action="store_true",
                        help="explicit opt-in for artificial wiring tests; never a biological benchmark")


def _kernel(parser):
    parser.add_argument("--kernel", choices=["auto", "numpy", "numba"], default="auto",
                        help="auto uses the optional native [speed] kernel when installed")
    parser.add_argument("--neural-batch-size", type=int,
                        help="cache tile rows, separate from SGD batch size; default graph-sized heuristic")


def _ingestion(parser):
    parser.add_argument("--ingest-workers", type=int,
                        help="raw JSON process workers; default min(8, physical cores); 1 disables spawning")


def _runtime(parser):
    parser.add_argument("--workers", type=int, help="parallel neural/normalization workers; default min(32, available physical cores)")
    parser.add_argument("--threads", type=int, help="native thread budget, capped by physical CPU affinity/quota")
    parser.add_argument("--memory-budget-gib", type=float, help="RAM workload ceiling in GiB; default 80%% of detected available RAM; never spill")


def _ember_source(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="prepared EMBER2024 snapshot; loaded fully into RAM")
    source.add_argument("--input", type=Path, help="raw feature JSONL directory; vectorize and keep data in RAM, no prepared files")
    parser.add_argument("--sample-fraction", type=float, default=1.0,
                        help="raw --input only: official-train SHA sample fraction")
    parser.add_argument("--test-sample-fraction", type=float, default=None,
                        help="raw --input only: official-test SHA sample fraction; default matches --sample-fraction")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flysec", description=
        "Local connectome-constrained security research. Static malware and file-activity research; no automated response.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--debug", action="store_true", help="show Python tracebacks for application errors")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-brain", help="import a pinned, measured connectivity CSV")
    prepare.add_argument("--input", required=True, type=Path, help="CSV/CSV.gz edges or graph.npz CSR export")
    prepare.add_argument("--provenance", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--neurons", type=int, default=2048)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--recurrent-gain", type=float, default=.9)
    prepare.add_argument("--leak", type=float, default=.5)
    prepare.add_argument("--input-gain", type=float, default=.5)
    prepare.add_argument("--signed", action="store_true", help="accept externally supplied signed weights; otherwise all-positive")
    prepare.add_argument("--max-input-edges", type=int, default=200_000_000)
    _synthetic(prepare)
    features = commands.add_parser("features", help="validate logs, export feature windows and an optional blank labels CSV")
    features.add_argument("--events", required=True, type=Path)
    features.add_argument("--output", required=True, type=Path)
    features.add_argument("--labels-template", type=Path)
    _windows(features)
    _limits(features)
    training = commands.add_parser("train", help="fit fly and baseline readouts; evaluate grouped held-out recordings")
    for argument in ("events", "labels", "brain", "output"):
        training.add_argument(f"--{argument}", required=True, type=Path)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--target-fpr", type=float, default=.05)
    training.add_argument("--label-kind", choices=sorted(LABEL_KINDS), default="unverified")
    training.add_argument("--assume-complete-windows", action="store_true")
    _windows(training)
    _limits(training)
    _synthetic(training)
    scoring = commands.add_parser("analyze", help="score an export with a saved model; never modify endpoint files")
    for argument in ("events", "model", "output"):
        scoring.add_argument(f"--{argument}", required=True, type=Path)
    scoring.add_argument("--assume-complete-windows", action="store_true")
    _limits(scoring)
    _synthetic(scoring)
    inspect = commands.add_parser("inspect", help="verify artifact integrity and print its manifest")
    kind = inspect.add_mutually_exclusive_group(required=True)
    kind.add_argument("--brain", type=Path)
    kind.add_argument("--model", type=Path)
    kind.add_argument("--dataset", type=Path)
    inspect.add_argument("--allow-synthetic-data", action="store_true")
    _synthetic(inspect)
    sample = commands.add_parser("sample-data", help="generate harmless, explicitly synthetic JSONL events and labels")
    sample.add_argument("--output", required=True, type=Path)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--groups", type=int, default=48)
    smoke = commands.add_parser("smoke-test", help="ARTIFICIAL graph + generated logs; offline plumbing test only")
    smoke.add_argument("--output", required=True, type=Path)
    smoke.add_argument("--seed", type=int, default=42)
    checksum = commands.add_parser("checksum", help="SHA-256 a downloaded export for its provenance manifest")
    checksum.add_argument("path", type=Path)
    download = commands.add_parser("download-ember", help="download verified EMBER2024 v3 feature ZIPs from the publisher")
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--file-type", choices=["all", "PE", "Win32", "Win64", "Dot_Net", "APK", "ELF", "PDF"], default="all")
    download.add_argument("--split", choices=["all", "train", "test", "challenge"], default="all")
    download.add_argument("--revision", default="main", help="Hub dataset revision; resolved to an immutable commit before downloading")
    download.add_argument("--cache-dir", type=Path)
    download.add_argument("--archives", type=Path, help="offline ZIP directory; also requires --checksums and immutable --revision")
    download.add_argument("--checksums", type=Path, help="JSON mapping of archive filename to publisher SHA256 for offline use")
    prepare_ember = commands.add_parser("prepare-ember", help="prepare all data in RAM and optionally persist a reusable input snapshot")
    _ingestion(prepare_ember)
    prepare_ember.add_argument("--input", type=Path, required=True)
    prepare_ember.add_argument("--output", type=Path, required=True)
    prepare_ember.add_argument("--sample-fraction", type=float, default=1.0)
    prepare_ember.add_argument("--test-sample-fraction", type=float, default=None)
    prepare_ember.add_argument("--seed", type=int, default=42)
    prepare_ember.add_argument("--memory-budget-gib", type=float)
    prepare_ember.add_argument("--data-kind", choices=["ember2024", "synthetic_test_fixture"], default="ember2024")
    ember_train = commands.add_parser("train-ember", help="train static-file fly + direct readouts; preserve official test partition")
    _ember_source(ember_train)
    _runtime(ember_train)
    _kernel(ember_train)
    _ingestion(ember_train)
    for argument in ("brain", "output"):
        ember_train.add_argument(f"--{argument}", type=Path, required=True)
    ember_train.add_argument("--brain-full", type=Path,
                            help="second measured connectome (full annotated graph); streamed, not cached")
    ember_train.add_argument("--full-epochs", type=int, help="SGD epochs for the full-brain head; default min(8, --epochs)")
    ember_train.add_argument("--disk-cache", type=Path,
                            help="optional memmap directory for normalized/neural matrices when RAM cannot hold them")
    ember_train.add_argument("--evaluate-output", type=Path,
                            help="explicit opt-in: evaluate frozen holdouts after fitting, reusing the RAM dataset")
    ember_train.add_argument("--seed", type=int, default=42)
    ember_train.add_argument("--steps", type=int, default=8, help="static input relaxation steps, NOT event bins")
    ember_train.add_argument("--epochs", type=int, default=8)
    ember_train.add_argument("--batch-size", type=int, default=2048)
    ember_train.add_argument("--alpha", type=float, default=.0001)
    ember_train.add_argument("--target-fpr", type=float, default=.001)
    ember_train.add_argument("--validation-fraction", type=float, default=.2)
    ember_train.add_argument("--validation-after", help="inclusive ISO date within official training; rounded down to the collection week")
    ember_train.add_argument("--lightgbm", action="store_true", help="add a stronger tree baseline; requires [ember] extra and more RAM")
    ember_train.add_argument("--lgbm-estimators", type=int, default=300)
    ember_train.add_argument("--lgbm-leaves", type=int, default=31)
    ember_train.add_argument("--lgbm-learning-rate", type=float, default=.05)
    ember_train.add_argument("--lgbm-stopping", type=int, default=20)
    ember_train.add_argument("--lgbm-min-child-samples", type=int, default=20)
    ember_train.add_argument("--lgbm-subsample", type=float, default=1.0)
    ember_train.add_argument("--allow-synthetic-data", action="store_true")
    _synthetic(ember_train)
    ember_score = commands.add_parser("score-ember", help="score EMBER2024 v3 feature JSONL, without opening any binaries")
    for argument in ("input", "model", "output"):
        ember_score.add_argument(f"--{argument}", type=Path, required=True)
    ember_score.add_argument("--batch-size", type=int, default=2048)
    _runtime(ember_score)
    _kernel(ember_score)
    _ingestion(ember_score)
    ember_score.add_argument("--decision-head", choices=["fly", "baseline", "lightgbm", "fly_full"], default="fly",
                            help="which stored threshold drives the CLI result field")
    ember_score.add_argument("--allow-synthetic-data", action="store_true")
    _synthetic(ember_score)
    ember_eval = commands.add_parser("evaluate-ember", help="evaluate separate EMBER2024 test/challenge populations with frozen thresholds")
    _ember_source(ember_eval)
    _runtime(ember_eval)
    _kernel(ember_eval)
    _ingestion(ember_eval)
    ember_eval.add_argument("--seed", type=int, default=42, help="raw input sampling seed; must match training")
    for argument in ("model", "output"):
        ember_eval.add_argument(f"--{argument}", type=Path, required=True)
    ember_eval.add_argument("--partition", choices=["all", "test", "challenge"], default="all")
    ember_eval.add_argument("--batch-size", type=int, default=2048)
    ember_eval.add_argument("--allow-synthetic-data", action="store_true")
    _synthetic(ember_eval)
    ember_smoke = commands.add_parser("smoke-test-ember", help="generated EMBER-shaped features + ARTIFICIAL graph; software test only")
    ember_smoke.add_argument("--output", type=Path, required=True)
    ember_smoke.add_argument("--seed", type=int, default=42)
    ember_smoke.add_argument("--lightgbm", action="store_true")
    plan = commands.add_parser("memory-plan", help="estimate RAM before loading the dataset; no feature arrays allocated")
    plan.add_argument("--dataset", type=Path, help="optional prepared data manifest for exact sizes")
    plan.add_argument("--neurons", type=int, default=2048)
    plan.add_argument("--train-samples", type=int, default=2626000)
    plan.add_argument("--test-samples", type=int, default=606000)
    plan.add_argument("--challenge-samples", type=int, default=6315)
    plan.add_argument("--batch-size", type=int, default=2048)
    plan.add_argument("--neural-batch-size", type=int)
    plan.add_argument("--lightgbm", action="store_true")
    plan.add_argument("--allow-synthetic-data", action="store_true")
    _runtime(plan)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        command = args.command
        if command == "prepare-brain":
            result = prepare_brain(args.input, args.provenance, args.output,
                neurons=args.neurons, seed=args.seed, recurrent_gain=args.recurrent_gain,
                leak=args.leak, input_gain=args.input_gain, signed=args.signed,
                allow_synthetic=args.allow_synthetic_brain, max_input_edges=args.max_input_edges)
        elif command == "features":
            windows = load_windows(args.events, WindowConfig(args.window_seconds, args.bin_seconds),
                                   max_events=args.max_events, max_windows=args.max_windows)
            export_windows(windows, args.output, args.labels_template)
            result = {"windows": len(windows), "output": str(args.output),
                      "labels_template": str(args.labels_template) if args.labels_template else None}
        elif command == "train":
            result = train(args.events, args.labels, args.brain, args.output,
                config=WindowConfig(args.window_seconds, args.bin_seconds), seed=args.seed,
                target_fpr=args.target_fpr, label_kind=args.label_kind,
                allow_synthetic=args.allow_synthetic_brain, complete_windows=args.assume_complete_windows,
                max_events=args.max_events, max_windows=args.max_windows)
        elif command == "analyze":
            result = analyze(args.events, args.model, args.output,
                allow_synthetic=args.allow_synthetic_brain, complete_windows=args.assume_complete_windows,
                max_events=args.max_events, max_windows=args.max_windows)
        elif command == "inspect":
            if args.brain:
                result = load_brain(args.brain, allow_synthetic=args.allow_synthetic_brain).manifest
            elif args.dataset:
                with load_dataset(args.dataset, allow_synthetic=args.allow_synthetic_data) as dataset:
                    result = dataset.manifest
            elif str(read_json(args.model / "manifest.json").get("format", "")).startswith("flysec.ember"):
                result = load_ember_model(args.model, allow_synthetic_brain=args.allow_synthetic_brain,
                                          allow_synthetic_data=args.allow_synthetic_data).manifest
            else:
                result = load_model(args.model, allow_synthetic=args.allow_synthetic_brain).manifest
        elif command == "sample-data":
            result = sample_data(args.output, args.seed, args.groups)
        elif command == "smoke-test":
            print(WARNING, file=sys.stderr)
            result = smoke_test(args.output, args.seed)
        elif command == "download-ember":
            result = download_ember(args.output, file_type=args.file_type, split=args.split, revision=args.revision,
                                     cache_dir=args.cache_dir, archives=args.archives, checksums=args.checksums)
        elif command == "prepare-ember":
            result = prepare_dataset(args.input, args.output, sample_fraction=args.sample_fraction,
                                      test_sample_fraction=args.test_sample_fraction,
                                      seed=args.seed, data_kind=args.data_kind, memory_budget_gib=args.memory_budget_gib, ingest_workers=args.ingest_workers)
        elif command == "train-ember":
            common = dict(seed=args.seed, steps=args.steps, epochs=args.epochs, batch_size=args.batch_size,
                          alpha=args.alpha, target_fpr=args.target_fpr, validation_fraction=args.validation_fraction,
                          validation_after=args.validation_after, lightgbm=args.lightgbm,
                          lgbm_estimators=args.lgbm_estimators, lgbm_leaves=args.lgbm_leaves,
                          lgbm_learning_rate=args.lgbm_learning_rate, lgbm_stopping=args.lgbm_stopping,
                          lgbm_min_child_samples=args.lgbm_min_child_samples, lgbm_subsample=args.lgbm_subsample,
                          allow_synthetic_brain=args.allow_synthetic_brain, allow_synthetic_data=args.allow_synthetic_data,
                          workers=args.workers, threads=args.threads, memory_budget_gib=args.memory_budget_gib,
                          kernel=args.kernel, neural_batch_size=args.neural_batch_size,
                          brain_full_path=args.brain_full, full_epochs=args.full_epochs,
                          disk_cache=args.disk_cache)
            if args.dataset and args.sample_fraction != 1.0:
                raise FlySecError("--sample-fraction applies to --input, not a prepared --dataset")
            if args.evaluate_output and args.evaluate_output.exists():
                raise FlySecError("Evaluation output already exists; choose a new path")
            if args.output.exists():
                raise FlySecError("Output already exists; choose a new path")
            if args.dataset and not args.evaluate_output:
                result = train_ember(args.dataset, args.brain, args.output, **common)
            else:
                from time import perf_counter
                started = perf_counter()
                context = (load_dataset(args.dataset, allow_synthetic=args.allow_synthetic_data,
                                        memory_budget_gib=args.memory_budget_gib) if args.dataset else
                           read_raw_dataset(args.input, sample_fraction=args.sample_fraction,
                                            test_sample_fraction=args.test_sample_fraction, seed=args.seed,
                                            data_kind="synthetic_test_fixture" if args.allow_synthetic_data else "ember2024",
                                            memory_budget_gib=args.memory_budget_gib, ingest_workers=args.ingest_workers))
                with context as data:
                    preparation_seconds = perf_counter()-started
                    result = train_ember(data, args.brain, args.output, **common)
                    result["data_preparation_seconds"] = preparation_seconds
                    result["prepared_dataset_written"] = False
                    if args.evaluate_output:
                        result["evaluation"] = evaluate_ember(data, args.output, args.evaluate_output,
                            batch_size=args.batch_size, allow_synthetic_brain=args.allow_synthetic_brain,
                            allow_synthetic_data=args.allow_synthetic_data, workers=args.workers,
                            threads=args.threads, memory_budget_gib=args.memory_budget_gib,
                            kernel=args.kernel, neural_batch_size=args.neural_batch_size)
        elif command == "score-ember":
            result = score_ember(args.input, args.model, args.output, batch_size=args.batch_size,
                                  allow_synthetic_brain=args.allow_synthetic_brain,
                                  allow_synthetic_data=args.allow_synthetic_data, workers=args.workers,
                                  threads=args.threads, memory_budget_gib=args.memory_budget_gib,
                                  ingest_workers=args.ingest_workers, kernel=args.kernel,
                                  neural_batch_size=args.neural_batch_size, decision_head=args.decision_head)
        elif command == "evaluate-ember":
            common = dict(batch_size=args.batch_size, partition=args.partition,
                          allow_synthetic_brain=args.allow_synthetic_brain, allow_synthetic_data=args.allow_synthetic_data,
                          workers=args.workers, threads=args.threads, memory_budget_gib=args.memory_budget_gib,
                          kernel=args.kernel, neural_batch_size=args.neural_batch_size)
            if args.dataset:
                if args.sample_fraction != 1.0:
                    raise FlySecError("--sample-fraction applies to --input, not a prepared --dataset")
                result = evaluate_ember(args.dataset, args.model, args.output, **common)
            else:
                with read_raw_dataset(args.input, sample_fraction=args.sample_fraction,
                         test_sample_fraction=args.test_sample_fraction, seed=args.seed,
                         data_kind="synthetic_test_fixture" if args.allow_synthetic_data else "ember2024",
                         memory_budget_gib=args.memory_budget_gib, ingest_workers=args.ingest_workers) as data:
                    result = evaluate_ember(data, args.model, args.output, **common)
        elif command == "memory-plan":
            runtime = Runtime.create(args.workers, args.threads, args.memory_budget_gib)
            if not 8 <= args.neurons <= 300000 or not 8 <= args.batch_size <= 65536:
                raise FlySecError("Plan neurons must be in [8, 300000] and batch size in [8, 65536]")
            counts = (args.train_samples, args.test_samples, args.challenge_samples)
            if any(n < 0 or n > 5_000_000 for n in counts) or args.train_samples < 1:
                raise FlySecError("Invalid plan sample counts")
            if args.dataset:
                m = dataset_manifest(args.dataset, allow_synthetic=args.allow_synthetic_data)
                n_train = m["partitions"]["train"]["samples"]
                all_bytes = sum((args.dataset / name).stat().st_size for name in m["files"])
            else:
                n_train = args.train_samples
                # Numerical values plus fixed metadata; unknown JSON sidecars
                # receive a conservative 2048-byte-per-record allowance.
                all_bytes = sum(counts) * (2568*4 + 54 + 2048)
            result = training_memory_plan(n_train, all_bytes, args.neurons, workers=runtime.workers,
                                          batch_size=args.batch_size, lightgbm=args.lightgbm, neural_batch_size=args.neural_batch_size)
            result["estimated_peak_gib"] = result["estimated_peak_bytes"] / GIB
            result["source"] = "prepared manifest" if args.dataset else "assumed publisher counts; JSON sidecars estimated"
            result["available_machine"] = memory_status()
            try:
                result["admission"] = runtime.check(result["estimated_peak_bytes"], stage="training preflight")
                result["fits_current_machine"] = True
            except FlySecError as exc:
                result["fits_current_machine"] = False
                result["reason"] = str(exc)
        elif command == "smoke-test-ember":
            print(EMBER_WARNING, file=sys.stderr)
            result = smoke_test_ember(args.output, seed=args.seed, lightgbm=args.lightgbm)
        elif command == "checksum":
            result = {"path": str(args.path), "sha256": sha256_file(args.path)}
        else:
            raise FlySecError("Unsupported command")
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except MemoryError:
        if args.debug:
            raise
        print("flysec: RAM allocation failed; no disk fallback. Reduce the workload or provide more memory.", file=sys.stderr)
        return 2
    except (FlySecError, OSError, UnicodeError, csv.Error, TypeError, KeyError, ValueError) as exc:
        if args.debug:
            raise
        print(f"flysec: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("flysec: interrupted; incomplete output was not published", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
