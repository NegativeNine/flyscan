# File-activity mode

**A small, local research application that passes file-activity patterns through a fixed fly-connectome network and flags windows for review.**

Event mode, retained in version **0.5.0**. One Python package. CPU execution. Local files. No database, cloud service, browser interface, endpoint agent, or automated response.

```text
Normalized event JSONL
  -> 60-second windows / twelve 5-second feature bins
  -> fixed, reduced connectome-constrained recurrent network
  -> trained logistic readout
  -> JSONL review scores + a matched conventional baseline
```

## What is implemented

The application imports a checksummed directed connectivity CSV, selects a connected subgraph, fixes an input mapping, and computes recurrent neural features. Training fits only normalization and small logistic readouts. A conventional classifier receives the same normalized time-bin information without the network. Both use the same grouped training, validation, and test partitions.

The source includes strict log validation, original-neuron provenance, reproducible state resets, grouped splitting, validation-only threshold selection, a held-out metrics report, paired group bootstrap intervals, numeric model persistence, integrity checks, CLI commands, tests, and an optional MaleCNS Feather conversion helper.

**This is not a validated ransomware detector.** `review` means investigate, not maliciousness confirmed. `not_flagged` does not establish safety. Scores are uncalibrated ranking values, not ransomware probabilities.

## Important data boundary

**No measured connectome or security-trained production model is bundled.** A measured-graph run requires connectivity you obtain from an appropriate source. The program refuses an artificial graph unless explicitly allowed.

The `smoke-test` command intentionally uses an **artificial ring graph and generated logs**, and marks every artifact accordingly. It checks software plumbing only. It must not be described as a fly-brain benchmark, a biological result, or real-world detection accuracy.

The optional official-data conversion path is documented in [CONNECTOME.md](CONNECTOME.md). The official MaleCNS site publishes bulk connectivity and annotation downloads [1].

## Quick start

Requires Python **3.11 or newer**. The delivered code was executed on Python **3.13.5 / Linux**. Other versions are compatibility targets, not a claim of local testing. Exact tested dependencies are in `requirements-tested.txt`.

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python flysec.py smoke-test --output smoke-run
python -m pytest -q
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python flysec.py smoke-test --output smoke-run
python -m pytest -q
```

Without activation, call `.venv\Scripts\python.exe` directly. No administrator privileges are needed for the application itself.

After installation, these entry points are equivalent:

```bash
flysec --help
python -m flysec --help
python flysec.py --help
```

The root `flysec.py` also works directly after `pip install -r requirements.txt`.

### Read the smoke-test output

```text
smoke-run/
  WARNING.txt                 Explicit artificial-data warning
  data/events.jsonl           Generated descriptions, not endpoint actions
  data/labels.csv             Generator-assigned labels and recording groups
  data/dataset.json            Synthetic-data provenance
  fixture/                    Artificial graph source and provenance
  brain/                      Prepared artificial reservoir
  model/                      Numeric readouts, embedded graph, metrics, splits
  results.jsonl               Replay scores for the generated export
  smoke-summary.json          Run summary and interpretation limits
```

`model/metrics.json` evaluates the held-out groups. `results.jsonl` replays the entire generated export, including training windows; it is not a second independent evaluation. Even perfect synthetic scores would not be evidence of security efficacy.

Outputs are create-only. Choose a new output path when repeating a command.

## Run with measured connectivity

### 1. Obtain and prepare the wiring graph

The minimal accepted CSV is:

```csv
pre_id,post_id,weight
ORIGINAL_NEURON_ID_1,ORIGINAL_NEURON_ID_2,CONTACT_COUNT
```

This is a schema illustration, not measured data. Use actual identifiers and numeric weights. Input may be `.csv` or `.csv.gz`. The application does not fetch a replacement when a source is missing.

Create a provenance JSON containing the dataset, release, organism, source URL, license, citation, data kind, and SHA-256 of the input CSV bytes. Start with `examples/provenance.template.json` and replace its deliberately invalid placeholder checksum. The optional official-data helper creates this manifest automatically.

```bash
python flysec.py checksum local-data/connectome/edges.csv
python flysec.py prepare-brain --input local-data/connectome/edges.csv --provenance local-data/connectome/provenance.json --output artifacts/brain --neurons 2048
python flysec.py inspect --brain artifacts/brain
```

For official MaleCNS Feather files, see the two-pass local converter in [CONNECTOME.md](CONNECTOME.md). No account or token is needed by this application to read files already downloaded.

### 2. Normalize and label security events

One JSON object per line:

```json
{"timestamp":"2026-09-15T12:00:01Z","host_id":"workstation-1","process_instance_id":"boot42-pid314-start120000","operation":"write","path":"C:\\work\\report.txt"}
{"timestamp":"2026-09-15T12:00:02Z","host_id":"workstation-1","process_instance_id":"boot42-pid314-start120000","operation":"rename","previous_path":"C:\\work\\report.txt","path":"C:\\work\\report.new"}
```

A process instance must identify a process lifetime, not a reusable PID alone. Rename `path` is the destination. No file referenced by an event is opened or modified.

Generate deterministic window identifiers and a blank labels template:

```bash
python flysec.py features --events local-data/events.jsonl --output local-data/windows.jsonl --labels-template local-data/labels.csv
```

Fill the labels CSV:

```csv
window_id,label,group_id,split
<generated-window-id>,0,recording-001,train
<another-generated-window-id>,1,recording-002,test
```

These are formatting examples only. Label every observed window with `0` or `1`. Keep a complete recording, related scenario run, and correlated variants in one `group_id`. Blank `split` values invoke deterministic grouped stratification; explicit splits must be filled for every row. See [DATA.md](DATA.md) and [TRAINING.md](TRAINING.md).

### 3. Train both models

```bash
python flysec.py train --events local-data/events.jsonl --labels local-data/labels.csv --brain artifacts/brain --output artifacts/model --label-kind human_reviewed --assume-complete-windows
```

Automatic splitting requires at least ten independent groups, with each class represented in at least five groups. Every resulting partition must contain both classes. This is an engineering minimum, not enough evidence for a production efficacy claim.

The completeness flag is your assertion that each observed window covers a complete export with healthy collection. The application cannot infer sensor health or the correctness of labels from event records.

### 4. Analyze another complete export

```bash
python flysec.py analyze --events local-data/new-events.jsonl --model artifacts/model --output local-data/results.jsonl --assume-complete-windows
```

The model includes the prepared brain. You do not need the original graph CSV for inference. Window configuration, mapping, normalization, weights, and thresholds are loaded from the artifact.

Each result includes the window identity and bounds, observed activity summary, fly score, baseline score, thresholds, review decisions, model/brain identities, input checksum, provenance kind, and clipping count. Raw file paths are not copied into reports, but host and process identifiers remain sensitive.

A high score is not proof. The activity summary is a list of observations, not an explanation of why neurons produced that score.

## How the numerical model works

Eight features per bin describe creates, writes, renames, deletes, unique touched files, unique touched directories, extension-changing renames, and event count. Both rename endpoints contribute to cardinality. Whole-window cardinality is a union, not a sum of bin counts.

Training-only log-count normalization feeds the fixed update:

```text
h[t+1] = (1 - leak) * h[t] + leak * tanh(W @ h[t] + B @ x[t])
```

`W[post, pre]` preserves the selected directed connectivity. `B` is a seeded engineering input mapping. The default global weight scaling makes the maximum absolute row sum 0.9. The state starts at zero for each independent window. Mean and final states become the logistic readout features.

By default all retained contact weights are positive. No neurotransmitter signs or biological time constants are inferred. This is a **reduced-connectome-constrained numerical reservoir**, not a full biological fly-brain emulation. Details and the stability argument are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Scope and limits

The application intentionally does not implement endpoint collection, data-source-specific adapters, automatic containment, raw document OCR, source-code analysis, online learning, a user interface, or a service API. It operates on bounded local exports.

A better score than the direct baseline would justify another experiment, not prove a benefit unique to biological wiring. Matched random and rewired controls are not included in the file-activity mode.

## Repository map

```text
flysec.py                      Source-checkout CLI entry point
src/flysec/
  cli.py                       Commands, JSON output, error handling
  events.py                    Strict schema, windowing, feature extraction
  brain.py                     Graph import, selection, reservoir computation
  learning.py                  Splits, training, baseline, metrics, persistence
  io_utils.py                  Bounded serialization and atomic publication
  demo.py                      Explicit synthetic plumbing tests
  __init__.py / __main__.py     Package metadata and module entry point
tools/import_malecns.py         Optional local official-data conversion helper
tests/                         Offline tests and end-to-end checks
examples/                      Input examples and provenance template
schemas/                       Reference JSON schemas
docs/                          Detailed usage, methods, and validation record
.github/workflows/tests.yml    CI configuration
```

## Documentation

- [CLI reference](CLI.md): commands, flags, output files, errors.
- [Data contract](DATA.md): log semantics, windows, labels, completeness.
- [Connectome preparation](CONNECTOME.md): provenance and official-data conversion.
- [Training and evaluation](TRAINING.md): splits, baseline, thresholds, metrics.
- [Architecture](ARCHITECTURE.md): mathematical model and artifact formats.
- [Development](DEVELOPMENT.md): tests, packaging, change rules.
- [Model card](MODEL_CARD.md): intended use, limits, data requirements.
- [Validation record](VALIDATION.md): what was actually executed for this delivery.
- [Security notes](../SECURITY.md): trust boundaries and safe handling.

## Sources and license

[1] MaleCNS dataset downloads and attribution: https://male-cns.janelia.org/download/

[2] Scikit-learn logistic regression API: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

[3] Scikit-learn model persistence and unsafe pickle-based loading: https://scikit-learn.org/stable/model_persistence.html

Code: MIT, see [LICENSE](../LICENSE). Connectome data is not bundled and retains its original license. Official MaleCNS data is published under CC BY 4.0; keep the source attribution and record transformations when importing it [1].
