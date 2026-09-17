# flyscan / FlySec

**Training code and released weights for [flyscan.dev](https://flyscan.dev).**

This repository is the local **FlySec** experiment: a fixed MaleCNS-constrained reservoir plus an EMBER2024 LightGBM baseline, trained on publisher **feature archives** (not executables). The weights the live site loads are under [`released/`](released/).

The website, Cloudflare Worker, and Wrangler config are **not** here.

```text
EMBER2024 feature JSONL  ->  FlySec train-ember
MaleCNS-derived graph    ->  fly reservoir + logistic readout
                         ->  optional LightGBM baseline
                         ->  released/flyscan-portable (fly.bin + trees)
```

**Not an antivirus.** Scores are uncalibrated rankings. Not flagged does not mean safe. Model-unit activity is not a causal explanation of either classifier.

## Released weights

See [`released/README.md`](released/README.md) and [`docs/RELEASED_WEIGHTS.md`](docs/RELEASED_WEIGHTS.md).

| Head | Native run | Portable files |
|---|---|---|
| Fly reservoir (2568 units) | `released/ember2024-eq2568/` | `released/flyscan-portable/fly.bin` |
| LightGBM baseline | `released/ember2024-opt/lightgbm.txt` | `released/flyscan-portable/lightgbm-dump.json` |

EMBER2024 JSONL and the full MaleCNS Feather dump are **not** redistributed. `python flysec.py download-ember` fetches feature archives from the publisher.

## Install and verify

Python 3.11+. From this directory, in an activated environment:

```bash
python -m pip install -e ".[dev,ember,download,speed]"
python flysec.py smoke-test-ember --output smoke-run --lightgbm
python -m pytest -q
```

`speed` enables optional Numba sparse kernels; `ember` adds LightGBM; `download` adds the verified publisher-download client; `dev` adds tests. The smoke run uses **generated** features and an **artificial** graph. Do not report smoke-test numbers as malware accuracy.

## Train (how these weights were made)

Obtain publisher feature archives and a measured connectome (see [docs/EMBER.md](docs/EMBER.md) and [docs/CONNECTOME.md](docs/CONNECTOME.md)):

```bash
python flysec.py download-ember --output data/ember2024-raw

python flysec.py prepare-brain \
  --input local-data/connectome/edges.csv \
  --provenance local-data/connectome/provenance.json \
  --output artifacts/brain-2568 \
  --neurons 2568 --seed 42
```

Fly reservoir (30% of official train, 70% of official test, seed 42) — this is `ember2024-eq2568`:

```bash
python flysec.py train-ember \
  --input data/ember2024-raw \
  --brain artifacts/brain-2568 \
  --output artifacts/ember2024-eq2568 \
  --sample-fraction 0.3 \
  --test-sample-fraction 0.7 \
  --seed 42 \
  --epochs 32 \
  --alpha 0.001 \
  --batch-size 2048 \
  --steps 8
```

LightGBM baseline (5% SHA sample) — this is `ember2024-opt`:

```bash
python flysec.py train-ember \
  --input data/ember2024-raw \
  --brain artifacts/brain \
  --output artifacts/ember2024-opt \
  --sample-fraction 0.05 \
  --seed 42 \
  --epochs 32 \
  --alpha 0.001 \
  --lightgbm \
  --lgbm-estimators 800 \
  --lgbm-leaves 127 \
  --lgbm-learning-rate 0.05 \
  --lgbm-min-child-samples 50 \
  --lgbm-subsample 0.8 \
  --lgbm-stopping 50
```

Exact flags, thresholds, and holdout reports: [docs/RELEASED_WEIGHTS.md](docs/RELEASED_WEIGHTS.md). Training needs a large RAM budget (tens of GiB). `memory-plan` estimates before you allocate.

## Score feature records

```bash
python flysec.py score-ember \
  --input new-features-v3.jsonl \
  --model released/ember2024-eq2568 \
  --output results/new-scores.jsonl
```

Input is raw feature-v3 JSONL, not an executable. `review` means investigate, not confirmed malware.

## Docs

- [Training](docs/TRAINING.md) · [EMBER](docs/EMBER.md) · [Connectome](docs/CONNECTOME.md)
- [Model card](docs/MODEL_CARD.md) · [Released weights](docs/RELEASED_WEIGHTS.md)
- [Portable pack format](docs/PORTABLE_FORMAT.md) · [CLI](docs/CLI.md)
- [Third-party notices](THIRD_PARTY.md)

New code is MIT. EMBER feature definitions retain Apache-2.0. MaleCNS-derived atlas/graph retain CC BY 4.0.

Live demo (separate codebase): https://flyscan.dev
