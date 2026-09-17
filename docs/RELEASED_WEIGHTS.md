# Released flyscan.dev weights

The public detector at https://flyscan.dev loads `released/flyscan-portable/`. That pack is two training runs combined. Neither run redistributes EMBER2024 feature archives or malware binaries.

## Fly reservoir — `ember2024-eq2568`

Native FlySec model id `51c2f8dd0e82b23396c8d6816625695f38adc3e681fd9dd50638e3e6451eb11b`.

- Graph: 2568 units, measured MaleCNS-derived subgraph (`prepare-brain --neurons 2568`)
- EMBER2024 feature-v3, 2568 input columns
- SHA sampling, seed 42: 30% of official train, 70% of official test (`sha256(seed_le32 + binary_sha256)`, first 64 bits, label-independent)
- 32 SGD epochs, batch 2048, alpha 0.001, 8 relaxation steps
- No LightGBM in this run
- Operating-point source: validation only; live fly threshold is the 0.001 FPR point (0.94755…)

Approximate reconstruction (requires publisher feature archives and the same 2568-unit brain):

```bash
python flysec.py prepare-brain \
  --input local-data/connectome/edges.csv \
  --provenance local-data/connectome/provenance.json \
  --output artifacts/brain-2568 \
  --neurons 2568 --seed 42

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
  --steps 8 \
  --workers 8 \
  --memory-budget-gib 40
```

`released/ember2024-eq2568/splits.csv.gz` is gzip of the split audit whose uncompressed SHA-256 is recorded in that run's `manifest.json` (`files.splits.csv`).

## LightGBM baseline — `ember2024-opt`

Native model id `e46dd62bf7f45f610e73b1ea4a5c8280c979cd3290a838be731a4fc770a3d72c`; LightGBM head id `…:lightgbm`.

- Same encoder; 5% SHA sample of official train (seed 42; test fraction matches the train fraction)
- 32 epochs, alpha 0.001, LightGBM 4.7.0
- Trees: 800 estimators, 127 leaves, learning rate 0.05, min_child_samples 50, subsample 0.8, early stopping 50
- Live baseline threshold is the 0.001 FPR LightGBM point (0.98616…)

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
  --lgbm-stopping 50 \
  --memory-budget-gib 40
```

## Portable pack — `flyscan-portable`

| File | Role |
|---|---|
| `fly.bin` + `bundle.json` | Compact fly graph, projection, normalizers, readout (model id `51c2f8dd…`) |
| `lightgbm-dump.json` + `baseline-settings.json` | Tree dump of the opt LightGBM head |
| `goldens.json` / `golden-features.json` | Offline score parity vectors |
| `atlas.json` | Reduced MaleCNS soma coordinates for the 2568 units (CC BY 4.0) |

Website inference code is not in this repository. The on-disk contract is [PORTABLE_FORMAT.md](PORTABLE_FORMAT.md).

## What this is not

Uncalibrated ranking scores, not malware probabilities. Not antivirus. Exact SHA deduplication is not family-held-out evaluation. A measured graph beating one linear baseline is not evidence that fly anatomy is uniquely responsible. `not_flagged` is not safe.
