# Released weights

These are the trained parameters used by [flyscan.dev](https://flyscan.dev). They are not the website.

| Path | What it is |
|---|---|
| `ember2024-eq2568/` | Native FlySec fly-reservoir run (2568 units). `splits.csv.gz` is the compressed split audit (uncompressed SHA-256 `6ed0aebc…` in `manifest.json`). |
| `ember2024-opt/` | Native FlySec run that produced the LightGBM baseline (`lightgbm.txt`). |
| `flyscan-portable/` | Packed `fly.bin` + `bundle.json` + LightGBM dump + MaleCNS atlas actually loaded by the live detector. |
| `holdouts-eq2568.json` / `holdouts-opt.json` | Frozen holdout reports from those runs. |
| `SHA256SUMS` | Hashes of every file in this directory. |

How the runs were configured: [docs/RELEASED_WEIGHTS.md](../docs/RELEASED_WEIGHTS.md). Portable file layout: [docs/PORTABLE_FORMAT.md](../docs/PORTABLE_FORMAT.md).

EMBER feature archives are **not** here. `download-ember` pulls them from the publisher.
