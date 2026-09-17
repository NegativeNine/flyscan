# Contributing

Python 3.11 or newer. From the repository root, in a virtual environment:

```bash
python -m pip install -e ".[dev,ember]"
python -m pytest -q
python flysec.py smoke-test-ember --output smoke-run
```

Open pull requests against `main`. CI runs pytest on 3.11–3.13.

## Do not commit

- `data/`, `artifacts/` (local training outputs), `.venv/`
- EMBER2024 feature archives, MaleCNS Feather dumps, or any PE/ELF/APK/PDF/runnable sample
- Absolute machine paths
- Website, Worker, or Wrangler files (this repo is training + weights only)
- Replacing files under `released/` without updating `released/SHA256SUMS` and `docs/RELEASED_WEIGHTS.md`

New code is MIT. Do not drop the EMBER Apache-2.0 or MaleCNS CC BY 4.0 notices.
