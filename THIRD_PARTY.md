# Third-party sources and notices

## EMBER2024 numerical adaptation

`src/flysec/ember_features.py` adapts the numerical feature-processing contract and constant vocabularies from Future Computing for AI's EMBER2024/thrember source, licensed Apache-2.0. `src/flysec/pefile_warnings.txt` reproduces the reference warning vocabulary. These portions are distributed under Apache-2.0; the rest of FlySec is MIT unless marked otherwise. Full Apache-2.0 terms are included in `licenses/Apache-2.0.txt`.

Source repository: https://github.com/FutureComputing4AI/EMBER2024
Pinned source commit: `0ef753e81d98bf209f71b03cd331dfc190b5b54d`.
Original feature source blob: `fbfc8c61ee9689959f355e500456ffd5b4d5ee41`.
Warning vocabulary blob: `5e1c6191245ff161c64fbedabb93ab654d09b152`.

Modifications: JSON-only numeric mapping rather than binary extraction; input validation and bounds; explicit metadata exclusion; fixed file-type handling; optional non-PE block omission; removal of raw PE/signature parsers. Feature ordering, codebooks, signed/unsigned hashing and documented pinned numerical quirks are retained. No claim is made that FlySec is maintained or endorsed by the upstream authors.

Citation: Robert J. Joyce, Gideon Miller, Phil Roth, Richard Zak, Elliott Zaresky-Williams, Hyrum Anderson, Edward Raff and James Holt. *EMBER2024: A Benchmark Dataset for Holistic Evaluation of Malware Classifiers*. Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2025. Paper: https://arxiv.org/abs/2506.05074

## Dataset

Publisher feature files: https://huggingface.co/datasets/joyce8/EMBER2024 . The dataset card declares Apache-2.0. No real dataset records or executable binaries are redistributed here. A local download records source revision and checksums; label provenance remains the publisher's, not independent FlySec review.

The optional upstream parity script requires separately installed reference software and its dependencies. FlySec does not bundle thrember itself, an upstream binary extractor, or its trained models.

## Fly connectivity

The full MaleCNS Feather/CSV dumps are **not** redistributed. Retraining still requires you to obtain measured wiring under its own license: https://male-cns.janelia.org/download/

`released/ember2024-eq2568/brain/` and `released/flyscan-portable/atlas.json` contain a **reduced** 2568-unit subgraph and soma coordinates derived from MaleCNS v1.0, CC BY 4.0. Producers: FlyEM Project Team (HHMI Janelia Research Campus), Drosophila Connectomics Group (University of Cambridge / MRC Laboratory of Molecular Biology), Google Research. Paper: Berg, S., et al. (2026). Sexual dimorphism in the complete Drosophila male central nervous system connectome. *Cell*, 189(18), 5504–5526.e15.

The optional local Feather conversion helper records source hashes and transformations; it does not turn an artificial graph into measured data.

## Dependencies

NumPy, SciPy, scikit-learn, threadpoolctl and optional LightGBM, huggingface_hub and PyArrow retain their own licenses. They are installed as dependencies, not copied into the source archive. No font files, malware binaries, raw brain-image data or proprietary dataset are included.
