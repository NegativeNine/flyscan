# Model card

## Intended use

Local research into binary static-file malware classification using EMBER2024 feature-v3 inputs and a fixed connectome-constrained reservoir. The model is a triage experiment, not endpoint protection, a validated ransomware detector, a biological brain replica, or a general security reasoning system.

## Inputs and learned components

Twelve static feature groups produce 2,568 values. The first 696 are format-independent; non-PE blocks are zero-filled. Metadata, including family/capability labels, AV detection evidence, hashes, collection dates and file-type labels, is not used as learned input. Source PE metadata within declared static feature blocks remains part of the benchmark representation.

A versioned signed input projection drives a fixed sparse recurrent graph. State resets per file. Normalization and the logistic readout are fitted; internal graph weights and input connections are not. A direct logistic baseline and optional LightGBM use the same input information and temporal partitions.

## Labels and evaluation

EMBER2024 binary labels inherit the publisher's malware labeling methodology and source-population biases. They are not independently adjudicated by FlySec. Null/-1 training labels are excluded, not treated as benign. Family, behavior, property, packer, exploit, group and capa fields are preserved metadata only; no multi-label head is implemented.

The official train/test roles are retained. Validation uses whole later collection weeks from training. Test and challenge are separate explicit evaluations; neither sets thresholds. The positive-only challenge reports detection at frozen normal-validation thresholds and cannot establish false-positive performance. Ordinary test reports include aggregate and per-file-type metrics.

Exact SHA deduplication is not family separation. No contemporary-production, cross-dataset, family-held-out, unseen-format or biological-superiority claim follows from a same-benchmark score. Scores are uncalibrated ranking values. A threshold selected for a validation FPR budget does not guarantee that budget on unseen files.

## Released weights and demonstrated performance

Trained weights for the flyscan.dev detector are in `released/` (native FlySec directories plus `flyscan-portable/`). See [RELEASED_WEIGHTS.md](RELEASED_WEIGHTS.md). They were trained on SHA-sampled EMBER2024 feature-v3 archives (not the full publisher corpus, not executables) with a reduced MaleCNS-derived graph. Bundled **tests** still use synthetic records and an artificial graph. Software test results must never be reported as malware benchmark accuracy.

These are research ranking models. They are not a full-dataset training result, not family-held-out evaluation, and not a production efficacy claim. Read VALIDATION.md for the synthetic/software checks, and `released/holdouts-*.json` for the sampled-run holdouts.

## Exclusions and operational limits

No executable parsing/execution, live endpoint collection, blocking, source-code vulnerability detection, multi-label training, service API or cloud deployment is included in the EMBER path. The retained file-activity workflow is a separate experiment with its own labels and semantics.

Only use trusted artifacts in an unprivileged environment. Numeric persistence and checksum validation are not a sandbox. Novelty or a high score is not confirmation of maliciousness; `not_flagged` does not establish safety.
