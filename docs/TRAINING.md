# Training modes

**EMBER2024 feature-v3 static malware classification is the primary dataset workflow in 0.4.** Start with `train-ember --input` for direct RAM-only preparation and training; `prepare-ember` is an optional durable input snapshot. Use `evaluate-ember` and `score-ember` for frozen inference. Follow [EMBER.md](EMBER.md) for complete instructions. These commands do not fabricate activity logs from static file features.

The remainder of this document describes the retained, independent **file-activity** mode. Its labels, grouped splits, eight-channel inputs and model format are not used for EMBER.

---

# Training and interpreting the comparison

## The question

Given the same eight-feature time sequence, does a fixed connectome-constrained representation help a small classifier prioritize file-activity windows? The application measures a restricted comparison. It does not establish threat intent, universal ransomware coverage, or a unique benefit from biological wiring.

## Construct a real evaluation set

Collect independently labeled complete exports. Include ordinary backups, synchronization, software installation, builds, bulk renames, bulk deletion, and administrator workflows. A dataset where only the positive class performs many operations will reward volume detection, not useful discrimination.

Keep related captures, scenario variants, repeated runs with shared artifacts, and vulnerable/benign variants together in `group_id`. There is no automatic way to discover all these relationships. Every host/process lifetime must stay within one declared group; the software enforces that narrower constraint.

Use `features` to generate window IDs. Manually complete the label CSV. Keep a separate labeling protocol explaining the evidence and unresolved ambiguity. Do not label a whole capture from its filename and claim the result was independently adjudicated.

## Splitting

When split fields are all blank, a seeded five-fold `StratifiedGroupKFold` assigns fold 0 to test, fold 1 to validation, and folds 2–4 to training. Counts are approximately 60/20/20; group sizes and class distributions determine the exact counts. The same assignment is used for both models.

Automatic splitting requires ten or more groups, with each class present in five or more groups. All final partitions must have both classes. If a partition lacks a class, training stops rather than silently moving examples around. Use more independent groups or a defensible explicit split. Do not search random seeds for a favorable test result.

Explicit split values must cover all rows, keep each group in one partition, and provide both classes in each partition. Recordings may need larger grouping units than process lifetimes. The tool cannot correct an inappropriate user-defined grouping.

## What is learned

1. Apply `log1p` to count features. Fit per-feature mean and standard deviation over training bins only. Guard near-zero scales. Clip normalized values to [-8, 8] for both models.
2. Run the fixed graph and input mapping on each normalized sequence. Reset to zero per window. Concatenate mean and final neural states.
3. Fit readout standardization on training examples only, separately for each model. Train regularized binary logistic regression with balanced class weights.
4. Compare `C` values 0.1, 1, and 10 using validation average precision. Ties keep the earlier, more strongly regularized model. Both models receive the same candidate grid and partitions.
5. Choose each model's threshold using validation labels only. Maximize recall subject to the empirical validation false-positive rate being no higher than `--target-fpr` (default 0.05). Ties prefer fewer false positives, then a higher threshold.
6. Evaluate the fixed choices on test groups. No threshold or hyperparameter is selected from test scores.

The direct baseline uses the **entire normalized sequence flattened in time order**, not just aggregate counts. It is given the same information available to the reservoir. Learned parameter counts differ because the representations differ; this is an information-matched baseline, not a parameter-count-matched topology experiment.

Convergence failures stop training. Only the readout and normalization are learned; graph weights and input mapping stay fixed. Fitting on training data plus validation data afterward is deliberately not performed, so the reported test score refers to the saved fitted model.

## Threshold edge cases

An empirical FPR target is not a real-world guarantee. With 15 benign validation windows, one false positive is already about 6.7%. A small holdout cannot support a precise rare-alert claim.

If no score threshold can flag a positive without exceeding the budget, a threshold just above 1 is stored and no examples are flagged. This is intentional and better than silently violating the configured validation constraint. Such a model has no useful review recall at that operating point.

Scores are sigmoid readouts but **not calibrated probabilities of ransomware**, particularly with class weighting, selected data, and distribution shift.

## Reports

`metrics.json` contains:

- Sample and independent-group counts by split, plus positive and negative support.
- Precision, recall, false-positive rate, accuracy, confusion counts, average precision, and ROC AUC for each model and split.
- Validation model-selection trials and the selected thresholds.
- Paired whole-group bootstrap percentile intervals for held-out precision, recall, FPR, and fly-minus-baseline differences.
- Clipped-input counts, timings, environment versions, source kind, and whole-process peak RSS where supported.

Precision is reported as 0 when a point estimate has no flagged examples. During bootstrap, undefined denominators are omitted for that metric and `valid_repetitions` states the remaining count. Undefined support produces null, not a fabricated value.

The bootstrap uses 300 resamples of complete test groups with replacement and identical resamples for both models. It is conditional on the fitted models and fixed thresholds. It does not include uncertainty from retraining, hyperparameter selection, unknown grouping dependence, or future distribution drift. Few groups yield unstable intervals.

`peak_process_rss_bytes` is the whole-process high-water resident memory, not a model-specific incremental allocation. It is null where Python's Unix resource API is unavailable. `test_both_models_numeric_inference` times normalization, reservoir execution, and both heads on the held-out tensor, not log collection or an independent throughput benchmark. Other timing fields separate loading, feature extraction, and head fitting.

`splits.csv` records every window/label/group/split used. `manifest.json` binds data hashes, graph identity, feature semantics, configuration, implementation fingerprint, and model weights. The saved numeric readout is replay-checked during training.

## How to interpret outcomes

A working run completes the software experiment, even when the direct classifier wins. Report that result without removing the baseline. Prefer operationally meaningful recall at a tolerable false-positive burden over accuracy on a balanced toy dataset.

A measured graph outperforming one linear baseline is not evidence that a fly's anatomy is uniquely responsible. Follow-up scientific work would require strong non-connectome models, matched random and degree-preserving rewired graphs, comparable tuning budgets, multiple seeds, independent real datasets, and honest accounting of compute cost. Those controls are outside this small version.

Do not deploy automated containment based on these scores. Independently review candidate activity and monitor data drift. High feature clipping is a warning that inputs differ from training, not a reliable detector of all distribution shifts.
