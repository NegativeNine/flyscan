# File-activity data contract

For the primary EMBER2024 input contract, see [EMBER.md](EMBER.md). The following event schema is independent and is never used to represent static malware feature vectors.

## Events

Input is a UTF-8 JSONL file. Blank lines are ignored. Unknown fields, duplicate JSON keys, invalid timestamps, and malformed events are rejected with a line number. Export source-specific records into this schema before using FlySec; there is no automatic inference of unfamiliar schemas.

| Field | Required | Rules |
|---|---|---|
| `timestamp` | Yes | ISO 8601, seconds, explicit `Z` or numeric timezone offset; optional 1–6 fractional digits |
| `host_id` | Yes | Non-empty stable host identifier, at most 512 characters |
| `process_instance_id` | Yes | Non-empty identifier for one process lifetime, at most 512 characters |
| `operation` | Yes | Exactly `create`, `write`, `rename`, or `delete` |
| `path` | Yes | Destination for rename, otherwise affected path; at most 8192 characters |
| `previous_path` | Rename only | Original path; required for rename, otherwise absent or null |
| `event_id` | Optional | Stable event identifier, unique within the host in this export |

Text fields cannot contain control characters. Whitespace-only identifiers and paths are invalid. Source code is authoritative; `schemas/event.schema.json` is a convenient reference schema.

`event_id` duplicates are errors, not silently dropped. Without event IDs, identical rows are counted separately: the software cannot know whether they are duplicated exports or genuine repeated writes. Deduplicate upstream with source-native identities.

No event path is opened, resolved against the filesystem, executed, or modified. String path normalization changes backslashes to slashes and performs `PurePosixPath` lexical normalization. Path identity preserves case. Extension comparisons use the last suffix and case-fold it: `.txt` to `.TXT` is not an extension change. `..` segments are not resolved to real filesystem paths. Mixed path spellings can still change cardinality and should be normalized upstream.

## Window semantics

The default is a non-overlapping 60-second interval divided into twelve 5-second bins. Boundaries are anchored to the Unix epoch in UTC, not the first event. A timestamp exactly on a boundary belongs to the following bin/window. Timezone-equivalent timestamps enter the same interval.

Each `(host_id, process_instance_id)` has separate windows. Event order within the export does not matter. Window IDs hash the feature schema, host, process lifetime, UTC start, and window configuration. Changing only an identifier changes the window ID, not the numerical features.

Only windows containing at least one event are emitted. A one-hour gap is not turned into sixty empty windows. Empty bins inside an observed window contain zeros for observed activity; they do not establish that collection was healthy.

Custom window/bin sizes must be positive integers; the window must divide evenly into bins, contain at most 256 bins, and be at most a day. Train and generate the label template with the same settings. Analyze always uses the saved model settings.

## Eight features per bin, in fixed order

| Index | Feature | Definition |
|---|---|---|
| 0 | creates | Number of create events |
| 1 | writes | Number of write events |
| 2 | renames | Number of rename events |
| 3 | deletes | Number of delete events |
| 4 | unique_files | Cardinality of all observed path strings, including both rename endpoints |
| 5 | unique_directories | Cardinality of parent paths, including both rename endpoints |
| 6 | extension_changing_renames | Renames whose case-folded final suffix changes |
| 7 | events | Total observed events |

These are path-string cardinalities, not inode identities or counts of physical files. Counts can include multiple writes to the same file. Summaries union path sets across bins rather than summing their cardinalities.

There are no path tokens, host labels, process names, labels, or group identifiers in the model input. The model cannot distinguish two activities that yield the same feature sequence, regardless of their actual intent.

## Labels

The CSV header is `window_id,label,group_id,split`. `split` is optional; the other columns are required. Each observed window needs exactly one label row. Extra rows, missing rows, duplicate IDs, blank labels, and unknown columns are rejected.

`label` is `0` or `1`. Use `0` for the defined ordinary class and `1` for activity your labeling protocol says should be reviewed. Do not silently equate these labels with all benign and all malicious behavior.

`group_id` defines an independent recording/run unit. All windows from a process lifetime must share a group. Group complete recordings and correlated variants together, even when a group includes several processes or hosts. FlySec checks declared groups, not undisclosed relationships.

Explicit `split` values are `train`, `validation`, or `test`, filled for every row. A group cannot cross splits. Alternatively leave every split blank to request automatic grouped stratification.

Retain a separate labeling note describing collection, benign workflows, label evidence, reviewer decisions, and ambiguous cases. `--label-kind` stores one of `human_reviewed`, `lab_replay`, `synthetic`, or `unverified`; it is an assertion, not certification of correctness.

## Completeness and leakage

Training and analysis require `--assume-complete-windows`. Before supplying it, remove partial beginning/ending windows and establish that sensor collection was healthy. The parser cannot verify this from event-only input.

Do not convert missing telemetry to reassuring zeros. Do not split adjacent windows of the same recording across train/test. Do not identify scenario labels through filenames or host IDs in a separate preprocessing step and then inject those labels as features.

## Resource boundaries

Defaults are at most 1,000,000 events, 100,000 observed windows, and 64 KiB per input line. Counts/window limits are configurable. Training additionally limits its final reservoir feature array to 256 MiB. The complete process uses more memory than that array because it also holds path sets, raw features, graph arrays, and classifier workspaces.

This is a bounded-export tool, not a streaming SIEM or an untrusted-file sandbox. Keep exports on a local filesystem with controlled access. Results, label manifests, and model artifacts may contain sensitive identifiers or encode private activity statistics.
