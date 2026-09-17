# Examples

`ember_v3.synthetic.jsonl` contains six fabricated feature-v3 records, one per supported file type. These are schema examples only, not EMBER2024 samples or malicious executable files. They are not enough for a temporal train/validation/test experiment; use `smoke-test-ember` for that explicitly synthetic workflow.

`events.jsonl` demonstrates the separate file-activity input schema. It does not contain actual endpoint telemetry and cannot train the EMBER model.

`provenance.template.json` is a connectivity manifest template with deliberately invalid placeholder content. Replace it with real source metadata and an actual input checksum before `prepare-brain`.
