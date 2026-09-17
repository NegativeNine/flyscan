# Portable trained-model contract

This is an explicit inference ABI, not an auto-detecting loader for arbitrary 2 MB files. The assumed model is the fixed sparse recurrent fly-inspired model used by flyscan.dev: EMBER2024 v3 input, saved signed-log normalization, fixed projection, leaky tanh recurrence and a trained logistic mean/final-state readout. A materially different trained architecture needs a corresponding inference adapter and parity tests; it must not be approximated or renamed into this format.

The independent baseline is a binary LightGBM GBDT. Packed files for the released detector are in `released/flyscan-portable/`. Website inference code is not in this repository.

## Directory (released pack)

```text
released/flyscan-portable/
  bundle.json
  fly.bin
  goldens.json
  lightgbm-dump.json
  baseline-settings.json
  atlas.json
```

`bundle.json` contains `schema="flyscan.bundle.v1"`, `data_kind="trained"`, a `file_types` list, `extractor`, `layout`, `fly` and `baseline` objects. The installer rejects `synthetic_fixture` in production. The actual public demo is not a production model.

Start with `models/bundle.template.json`. Its checksum placeholders and example shapes are deliberately invalid; replace them with values from your trained export. Do not change provenance flags on test fixtures to enable the public endpoint.

## Fly numeric binary

All data are little-endian. Each descriptor in `fly.arrays` has `dtype` (`u32`, `f32` or `f64`), byte `offset`, and element `length`. Offsets must be aligned to their type, in bounds, and nonoverlapping. `weights_sha256` hashes the whole binary, including alignment padding.

| Name | Length | Meaning |
|---|---:|---|
| `row_ptr` | N+1 | CSR row offsets, uint32 |
| `col_idx` | E | CSR source columns, uint32 |
| `edge_weights` | E | Fixed recurrent weights, W[target,source] |
| `input_unit` | K | Target unit per projected input connection, uint32 |
| `input_feature` | K | Input feature index per connection, uint32 |
| `input_weight` | K | Fixed input projection weight |
| `raw_mean`, `raw_scale` | 2568 each | Training-only input normalizers |
| `readout_mean`, `readout_scale`, `readout_coef` | 2N each | Mean-state then final-state readout |
| `readout_bias` | 1 | Logistic intercept |

The binary includes topology and preprocessing, not just the final readout weights. Float64 arithmetic is used by the JavaScript runtime. Stored float32 values are widened exactly; this does not restore precision discarded during export. Preserve the precision that was trained. The packer never prunes or quantizes.

CSR rows must contain sorted, unique columns. Absolute row sums must remain below 1, matching the contractive model. Every input feature must connect to the model. These requirements cannot be fixed by silently rescaling a trained graph.

Required fly manifest fields:

```json
{
  "schema": "flyscan.compact.v1",
  "dataset": "EMBER2024",
  "feature_version": 3,
  "input_dimension": 2568,
  "model_id": "your-immutable-fly-model-id",
  "encoder_id": "your-versioned-feature-encoder-id",
  "unit_count": 2048,
  "edge_count": 0,
  "input_link_count": 0,
  "steps": 8,
  "leak": 0.4,
  "threshold": 0.5,
  "preprocessing": "signed-log-standard-clip8",
  "state_rounding": "f32-mean-final",
  "weights_sha256": "REPLACE_WITH_REAL_SHA256",
  "arrays": {}
}
```

Those values illustrate the schema, not supplied trained weights. The trained `steps`, `leak`, `threshold` and normalizers are authoritative.

For each input x:

1. `z = clip((sign(x)*log1p(abs(x)) - raw_mean)/raw_scale, -8, 8)`.
2. Reset all model-unit states to zero.
3. For each saved step: `h = (1-leak)*h + leak*tanh(W*h + B*z)`.
4. Form `[mean(h across updates), final(h)]`, round each element to float32 and widen to float64.
5. Apply saved readout normalization, coefficient dot product and logistic sigmoid.

Each replay records a zero frame followed by the actual float32 display state at every update. Trace rounding never feeds back into recurrence. Rendering thresholds do not affect the model score.

### Optional packer

Prepare an array-description JSON with `{bundle, arrays}` where each array is `{dtype, values}`. Then:

```bash
npm run models:pack -- parameters.json portable-export
```

This produces `bundle.json` and `fly.bin`. It does not create trusted parity cases or fabricate missing parameters.

## Baseline

`baseline.schema="flyscan.lightgbm.v1"`; required fields include `dataset="EMBER2024"`, `input_dimension=2568`, `model_id`, the same `encoder_id`, `file_types`, `threshold`, `sigmoid`, `preprocessing`, and `trees`.

Each flattened tree is an array. Leaves are `{v:leaf_value}`. Branches are `{f:feature_index,t:threshold,op:"<=",l:left_index,r:right_index,d:default_left,m:missing_type}`. Categorical `op="=="` stores an integer-category array in `t`. Leaves from a LightGBM dump already incorporate shrinkage; the runtime does not multiply by shrinkage a second time. Multiclass, linear-tree and random-forest averages are not this contract.

`preprocessing="raw-f32"` feeds the raw feature vector. `"fly-normalized-f32"` is only for a baseline trained on the fly model's exact input normalization; it does not guess an independent scaler. Every value supplied to a tree is rounded to float32, matching the declared training matrix type.

Export your existing `Booster.dump_model()` result from the training environment, and prepare settings with model/encoder IDs, threshold, preprocessing and supported types. Conversion is local JavaScript:

```bash
npm run baseline:convert -- lightgbm-dump.json baseline-settings.json baseline.json
```

Copy the converted object into the `baseline` field of `bundle.json`. Conversion preserves parameters and rejects unsupported metadata. It is not a retraining step.

## Mandatory offline parity

`goldens.json` is an array of 1–32 objects:

```text
{ features: [2568 finite numbers], fly_score: 0..1, baseline_score: 0..1 }
```

Generate these from your existing offline inference, with representative known vectors and values near thresholds. Installation evaluates the actual supplied parameters and requires both scores to agree within 1e-6. Golden feature vectors test inference, not file extraction or real-world detection accuracy. Use raw-file parity cases separately as described in EXTRACTION.md. A checksum is integrity, not proof of training provenance or correctness.

## Optional anatomical positions

Default `layout={"kind":"schematic"}` yields a clearly labeled fly-brain illustration. It does not claim measured anatomy.

For measured coordinates, include a JSON with `model_id`, `unit_order_id`, unique string `ids`, `positions` (each `[x,y,z]` or `null`) and optional string `regions`. Define the same `unit_order_id` on the fly model and on the layout. Set:

```text
layout = {kind:"anatomical", url:"/brain/<version>.json", sha256:<atlas hash>,
          unit_count:N, unit_order_id:<matching unit ordering>}
```

The installer verifies matching ordering/IDs and copies the atlas to public assets. Supply actual dataset, coordinate units and registration provenance alongside your atlas. Null coordinates remain unplotted. The compact client accepts points only, not an arbitrary uploaded mesh. Its 2D graphics fallback displays at most 8,000 evenly sampled points and says so; scores and full traces are not truncated.

## Capacity

The guard accepts up to 200,000 units, 64 updates, 24 MiB of numeric model bytes and 16 MiB of replay, subject to a conservative total-memory estimate below 100 MiB. These are defensive upper bounds, not a promise that every combination fits or is fast. A roughly 2 MB **complete** model can be deployed without any training corpus; a 2 MB readout plus a hundreds-of-MB connectome cannot be treated as a 2 MB model.

There is no fixed “160k” label, count inflation, runtime topology fetch, or implicit graph reduction. Actual installed shapes determine the activity display.
