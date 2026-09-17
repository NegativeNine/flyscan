# Preparing measured fly connectivity

## What is and is not supplied

FlySec supplies an importer and computational model. It does **not** bundle measured neuron connections, electron microscopy images, a biological model checkpoint, or a pretrained security detector.

The synthetic ring in `smoke-test` is explicitly artificial. It is not derived from a fly. There is no automatic fallback to it in measured-data commands.

## Route A: a small, already exported connectivity CSV

Provide exactly `pre_id,post_id,weight`. IDs are preserved as strings. One row describes a directed pre-to-post connection. Multiple rows for one pair are summed. Zero edges are invalid; omit missing connections. By default weights must be positive. `--signed` permits externally supplied negative weights and records the assumption. Do not invent transmitter signs from contact counts.

Calculate a checksum:

```bash
python flysec.py checksum local-data/edges.csv
```

Create a provenance JSON with:

```json
{
  "dataset": "MaleCNS",
  "release": "v1.0",
  "organism": "Drosophila melanogaster",
  "source_url": "https://male-cns.janelia.org/download/",
  "license": "CC-BY-4.0",
  "citation": "MaleCNS v1.0: FlyEM (HHMI Janelia), University of Cambridge, MRC Laboratory of Molecular Biology, and Google Research.",
  "data_kind": "measured_connectome",
  "edge_sha256": "REPLACE_WITH_THE_ACTUAL_SHA256_OF_YOUR_EDGE_FILE"
}
```

The placeholder deliberately fails validation. The checksum pins the exact CSV or compressed CSV bytes, not a claim that the data is genuine. Obtain the source from a trusted release and retain its original checksums, citation, and transformations in additional manifest fields. Hashes in a self-supplied manifest provide integrity, not independent biological authentication.

Then prepare and inspect:

```bash
python flysec.py prepare-brain --input local-data/edges.csv --provenance local-data/provenance.json --output artifacts/brain --neurons 2048
python flysec.py inspect --brain artifacts/brain
```

If the input already contains a selected subgraph, this selects within that export only. It cannot restore omitted full-brain connections.

## Route B: official MaleCNS v1.0 local Feather files

The official project publishes curated neuron annotations and a full connection-weight table, plus much larger synapse/image resources. This application only needs connectivity and annotations, not images. Official download documentation identifies the weights table as the full segment connection graph and lists it as about 1.1 GB, with annotations about 13 MB [1].

Download these files using the official project page [1]:

```text
body-annotations-male-cns-v1.0-minconf-0.5.feather
connectome-weights-male-cns-v1.0-minconf-0.5.feather
```

The documented storage location is:

```text
gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/
```

The local converter does not fetch files or require API credentials. Only use the helper's `v1.0` provenance for files actually from that release.

Install the optional reader and inspect actual column names:

```bash
python -m pip install -e ".[malecns]"
python tools/import_malecns.py inspect local-data/body-annotations-male-cns-v1.0-minconf-0.5.feather
python tools/import_malecns.py inspect local-data/connectome-weights-male-cns-v1.0-minconf-0.5.feather
```

Use the printed annotation ID, presynaptic ID, postsynaptic ID, and weight column names explicitly. Do not guess an index field from the filename. The following is a **parameter template**, not a promise that those column labels appear in a particular export:

```bash
python tools/import_malecns.py convert --weights local-data/connectome-weights-male-cns-v1.0-minconf-0.5.feather --annotations local-data/body-annotations-male-cns-v1.0-minconf-0.5.feather --id-column YOUR_ANNOTATION_ID_COLUMN --pre-column YOUR_PRE_COLUMN --post-column YOUR_POST_COLUMN --weight-column YOUR_WEIGHT_COLUMN --neurons 2048 --output local-data/connectome
```

The helper requires non-null integer neuron IDs and positive finite contact weights. It snapshots Arrow IPC/Feather v2 bytes into RAM once, verifies those bytes, and keeps decoded numeric batches for both passes. No memory mapping or intermediate files are used. `--memory-budget-gib` provides the same admission check as the trainer. Other formats need a separate upstream conversion.

The helper performs two passes. First it ranks annotated bodies by total incoming plus outgoing weight among annotated bodies. Then it retains every directed edge between the top selected bodies and sums duplicate pairs. It writes `edges.csv`, `provenance.json`, and `selected-neurons.json`, with hashes of the original files and reduced export. This is a **degree-biased engineering selection**, not a representative anatomical sample.

Feed that result to the normal importer:

```bash
python flysec.py prepare-brain --input local-data/connectome/edges.csv --provenance local-data/connectome/provenance.json --output artifacts/brain --neurons 2048
```

The main importer uses the largest weakly connected component and seeded breadth-first selection. It may retain fewer nodes than requested. Read actual counts and strongly connected component statistics from the manifest.

## Why a few thousand neurons

A reduced graph keeps the application local and simple. Missing neurons also mean missing feedback paths. Weak connectivity does not imply a single recurrent strongly connected component, and preserved edges do not imply preserved biological function. This release makes no representativeness claim.

The default numerical model uses all-positive contact counts, uniform simplified dynamics, and an engineered signed input mapping. These are declared approximations. It does not reconstruct cell-specific physiology or claim that any neuron naturally represents a file operation.

## Verification status

The core CSV import, state computation, persistence, and training pipeline were executed using an explicitly artificial fixture. The helper's numeric filtering rules and RAM-snapshot/control flow are tested using a fake Arrow backend. This does not establish compatibility with actual Arrow files. Official Feather ingestion and measured-connectome runs were **not executed in the delivery environment**, which lacked the optional reader and could not retrieve the large source files. See `VALIDATION.md` for the exact executed scope.

## Source and attribution

[1] Official MaleCNS download documentation: https://male-cns.janelia.org/download/

The project credits FlyEM (HHMI Janelia), the University of Cambridge Department of Zoology, the MRC Laboratory of Molecular Biology, and Google Research, and licenses MaleCNS data under CC BY 4.0. Preserve attribution, the license, and a statement of modifications. License reference: https://creativecommons.org/licenses/by/4.0/
