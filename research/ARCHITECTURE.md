# Proposed Research Pipeline Architecture

**Status:** Metadata inspection and diagnostic physical-patch QC implemented. Subset0 initial inspection completed; the new preprocessing-QC real-data run is pending. Training preprocessing and model pipeline remain unimplemented. See `PREPROCESSING_QC_PLAN.md`.

## System overview

```text
LUNA16 official subset volumes (.mhd + .raw)
                  │
                  ├── candidates_V2.csv
                  │     seriesuid, world coordinates, binary candidate label
                  ▼
       Dataset / geometry audit
                  │
                  ├── scan → official subset manifest
                  ├── candidate validation + exclusion report
                  └── source checksums and metadata
                  ▼
       Physical-coordinate patch extraction
                  │
                  ├── world → continuous voxel index via image geometry
                  ├── physical field-of-view sampling / optional resampling
                  └── patch transform + source geometry manifest
                  ▼
       Official-subset outer-fold evaluation
                  │
                  ├── scan-grouped inner train/validation partitions
                  ├── 3D ResNet-18 / compact 3D CNN / depthwise 3D CNN
                  └── optional, pre-specified attention ablation
                  ▼
       Out-of-fold scores and analysis
                  ├── discrimination + scan-cluster uncertainty
                  ├── validation-only calibration / selective prediction
                  ├── explainability with physical coordinate mapping
                  └── resource and robustness measurements
```

This is a candidate-classification research pipeline, not a detector or cancer diagnosis product. Existing React/FastAPI inference is out of scope.

## Proposed module responsibilities

Future code should live in a separate research namespace rather than extending the 2D three-class training pipeline:

```text
research/
  RESEARCH_PROTOCOL.md
  LITERATURE_REVIEW.md
  EXPERIMENT_PLAN.md
  ARCHITECTURE.md
src/luna16/
  audit.py                  # read-only CLI for the supplied dataset paths
  metadata.py               # candidate and MetaImage metadata validation/manifests
  geometry.py               # tested origin/direction/spacing transforms
  config.py                 # explicit paths, label semantics, seeds, fold settings (future)
  volume_io.py              # volume loading and HU metadata verification (future)
  coordinates.py            # physical patch sampling (future)
  patches.py                # patch extraction, cache keys, patch metadata
  datasets.py               # scan-grouped PyTorch data access
  models/
    resnet3d.py
    compact3d.py
    depthwise3d.py
  train.py                  # outer-fold runner with grouped inner validation
  calibration.py            # validation-only calibration
  selective.py              # validation-selected abstention curves
  uncertainty.py            # pre-specified MC-dropout / ensemble estimates
  evaluate.py               # scan-level metrics, CIs, and fold aggregation
  explain.py                 # 3D maps with geometry-aware export
  benchmark.py               # parameters, FLOPs/MACs, memory, latency, throughput
tests/
  test_coordinates.py
  test_patch_geometry.py
  test_candidate_labels.py
  test_scan_fold_integrity.py
  test_preprocessing.py
```

Training patch extraction and model modules remain proposals. `preprocessing_qc.py`
now provides diagnostic physical-grid sampling and stored-value/reference checks,
using NumPy, pandas, SimpleITK and Matplotlib in the separate inspection runtime.
It does not create training-ready tensors or infer HU semantics.

## Phase 1 implementation boundary

The current scaffold validates a user-provided `candidates_V2.csv`, requires all ten official subset directories, joins candidate rows to `.mhd` scans by `seriesuid`, checks the paired raw-file byte length, records header/CSV checksums and geometry metadata, and computes continuous indices with the full direction-spacing transform. It writes compact manifests only to a caller-supplied output directory outside the dataset tree. It does not download/extract data, read voxel arrays, infer HU semantics or LPS/RAS conventions, extract patches, or train models.

Run the scaffold in Colab or a local Python 3.11 environment with `src` on `PYTHONPATH`.
In Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
py -3.11 -m luna16.audit `
  --data-root "D:\data\LUNA16" `
  --candidate-csv "D:\data\candidates_V2.csv" `
  --output-dir "D:\research-output\luna16-audit"
```

In Colab:

```bash
PYTHONPATH=src python -m luna16.audit \
  --data-root /content/LUNA16 \
  --candidate-csv /content/candidates_V2.csv \
  --output-dir /content/drive/MyDrive/luna16-audit
```

An out-of-bounds candidate is retained in the manifest and marks the audit `review_required`; it is not silently discarded. A clean metadata join still reports coordinate conventions and intensity semantics as unverified, requiring review against the source conversion and volume values before preprocessing.

## Data flow and invariants

1. **Ingest and audit:** read only official `candidates_V2.csv`; preserve the source CSV checksum, row ordinal/identity, scan UID, coordinates, label, and original values. Validate headers, binary label mapping, finite coordinates, duplicate rows, and label distributions. Record every exclusion and reason; never overwrite source files.
2. **Resolve scan membership:** inventory the official subset0–subset9 directories and `.mhd`/`.raw` pairs. Build a scan-to-subset manifest and require every scan to map to exactly one official subset and every candidate scan UID to resolve to exactly one scan record. Many scans may belong to one subset, and many candidate rows may refer to one scan. The official subset determines the outer fold; `seriesuid` remains the grouping key for every inner partition.
3. **Read volume geometry and intensities:** use a reviewed MetaImage reader that exposes dimensions, origin, direction matrix, spacing, axis order, pixel type, and rescale metadata. Verify source intensity semantics and any HU scaling before windowing or normalization. Fail visibly on missing/corrupt headers, mismatched raw data, non-finite transforms, or unsupported values. Do not discard direction cosines or assume identity geometry.
4. **Transform coordinates:** document the physical-coordinate convention and use the full affine mapping `p = o + D S i`, where `p` is world position, `o` origin, `D` direction, `S` spacing, and `i` continuous voxel index. Compute the inverse transform through the selected image library and check synthetic forward/inverse cases. Preserve the original world coordinate and derived continuous index.
5. **Extract 3D patches:** define a millimetre field of view, canonical patch-axis orientation, target voxel spacing, output tensor shape, interpolation, boundary policy, and any intensity transforms. Sample in physical space rather than assuming candidate coordinates are integer array indices. Record source scan/row ID, crop bounds, patch origin/direction/spacing, and forward/inverse transforms. Test that resampling preserves the declared physical extent. Boundary padding/exclusion rules are fixed before folds and reported.
6. **Cache reproducibly:** key patches by source volume checksum, candidate source-row identity, patch-specification/config checksum, and preprocessing version. Store patches and large caches outside Git. Retain enough metadata to recreate each patch in the source physical frame.
7. **Train and select:** generate each of ten outer folds from the unchanged official subsets. Within the other nine subsets, create deterministic scan-grouped train/validation partitions. Keep every candidate from each scan in one partition. Train the locked 3D ResNet-18 reference and predeclared compact/depthwise variants; save configuration, seeds, fold assignments, checkpoint hash, and validation selection history.
8. **Calibrate and estimate uncertainty:** fit temperature scaling on validation logits only. If approved and pre-specified, estimate predictive uncertainty with fixed-pass MC dropout or a small ensemble whose members are trained only on that outer fold's training scans. Store calibration and uncertainty method/version separately; outer-fold labels cannot affect either choice.
9. **Explain:** compute 3D Grad-CAM or a pre-specified attribution in patch coordinates, map it back through the stored transform, and export with physical metadata. Validate with model/input sanity checks and candidate-center reference analyses. Do not imply Grad-CAM proves reasoning or compute mask overlap without nodule masks.
10. **Evaluate and benchmark:** write exactly one out-of-fold score per eligible source candidate row; check complete coverage and scan-level non-overlap. Report candidate-weighted and scan-weighted metrics, scan-clustered confidence intervals, calibration, selective coverage-risk, robustness, parameters, FLOPs/MACs, memory, and measured latency/throughput. Separate patch I/O/preprocessing from model-only timing.

The three task levels must remain explicit in code and reports: candidate classification predicts supplied candidate labels; false-positive reduction scores/ranks candidates from an upstream generator; complete nodule detection additionally generates candidates. Only the first is required for the proposed classifier. Any official FPRED FROC/CPM result is a separate evaluation that requires the official script, submission format, reference/excluded-finding rules, and operating points.

## Colab execution strategy

- Prefer a Colab T4 for 3D training, but check available GPU memory before choosing patch dimensions, batch size, or precision. No fixed runtime or performance is promised.
- Use a Python 3.11 runtime to match the repository's `backend/.python-version` unless a separately reviewed environment decision changes it. The current local Python 3.11 installation has no project ML dependencies installed.
- After approval, create a small, explicit environment manifest for the selected 3D volume reader and training stack. Do not install the full existing API dependency list for this research task.
- Keep volume reading and patch extraction on CPU; stream patches in batches and avoid retaining whole CT volumes on GPU. Use a deterministic cache to reduce repeated volume I/O. Preserve geometry metadata with cached arrays rather than treating an array cache as the source of truth.
- Start with a smoke test on a tiny synthetic volume with non-identity origin/direction/spacing. Then perform one fold's end-to-end validation before running the full ten-fold experiment.
- Save checkpoints and run metadata in persistent experiment storage; version small manifests/configs, not raw scans, extracted patient volumes, checkpoints, or large predictions.
- A long ten-fold run is a planned resource cost. Obtain approval for dataset acquisition and any prolonged/paid compute before execution.

## Data storage and versioning

- Keep LUNA16 archives, extracted `.mhd`/`.raw` volumes, candidate tables, and caches outside Git in an ignored data location. Do not upload or commit identifiable clinical data.
- Store checksums, license/source notes, software versions, and schema metadata in versioned manifests without duplicating image data.
- Keep derived patches and checkpoints in external/persistent storage, keyed to input checksums and preprocessing versions so they can be regenerated.
- Store official subset membership and fold assignments as small reproducible metadata files; never edit official assignments to balance class counts.
- Keep derived patch caches, predictions, and checkpoints in persistent storage outside Git. Store only small, non-identifying manifests/checksums/configurations in the repository after review.
- Record random seeds, code revision and dirty status, candidate-table checksum, scan manifest checksum, fold assignments, config, environment versions, checkpoint hashes, and output hashes for each run.

## Existing repository boundary

The current repository's models, data loaders, preprocessing, and API serve 2D IQ-OTH/NCCD image-level three-class work. Preserve them unchanged as a legacy/reference pipeline. The proposed LUNA16 track must own its data schema, binary label mapping, physical-coordinate preprocessing, folds, experiments, and artifacts. Do not reuse the existing image-level split, 2D transforms, three-class config, or HTTP outputs as if they were appropriate for 3D candidate classification.

The checked-in [repository audit](../AUDIT.md) reports that the legacy 2D split is image-level rather than patient-independent, the image pipeline does not preserve CT volume geometry, and current local data/checkpoints are legacy artifacts. The previous-protocol image results are not LUNA16 evidence. The audit found no LUNA16 candidate table or subset volumes in the repository at audit time. Existing heuristic proxy-group work is not a verified patient/scan identity source and must not be used to assign LUNA16 folds.

The existing root `AGENTS.md` contains the earlier IQ-OTH/NCCD research direction, including patient-level reevaluation and other datasets. Its scope is clarified in an append-only note: those instructions apply to the legacy 2D track; this architecture and the dedicated `.github/copilot-instructions.md` govern LUNA16 work. No legacy code or paths are moved or modified by this boundary.

