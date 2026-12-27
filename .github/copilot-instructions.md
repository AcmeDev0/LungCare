# Copilot instructions for LungCare research redesign

## Project purpose

The new research track investigates resource-efficient, uncertainty-aware **3D pulmonary nodule candidate classification** on chest CT using the LUNA16 false-positive reduction dataset. It classifies provided candidate locations as nodule or non-nodule candidates. It is not a lung-cancer diagnostic system, nodule detector, or clinical decision tool.

Keep this research track separate from the existing 2D IQ-OTH/NCCD three-class prototype, its API, checkpoints, and metrics. Do not rewrite or move legacy files without explicit approval.

These instructions govern only the LUNA16 research track. The root `AGENTS.md` contains the earlier IQ-OTH/NCCD research brief; its legacy workflow applies only to that 2D project. For changes under `src/luna16/`, `tests/luna16/`, and LUNA16 research documents, follow this file and the research protocol/architecture. Preserve existing legacy code, paths, API, checkpoints, and metrics.

## Scientific constraints

- Use the official LUNA16 `candidates_V2.csv`; do not use the older `candidates.csv`.
- Candidate labels mean nodule-candidate/non-nodule-candidate, not benign/malignant, pathology-confirmed cancer, or patient diagnosis.
- Preserve the official ten LUNA16 subset assignments for ten-fold evaluation. Keep every candidate from a scan (`seriesuid`) together in one fold.
- Never tune architecture, hyperparameters, preprocessing, thresholds, calibration, or early stopping on an outer test fold. Use grouped validation within the other nine subsets.
- Candidate coordinates are physical/world coordinates. Preserve and use origin, direction, voxel spacing, dimensions, intensity scaling, and image geometry through coordinate conversion, crop extraction, and any resampling.
- Use the full physical/index transform, including direction cosines and spacing. Verify the coordinate convention, axis ordering, source intensity scaling, and HU semantics from the data; do not assume identity orientation or assume values are HU.
- Define candidate patch field of view in physical units. Record candidate source-row identity, `seriesuid`, physical coordinates, continuous voxel index, patch origin/direction/spacing, interpolation, boundary policy, and any resampling transform.
- LUNA16 candidate data does not provide voxel-level nodule masks. Do not invent segmentation labels or report mask-overlap metrics.
- Do not fabricate references, sample sizes, results, targets, clinical claims, or validation. Mark unverified items explicitly and cite primary sources.
- Report candidate-classification metrics separately from the official LUNA16 detection/FROC metric; do not claim an official score without using the official evaluation protocol.
- Distinguish candidate classification (scoring labeled proposals), false-positive reduction (ranking proposals from an upstream detector), and complete detection (also generating proposals).
- Do not describe the project as clinically validated or intended for diagnosis.
- Distinguish probability calibration from predictive uncertainty. Any uncertainty estimator and inference cost must be specified and validation-selected; abstention is a research output, not a clinical referral.
- Support resource-efficiency claims with measured parameter count, FLOPs/MACs, latency, throughput, and peak memory under documented hardware, shape, precision, and timing methodology.

## Coding conventions

- Follow existing Python style where compatible, but keep research code in a dedicated `src/luna16/` namespace with an explicit research config.
- Prefer typed, small functions with explicit inputs/outputs and visible validation failures. Avoid silent fallback behavior for invalid labels, missing scans, or geometry errors.
- Keep label names explicit (`nodule_candidate`, `non_nodule_candidate`) and validate the official numeric mapping at data-ingestion time.
- Make coordinate transforms and patch preprocessing deterministic and independently testable. Do not use filename ordering as a patient/scan grouping substitute.
- Keep changes surgical and scoped to the research pipeline; do not change the existing classifier, API, or frontend as part of this research work.
- Document any proposed model architecture fully (3D layers, widths, input shape, initialization) and keep the reference ResNet-18 and comparisons predeclared. Do not select a final architecture using outer-fold results and reuse that same score as an unbiased estimate.

## Testing requirements

- Add focused tests for binary label mapping, candidate-to-scan joins, official subset/fold integrity, and scan-level non-overlap across partitions.
- Test world-coordinate to voxel-index conversion with synthetic non-identity origin, spacing, and direction; test patch bounds and inverse physical mapping.
- Test that preprocessing preserves its declared physical field of view and that any resampling transform is recorded.
- Test model input/output shapes and finite logits for each architecture; test checkpoint/config compatibility.
- Test validation-only model selection, calibration, and abstention paths so outer-fold labels cannot affect these choices.
- Run the smallest relevant test set before broader tests; do not install large packages merely to run a task that does not require them.

## Data handling

- Do not download CT data, extract archives, or install large dependencies without explicit approval.
- Store datasets, archives, volumes, caches, candidate CSVs, model checkpoints, and large derived outputs outside Git in ignored storage.
- Never commit patient-identifiable data, DICOM identifiers, credentials, or data-use secrets. Do not upload private clinical data to external tools or services.
- Keep licensing/source notes, checksums, counts, exclusions, and schema metadata with the experiment manifests.
- Preserve raw input files and source row identity; never overwrite source data. Document any excluded candidates and their reasons.

## Reproducibility

- Set and record Python, NumPy, and PyTorch seeds and deterministic backend settings where available; record any non-determinism.
- For every experiment record config, seed, git commit and dirty state, Python/dependency versions, candidate CSV checksum, scan-to-subset manifest checksum, fold assignments, preprocessing version, checkpoint hash, metrics, confidence intervals, and hardware/runtime.
- Persist exactly one outer-test prediction per candidate per fold and verify complete fold coverage.
- Use scan-clustered confidence intervals and comparisons because candidates from the same scan are not independent.
- Report candidate-weighted and scan-weighted results distinctly; paired model comparisons must use the same held-out scans.
- Report candidate classification metrics and official LUNA16 FROC/CPM as separate endpoints. Follow the official evaluation script and rules before reporting an official benchmark score.
- Keep reports honest: include all folds and failures, note benchmark limitations, and do not state a desired result as a result.

