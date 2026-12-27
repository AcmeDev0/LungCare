# Research Protocol

**Working title:** Resource-Efficient, Uncertainty-Aware 3D Deep Learning for Pulmonary Nodule Candidate Classification in Chest CT

**Status:** Protocol draft with subset0 ingestion and initial inspection completed on 2026-12-16. Diagnostic preprocessing QC is prepared for execution; no model experiment has been run. The original model comparison and fold-selection safeguards remain in force.

## Research question

Among locations in the LUNA16 false-positive-reduction candidate set, how do a 3D ResNet-18, a compact 3D CNN, and a depthwise-separable 3D CNN compare for binary nodule-candidate classification when candidate patches are extracted in physical coordinates and evaluated with scan-disjoint folds respecting the ten official LUNA16 subsets? What discrimination, calibration, selective-risk, robustness, explanation-stability, and measured resource trade-offs are observed?

## Hypotheses

1. A 3D patch classifier can use spatial context to discriminate positive from negative candidate locations; this is a hypothesis to test, not an established result for this project.
2. Compact and 3D depthwise-separable variants may reduce parameter count, memory use, or inference time relative to a 3D ResNet-18. Any accuracy/calibration trade-off must be measured; no non-inferiority margin or performance target is assumed.
3. Confidence-based abstention may trade candidate coverage for lower error on retained candidates. This does not imply clinical safety or patient-level uncertainty guarantees.

These are hypotheses only. There are no prespecified performance targets, preliminary LUNA16 results, or claims that any architecture is superior.

## Objectives

1. Audit `candidates_V2.csv`, the corresponding LUNA16 scans, labels, official subsets, and geometry before constructing patches.
2. Establish reproducible, scan-disjoint ten-fold evaluation using the official subset assignments.
3. Compare a 3D ResNet-18 baseline, a compact 3D CNN, and a 3D depthwise-separable CNN under matched data and evaluation conditions; optionally evaluate one attention ablation.
4. Measure discrimination, calibration, selective coverage-risk behavior, explanation stability, and resource use without tuning on held-out folds.
5. Report limitations and negative results plainly.

## Proposed contributions

The planned contribution is a reproducible, geometry-aware comparison of these specified 3D candidate classifiers under scan-disjoint official-subset evaluation, with validation-only calibration/selection, scan-clustered uncertainty estimates, and explicitly measured computation. This contribution is conditional on successful data and protocol verification. It is not a claim that 3D candidate classification, ResNet architectures, calibration, or selective prediction are new; prior LUNA16 work already includes 3D candidate classifiers. Any stronger novelty claim requires a systematic, up-to-date review and comparison of split, candidate-set, geometry, metrics, and resource protocols in prior work.

## Intended use and scope

This is a research-only binary classifier for **precomputed pulmonary nodule candidates**. It assigns a score to a candidate location to support false-positive-reduction research. It does not generate candidates, locate nodules across a scan, classify cancer, estimate malignancy, provide a diagnosis, or direct patient care. Its output is not intended for clinical use.

## Dataset and labels

- **Dataset:** LUNA16 false-positive reduction track, using `candidates_V2.csv` and the corresponding CT volumes. Do not substitute the older `candidates.csv`.
- **Official source facts:** the LUNA16 data page describes ten CT subsets for ten-fold cross-validation, MetaImage `.mhd` headers with separate `.raw` pixel data, world-coordinate candidate locations, and candidate labels `1` for nodule and `0` for non-nodule. It describes the reference nodules as findings accepted by at least three of four radiologists. These are imaging-reference labels, not pathology-confirmed cancer labels. See the [official LUNA16 data page](https://luna16.grand-challenge.org/Data/).
- **Units of analysis:** candidate rows are classification examples; `seriesuid` identifies the scan grouping unit. Candidates from one scan must never occur in different partitions. Multiple candidates can correspond to one nodule, so candidate rows are not independent observations.
- **Label handling:** validate the actual CSV schema, value set, row counts, duplicate rows, missing scans, and label distribution against the official documentation before training. Preserve source rows and record any exclusions with reasons. Do not infer a candidate's malignancy from its positive label.
- **Geometry:** candidate coordinates are in physical/world coordinates. Read image origin, direction, spacing, dimensions, and voxel-value scaling from the source volume. For index vector `i`, origin `o`, direction matrix `D`, and spacing diagonal matrix `S`, the physical position is `p = o + D S i`; invert that transform for continuous voxel indices. Confirm coordinate convention (including LPS/RAS if applicable) and array-axis ordering against the image reader. Preserve source geometry and record any resampling transform; do not treat world coordinates as array indices or silently reorder axes.
- **Patch definition:** define a physical field of view and patch sampling rule before the outer evaluation. If a fixed model tensor shape requires resampling, define the physical output grid, interpolation, intensity handling, and inverse coordinate mapping on development data, then freeze them before testing. Retain the source spacing and geometry alongside every patch.
- **Patch extraction:** sample the original volume at physical coordinates on a declared, consistently oriented 3D grid centered at each candidate; document subvoxel interpolation, target spacing, field of view, output dimensions, and boundary handling. Keep candidate world coordinates, continuous source index, integer crop bounds, source scan ID, source row ID, and forward/inverse patch transforms in metadata. Define in advance whether a candidate whose requested patch extends beyond the scan is padded or excluded; preserve and report it either way. Do not silently crop/resample by array coordinates alone.
- **Intensity handling:** verify the volume pixel representation and any rescale slope/intercept or HU conversion from source headers and authoritative dataset documentation before applying an intensity clip/window/normalization. Do not assume values are HU merely because the data are CT. Record the input range and all transforms; estimate any data-dependent normalization on training scans only.
- **Masks:** LUNA16 candidate data does not provide voxel-level nodule segmentation masks. Do not describe candidate labels or the provided lung segmentations as nodule masks.

## Inclusion and exclusion criteria

- Include every valid row from `candidates_V2.csv` that maps to a valid scan volume, has a documented binary label, and has finite world coordinates.
- Exclude only rows that cannot be interpreted or extracted after a documented validation rule (for example, missing scan volume, invalid coordinates, or unsupported/corrupt source image). Report exclusion counts and reasons before model evaluation.
- Do not remove difficult candidates, duplicate-looking candidates, or outliers based on model performance. Flag exact duplicate rows and adjudicate them using a prewritten rule while preserving the original table.
- Do not silently drop scans, labels, or candidate classes to make folds or training easier. If a fold or subset lacks a usable class, stop and document the limitation rather than moving scans across official subsets.

## Evaluation plan

1. Build a scan-to-official-subset manifest from the supplied subset directories. Verify every scan maps to exactly one official subset and that every candidate scan exists in the manifest. Fail closed on missing or conflicting mappings.
2. Use each official subset once as the outer held-out fold; the other nine subsets form that fold's development data. Keep every candidate from a scan together in the same partition.
3. Conduct model selection, early stopping, calibration, and selective-threshold selection using only scan-grouped inner training/validation data from the nine development subsets. Freeze the complete procedure before evaluating the outer fold. Never inspect outer-fold results to choose architecture, preprocessing, thresholds, or hyperparameters.
4. Report pooled out-of-fold predictions and fold-wise metrics. Primary discrimination measure: candidate-level average precision (AUPRC), with positive prevalence stated. Secondary measures: AUROC, sensitivity, specificity, precision, confusion matrix, and scan-level false-positive burden. Report per-scan summaries as well as pooled candidate-level summaries to expose scan-size weighting.
5. Report calibration with Brier score and a documented ECE binning method; fit temperature scaling on validation data only. Report reliability plots where sample size permits.
6. Report selective prediction as coverage-risk curves and the risk/coverage at thresholds selected using validation data only. Abstention means “not scored automatically” in this research workflow; it is not a referral or clinical decision.
7. Estimate uncertainty using scan-cluster resampling, not independent candidate-row resampling. Use paired, scan-aware comparisons for models evaluated on the same held-out scans. Present confidence intervals and fold variability; do not imply that folds are independent external cohorts.
8. Treat the LUNA16 official FROC/CPM as a separate challenge metric. Do not call ordinary candidate classification AUROC/AUPRC an official LUNA16 challenge score. Reproduce the official evaluation script and its rules before claiming an official FROC/CPM result.
9. Keep an experiment record containing configuration, seed, code revision and worktree state, candidate CSV checksum, source manifest and fold assignments, preprocessing/geometry specification, software versions, checkpoint checksum, metrics, and resource measurements.

### Additional evaluation safeguards

- The official subset is the outer-fold assignment; `seriesuid` is the group key for every inner split. Validate that each scan maps to exactly one official subset and that each candidate maps to exactly one existing scan volume. Preserve source row identity, scan UID, subset, and fold in all derived records.
- Predeclare 3D ResNet-18 as the reference model and lock the candidate architectures/comparisons before outer-fold evaluation. If any hyperparameter, patch design, calibration method, uncertainty score, or model is selected based on measured results, selection must occur using development scans only (nested within each outer training set) or on a separate development protocol. Do not select a “winner” from pooled outer-fold results and report that same estimate as unbiased performance.
- Generate exactly one outer-test prediction per eligible candidate row from the fold holding out that candidate's official subset. Verify complete one-time coverage and preserve row/scan/fold identity.
- Candidate-level average precision/AUPRC is the proposed primary metric, with prevalence stated. As it weights scans by candidate count, also report per-scan false-positive counts and scan-level Brier scores averaged across scans (where defined), alongside candidate-weighted metrics. Label all candidate-weighted and scan-weighted results explicitly.
- Distinguish calibration (probability agreement with empirical frequencies) from uncertainty estimation (for example predictive entropy or disagreement across stochastic/ensemble predictions). Define any uncertainty estimator and its inference cost before evaluation. Select abstention operating points using validation data only; abstention is not a referral or clinical decision.
- Use scan-cluster bootstrap confidence intervals and paired scan-cluster comparisons, not independent candidate-row resampling. Where source annotations support candidate-to-nodule association, account for repeated candidates from the same nodule in analysis. The official subsets are folds of one benchmark, not external cohorts.
- For efficiency, report parameter count, FLOPs/MACs with the counting convention and fixed input/batch shape, peak memory, and measured latency/throughput. Record hardware, software, precision, warm-up, repetitions, synchronization, batch size, and whether patch I/O/preprocessing is included; separate model-only from end-to-end timing.
- A candidate classifier scores supplied proposals; false-positive reduction ranks those proposals; complete detection must also generate proposals. Candidate AUROC/AUPRC and candidate false-positive counts are not the official detection FROC/CPM. Claim official evaluation only after reproducing the provided evaluation script, required output/coordinate format, reference and excluded-finding rules, operating points, and uncertainty procedure.

## Limitations

- Labels describe whether a provided candidate corresponds to a nodule under the benchmark's imaging reference standard; they are not pathology-confirmed cancer diagnoses.
- The candidate pool is produced by upstream detection algorithms. Results measure classification conditional on those candidate generators and do not measure end-to-end nodule detection.
- Candidates within a scan and candidates from a common nodule are correlated. Scan-grouped splitting and scan-level uncertainty estimates are required.
- LUNA16 is based on LIDC/IDRI data and its specific acquisition and annotation process; performance does not establish generalization to other institutions, scanners, populations, or clinical workflows.
- The benchmark does not provide nodule voxel masks for this task, limiting quantitative localization validation.
- The proposed architectures and trust analyses may be incremental: prior studies have already explored 3D candidate classification and false-positive reduction on LUNA16. Reproducibility and matched resource evaluation are potential contributions, not evidence of architectural novelty.
- Ten-fold evaluation on one benchmark measures internal cross-validation, not external-site generalization.
- This study will not establish clinical utility, patient outcomes, cancer risk, or clinical readiness.

