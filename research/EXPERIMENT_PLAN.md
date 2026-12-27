# Experiment Plan

**Status:** Model experiments remain proposed. Subset0 download and initial inspection completed in Colab on 2026-12-16. Diagnostic preprocessing QC is implemented for the next run; training preprocessing remains unfrozen. No model has been trained. See `PREPROCESSING_QC_PLAN.md`.

## Phase 0: data and protocol checks

Before modeling:

- Obtain approval to access/use LUNA16 data, then verify its license and source against the official [LUNA16 data page](https://luna16.grand-challenge.org/Data/).
- Audit only `candidates_V2.csv`; reject the older `candidates.csv`. Record its checksum, exact headers, label values, counts by label, unique scan count, duplicate rows, missing/extra scan IDs, and row-to-volume mapping.
- Build and validate a scan-to-official-subset manifest from the provided subset folders. A scan must map to exactly one of subsets 0–9; every candidate for that scan inherits the same outer fold.
- Verify `.mhd`/`.raw` pairing, dimensions, voxel spacing, origin, direction, pixel value scaling/HU semantics, and finite physical coordinates. Unit-test world-to-index conversion on known synthetic geometries including non-identity direction and spacing, coordinate convention, and array-axis order. Do not treat world coordinates as voxel indices.
- Freeze candidate inclusion/exclusion, physical patch field of view, orientation, target spacing, output shape, interpolation, boundary handling, intensity preprocessing, and candidate identity before outer-fold evaluation. Log all exclusions; do not filter using model output. Preserve the patch transform with each patch.
- Do not infer segmentation masks. The task data supplies candidate points and binary candidate labels, not voxel-level nodule masks.
- Record a data-card/manifest with source/license, checksums, verified headers and schema, label and scan counts, exclusions, and geometry/intensity assumptions. Do not assume values are Hounsfield units until the source representation and scaling are verified.

## Models and controlled comparisons

All models receive the same scan-disjoint candidate patches, outer folds, preprocessing, training budget, optimizer-selection process, and random-seed schedule. Tune on inner development partitions only.

1. **Baseline: 3D ResNet-18.** A fully 3D residual network with the ResNet-18 basic-block depth pattern, a documented 3D stem, global pooling, and a two-logit binary head. Do not imply it is a pretrained 2D ResNet unless a verified 3D pretraining source is explicitly selected. Fix the stem, widths, patch tensor, and parameter initialization in the config before outer testing.
2. **Compact 3D CNN.** A deliberately small sequence of 3D convolution, normalization, activation, and pooling blocks with global pooling. Select its channel widths using development folds and report the full configuration.
3. **Depthwise-separable 3D CNN.** Factor each spatial 3D convolution into depthwise 3D filtering and pointwise channel mixing. Match training conditions and measure actual compute; fewer parameters alone do not prove faster inference.
4. **Optional attention ablation.** Add one pre-specified lightweight channel-attention module to the selected baseline block(s). Compare against the same backbone without attention; do not introduce a sequence of attention variants selected using outer-fold results.

Use the same loss and sampling strategy across the main architecture comparison unless an imbalance-handling experiment is separately pre-specified. Report the natural positive prevalence and evaluate the full eligible candidate set in each outer test fold. If training negatives are subsampled for compute, use training partitions only, log the sampling rule/seed, and do not subsample evaluation candidates.

Predeclare ResNet-18 as the reference and the complete set of confirmatory comparisons. Report all planned architectures; do not choose a final model by ranking outer-fold metrics and reuse that same ranking as an unbiased selected-model estimate. Any architecture/configuration selection must be nested within each outer development set or use a separate development protocol.

## Training, calibration, and selection

- Official ten-fold outer evaluation: hold out one official subset at a time; train/validate using the remaining nine. A scan must not cross train, validation, and test.
- Use a scan-grouped inner validation partition drawn only from the nine development subsets for early stopping and model/hyperparameter decisions. Make any tuning procedure nested or otherwise fixed before outer evaluation.
- Save each fold's model-selection metric and checkpoint identity. Do not use outer test loss, predictions, or labels to revise the pipeline.
- Fit temperature scaling using validation logits and labels only. Evaluate calibration on the outer test fold.
- Define selective prediction as a validation-selected confidence/rejection rule. Report the full coverage-risk curve and point(s) selected without inspecting test outcomes; no fixed performance target is assumed.
- Keep probability calibration and uncertainty estimation distinct. As an uncertainty analysis, pre-specify either MC dropout with a fixed number of stochastic passes or a small deep ensemble with a fixed number of members, each trained only on that outer fold's training scans. Use predictive entropy for the selected predictive distribution; use ensemble disagreement only if the ensemble is the pre-specified method. Compare the selected uncertainty score with calibrated maximum probability as a selective-prediction score. Fit/choose all settings using validation only, and report added inference time/memory. If this budget is not approved, limit claims to calibrated confidence and do not call it a full uncertainty estimate.
- Use fixed, documented seeds. Record all software versions, GPU/runtime details, configs, git revision and dirty state, CSV/checksum, fold manifest/checksum, transforms, checkpoint hash, and metrics.

## Measurements

### Discrimination

- Primary: candidate-level average precision/AUPRC with positive prevalence.
- Secondary: AUROC, sensitivity, specificity, precision, confusion matrix, and fold-wise metrics.
- Candidate-level metrics weight scans according to their number of candidates. Also report per-scan false-positive counts and scan-level Brier scores averaged across scans (where defined), alongside candidate-weighted metrics. Identify the weighting used for each; do not imply that individual candidate rows are independent.
- Report the number of positive candidates and per-scan distributions of false-positive candidate scores/counts as descriptive classifier results.
- Keep the three tasks distinct: **candidate classification** measures prediction on provided labeled candidate rows; **false-positive reduction** uses classifier scores to rank/filter proposals from an upstream candidate generator; **complete detection** also generates proposals and evaluates detections against scan annotations. This study implements candidate scoring on provided proposals, not a complete detector.
- Do not label candidate AUROC/AUPRC or a custom false-positive count as official LUNA16 FROC/CPM. An official-style FPRED score requires applying the official evaluation script to the required candidate output and reproducing its reference, excluded-finding, coordinate, operating-point, and interval rules. It is a separate secondary endpoint and must not be tuned on outer-test labels.

### Calibration and selective prediction

- Brier score, reliability plot, and expected calibration error with specified bins.
- Coverage-risk curves; risk and retained coverage at validation-selected operating points.
- Confidence intervals must resample scans (clusters), not candidate rows independently.
- Treat uncertainty as empirical model-score/selection behavior on this benchmark, not a guarantee of epistemic certainty or clinical safety.

### Resource efficiency

On a fixed, recorded Colab T4/runtime (or other explicitly recorded hardware), measure:

- trainable and total parameter count;
- FLOPs or MACs for the fixed 3D patch shape and batch size, stating the counting convention, software/tool, and whether one multiply-add is counted as one or two operations;
- peak GPU memory and, where practical, CPU memory;
- training wall time and number of optimization steps;
- model-only inference latency and candidates per second, plus end-to-end patch extraction/loading/preprocessing latency separately;
- throughput at a documented batch size and precision mode.

For timing, record GPU/CPU model, software/runtime versions, precision, batch size, warm-up, repetitions, synchronization method, and summary statistic. Compare architectures on identical hardware, inputs, and timing boundaries; report batch-one latency as well as a stated throughput batch. Parameter/FLOP counts alone do not establish measured speed or low-resource deployability.

Keep the full scan volumes out of GPU memory. Extract/cache candidate patches on CPU or local runtime storage, stream batches, and use mixed precision only after numerical checks. Choose batch size based on available memory within training folds; record any gradient accumulation or reduced-resolution settings. Do not claim “resource-efficient” without measurements and a comparison under the same conditions.

### Explainability

- Generate 3D Grad-CAM (or a pre-specified 3D saliency method) in patch coordinates and map it back to physical coordinates using the recorded patch transform.
- Inspect positive and negative examples across outer folds; test explanation sensitivity with parameter randomization and controlled input perturbation.
- Use the candidate center as a point of reference, not as a segmentation mask. No voxel-overlap metric is valid without a suitable nodule mask.
- Report failures and instability; visualizations are not proof that the model reasons clinically.

### Robustness

Pre-specify test-only analyses for input intensity perturbations, small spatial perturbations, and available spacing/slice-thickness strata. Apply any transform design only using development data. Report subgroup counts and uncertainty; do not tune transformations or thresholds on outer-test results. Do not claim external validation: the ten LUNA16 subsets are internal folds of one benchmark.

## Statistical analysis

- Use scan-cluster bootstrap confidence intervals for pooled out-of-fold metrics; preserve scan-level clusters and document bootstrap seed and replicate count.
- Compare predeclared architectures on the same held-out scans using paired scan-aware resampling. Report effect estimates and intervals, not only p-values. If the best architecture is selected from these comparisons, its selected-model performance needs nested selection or a separate untouched evaluation; do not reuse the comparison folds as confirmatory evidence for the selected winner.
- Specify a small set of primary comparisons before evaluating outer folds; label all other architecture/attention/robustness analyses exploratory and address multiplicity.
- Report all ten fold results, pooled out-of-fold results, class counts, exclusions, and invalid/failed runs. Do not select or report only the best fold or seed.
- No target metric or result is assumed in advance; all metrics remain unobserved until experiments are approved and run.

