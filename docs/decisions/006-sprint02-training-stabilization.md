# Decision 006: Training stabilization and bounded Colab pilot

**Date:** 2027-01-02. **Base:** `37bab4e5d29c463fce9faf29d6636f50091da326` (research-redesign).
**Status:** Engineering pilot prepared; external execution and actual metrics pending.

## Decision

Use one maintained Colab training notebook. Keep historical inspection/QC notebooks and the deployed legacy 2D frontend/API intact. No mass deletion of research evidence or deployed files. One verified archive at a time, using existing Drive archives first; extracted volumes and patches live on ephemeral Colab storage. All output stays in a new timestamped Drive run directory. The archive catalog uses the Zenodo v3 records 3723295 and 4121926; verify MD5 prior to extraction. The candidate CSV is inside candidates_V2.zip.

Pilot: subsets 0 and 1, cap 12 negative candidates per scan and retain positives. Group splits by scan; subset0 held out; subset1 split for development. This changes candidate prevalence in validation and test. The pilot is exclusively an engineering check; no clinical, benchmark, or publication-grade accuracy claim. Fixed seed 42 and 3 epochs of Depthwise3D are smoke-run choices, not a selected final model. All architecture comparisons must use the same partitions and sampling.

Full study: require all ten official subsets, verified manifest candidate count, no global negative cap. Optional negative reduction applies only after inner training split; validation/test remain complete. Uncompressed full candidate patches exceed free Colab disk. A future storage-efficient full-fold implementation must stream/all-candidate evaluate without altered prevalence. Do not attempt a full uncompressed cache on free Colab; the CLI refuses when projected disk is inadequate.

## Reproducibility

Cache identity includes raw hash, MHD header hash, candidate CSV hash, coordinate, scan ID, source row and frozen preprocessing spec. Manifest merge validates provenance, coverage, unique candidate rows and scan assignments. Trainer records mode, split, history, checkpoint, test logits, calibration and configuration. Zero coverage means undefined selective risk. CI uses all scientific dependencies and disallows skipped tests.

## Tradeoffs and alternatives

Do not download all archives simultaneously or cache every 1-MiB patch to free Drive. Do not substitute the old candidates.csv release. Keep legacy deployable code until verified 3D inference artifacts exist; postpone 3D Grad-CAM, model fine-tuning and deployment until a valid run and evaluation. Do not conflate nodule candidates with cancer diagnosis.
