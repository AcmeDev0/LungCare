# Decision 004: Physical-grid QC before freezing training preprocessing

Status: accepted implementation scope from the user's request; scientific
interpretation and training specification remain pending real-data review.

## What and why

Add `src/luna16/preprocessing_qc.py`, focused tests, and a self-contained Colab
notebook. Validate a known physical ramp before using real volumes. Then measure
stored-value distributions, preserve all candidate rows, compare reference point
geometry descriptively, and export a predetermined sample of magnified views.
The diagnostic 64 mm grid makes physical scale explicit across varying source
spacing. This is not a claim that 64 mm is optimal for training.

## Alternatives rejected

- Automatically map values below -1024 to air: source semantics remain unresolved.
- Use candidate/reference distance to rewrite labels: a spherical relation is not
  the official candidate labelling procedure or a segmentation reference.
- Use equal voxel-count crops on all scans: physical coverage would vary.
- Round the candidate to a source voxel before extraction: loses subvoxel position.
- Fit preprocessing on pooled test-fold labels: violates the research design.
- Immediately cache all candidate patches: premature before intensity, boundary
  and geometry decisions are scientifically reviewed.

## Traceability and completion

Record source archive/report/module hashes, raw-volume hashes, original row IDs,
official subsets, source and output geometry, interpolation, support bounds,
software versions and example selection. Preserve partial reports after failure.
See `research/PREPROCESSING_QC_PLAN.md` for the ordered acceptance criteria.

Changes apply only to the isolated LUNA16 research track.

## Validation completed 2026-12-19

All 11 focused tests passed without skips: six specification/provenance tests,
three numerical tests, one synthetic end-to-end dataset test, and one notebook
compilation/source-snapshot test. The end-to-end test verifies archive/raw
integrity, candidate accounting, unchanged labels, pending-review status and PNG
creation. The first real inspection ZIP was also accepted by the new report
verifier (89 scans, 79,135 candidates).

Local test environment: Python 3.11.0, NumPy 2.4.6, SimpleITK 2.6.0, pandas 3.1.2,
Matplotlib 3.11.2. Libraries were installed into ignored `data/qc_test_env` to
avoid altering the legacy runtime. The Colab notebook repeats the numerical and
integration tests and rejects skipped tests before real-data QC.

The new module has not yet run on the user's original CT volumes. These test
results establish software behaviour on controlled inputs, not HU interpretation,
candidate localization validity, or training readiness on subset0.
