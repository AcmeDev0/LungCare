# LUNA16 preprocessing validation plan

Status: implementation prepared; real-data QC run pending. This document extends
the existing protocol and does not authorize model training or change its endpoints.

## Evidence entering this stage

The inspected report `20261216T064410_912999Z.zip` contains 89 subset0 scans,
79,135 inspected candidates (138 positive, 78,997 negative), and no candidates
outside its declared voxel-centre bounds. Source/report integrity checks passed
in that inspection. Other subsets were not inspected. These are data-audit
observations, not model results or patient counts.

## Ordered steps and acceptance evidence

1. Pass synthetic tests: full physical transforms, non-identity direction,
   anisotropic source spacing, odd/even centre placement, known linear-ramp
   interpolation, invalid support, intensity counting, and a tiny end-to-end run.
2. Verify the first report, official source archive, extracted header identities,
   raw CRC/size, and the unchanged annotation source before further analysis.
3. Inventory all subset0 volume intensities. Exact full-volume counts/extrema are
   distinct from stride-four sampled percentiles. Record extreme values and face
   occurrence without automatically treating them as padding or replacing them.
4. Relate every inspected candidate to reference centres/diameters. Preserve
   original labels and source-row identities. A diameter/2 geometric relation is
   descriptive; disagreements are review items, not label corrections or metrics
   from the official evaluator.
5. Produce up to six hash-selected scans per label, with one hash-selected
   candidate per scan/label, for magnified three-plane overlays. Record the fixed
   seed and selected rows before computing association results. This convenience
   sample is not representative validation of all candidates.
6. Review intensity conversion evidence, coordinate convention, overlays,
   association discrepancies and boundary rates. Preserve unresolved issues.
7. Only then write a separate frozen training-preprocessing specification.

## Diagnostic grid specification

- Shape: 64 x 64 x 64; spacing: 1 mm isotropic; physical voxel-support extent:
  64 mm per axis. First-to-last centre span is 63 mm.
- Centre: exact candidate world position at continuous index (31.5,31.5,31.5).
- Orientation: identity axes in the source physical frame. This does not assert
  LPS/RAS or anatomical axis naming.
- Sampling: linear interpolation with an identity output-to-input physical
  transform; source origin, direction and spacing are retained in the mapping.
- Boundary: conservative source voxel-centre bounds; outside samples become NaN
  in diagnostic arrays. The support mask is not an anatomical segmentation.
- Intensities: stored values without normalization or inferred rescaling.
- Outputs: PNGs and transform metadata; no cached training tensors.

This grid is an engineering inspection choice, not a performance-selected model
input. It must not be described as optimal. Numeric coordinate round trips and
plausible value ranges do not establish source calibration or anatomical meaning.

## Leakage and research-design safeguards

Subset0 exposure is logged as technical QC. Do not use candidate labels, radius
agreement, or resulting images to tune model performance or select a winning
preprocessing configuration across outer folds. Any empirical model/preprocessing
selection must occur inside each outer fold's development partitions, or a
separate protocol must explicitly designate development data and account for that
exposure. Preserve all ten official subsets; do not silently remove or reassign
subset0 while calling the result the original ten-fold protocol.

No class-dependent image transform, automatic exclusion, mask generation,
normalization fitting, class balancing, calibration, or model training occurs here.

## Running and reviewing

Use `notebooks/luna16_preprocessing_qc.ipynb` on CPU with Drive mounted. Set the
first inspection ZIP and archive directory. The notebook embeds the exact module
and tests because the research code may not yet be available from a remote clone.
The source snapshot hash and software versions are recorded. Tests run before data
processing; skipped numerical tests fail the Colab gate.

Outputs are written per completed scan to a new Drive run folder. An interrupted
run is partial evidence, not a passed audit; restart with a new run folder.
The export cell can package partial results. A full successful run still returns
`qc_complete_pending_scientific_review`, with `training_ready=false`.

The existing Python 3.13 Colab inspection environment and local Python 3.11 tests
are inspection environments. Record their actual versions; select and pin the
training environment separately before experiments.

## Primary technical references

- LUNA16 coordinates and evaluation context:
  https://luna16.grand-challenge.org/Evaluation/
- SimpleITK physical transforms/resampling (output-to-input transform semantics):
  https://insightsoftwareconsortium.github.io/SimpleITK-Notebooks/Python_html/21_Transforms_and_Resampling.html

These sources support geometry/evaluation context. They do not resolve this
dataset conversion's HU scaling or sentinel-value interpretation by themselves.
