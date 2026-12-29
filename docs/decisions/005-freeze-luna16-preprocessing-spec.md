# Decision 005: Freeze LUNA16 3D preprocessing specification

**Status:** Accepted 2026-12-29 after review of the `subset0` preprocessing QC report (`luna16_qc_20261229T054300_082164Z.zip`).

## Decision

Freeze the training and evaluation patch preprocessing specification for Track B (`src/luna16/preprocessing.py`):

- **Output grid:** `64 × 64 × 64` voxels at **`1.0 × 1.0 × 1.0 mm`** isotropic spacing (`64 mm` voxel-support FOV per axis).
- **Resampling:** Full physical-coordinate affine transform via `SimpleITK.Resample` with linear interpolation and identity output direction in the source physical frame. Subvoxel candidate center is preserved (no rounding to integer voxel index).
- **Boundary policy:** Out-of-bounds voxels are padded with **`-1000.0`** (air-clip floor). No candidates are dropped; `outside_source_center_bounds_fraction` is recorded in patch metadata.
- **Intensity transform:** Clip stored values to **`[-1000.0, 400.0]`**, then linearly scale to **`[0.0, 1.0]`** (`float32`): `(clip(x, -1000, 400) + 1000) / 1400`.
- **Output tensor shape:** `(1, 64, 64, 64)` (`C, Z, Y, X`), `float32`.
- **Version tag:** `luna16-preproc-v1`.

## Supporting Evidence (`subset0` QC, 2026-12-29)

- **Tests:** 10/10 passed in Colab (zero skips; `Python 3.13.18`, `NumPy 2.4.6`, `pandas 2.2.3`, `SimpleITK 2.6.0`).
- **Synthetic linear-ramp max error:** `1.83e-6` across odd and even grids with non-identity direction and anisotropic spacing.
- **Coverage:** 89/89 scans, 79,135/79,135 candidate rows, 0 labels changed, 0 rows excluded.
- **Candidate/reference alignment:** 0 positive candidates outside all reference radii; 0 negative candidates inside any reference radius.
- **Data type & scaling fields:** 89/89 `int16`, 0 non-finite voxels, 0 explicit rescale/slope/intercept fields in `.mhd` headers.
- **Intensity extrema:** `exact_min` clustered strictly at four scanner air/out-of-FOV padding sentinels: `-3024` (34 scans), `-2048` (24 scans), `-1000` (16 scans), `-1024` (15 scans). `exact_max` ranged `1571` to `3095` (only 3/89 scans > `3071`).
- **Boundary crossings:** 1,495 / 79,135 (1.89%) candidate patches cross the source voxel-centre boundary.
- **Visual overlays:** Sampled positive candidates (`236738`, `68247`) are centered across XY/XZ/YZ inside reference spheres; sampled negative candidates (`349934`, `76682`, `421006`) show expected vessel/parenchyma mimics.

## Limitations and Explicit Non-Claims

- Stored `int16` values are consistent with Hounsfield units, but explicit `.mhd` scaling tags are absent; metadata labels them as stored values rather than independently verified scanner-calibrated HU.
- Anatomical LPS/RAS frame naming remains unverified; resampling stays in the source physical frame.
- All 9 remaining subsets (`subset1`–`subset9`) must still pass metadata/intensity verification before claiming full-dataset completion.
- Boundary policy and intensity window are fixed *before* any model training or outer-fold evaluation. No outer-fold labels were inspected to choose these values.
