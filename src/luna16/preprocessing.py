"""Frozen Track B physical-coordinate 3D patch extraction (Decision 005).

This module implements the frozen `luna16-preproc-v1` specification derived
from the subset0 QC report (`luna16_qc_20261229T054300_082164Z.zip`):
- Physical grid: 64 x 64 x 64 voxels at 1.0 x 1.0 x 1.0 mm isotropic spacing.
- Resampling: SimpleITK linear interpolation in source physical frame.
- Boundary policy: air-clip floor padding (-1000.0); no candidates dropped.
- Intensity scaling: clip [-1000.0, 400.0] -> linear [0.0, 1.0], float32.
- Output array shape: (1, Z, Y, X) float32 ready for 3D PyTorch models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Sequence

import numpy as np

PREPROCESSING_VERSION = "luna16-preproc-v1"


@dataclass(frozen=True)
class PreprocessingSpec:
    """Immutable patch-extraction and intensity specification."""

    version: str = PREPROCESSING_VERSION
    size_xyz: tuple[int, int, int] = (64, 64, 64)
    spacing_xyz_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    clip_min: float = -1000.0
    clip_max: float = 400.0
    pad_value: float = -1000.0

    def __post_init__(self) -> None:
        if len(self.size_xyz) != 3 or any(
            type(n) is not int or n < 2 for n in self.size_xyz
        ):
            raise ValueError("size_xyz must contain three integers >= 2.")
        if len(self.spacing_xyz_mm) != 3 or any(
            not math.isfinite(s) or s <= 0 for s in self.spacing_xyz_mm
        ):
            raise ValueError("spacing_xyz_mm must contain three finite positive floats.")
        if not (
            math.isfinite(self.clip_min)
            and math.isfinite(self.clip_max)
            and self.clip_max > self.clip_min
        ):
            raise ValueError("clip_max must be finite and strictly greater than clip_min.")
        if not math.isfinite(self.pad_value):
            raise ValueError("pad_value must be finite.")
        if not (self.clip_min <= self.pad_value <= self.clip_max):
            raise ValueError("pad_value must lie within [clip_min, clip_max].")

    @property
    def digest(self) -> str:
        """Stable SHA-256 fingerprint of this preprocessing specification."""
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def output_origin_xyz(self, center_world_xyz: Sequence[float]) -> tuple[float, float, float]:
        if len(center_world_xyz) != 3 or not all(
            math.isfinite(float(c)) for c in center_world_xyz
        ):
            raise ValueError("center_world_xyz must contain three finite coordinates.")
        return tuple(
            float(c) - ((n - 1) / 2.0) * s
            for c, n, s in zip(center_world_xyz, self.size_xyz, self.spacing_xyz_mm)
        )  # type: ignore[return-value]


FROZEN_SPEC = PreprocessingSpec()


def normalize_intensity(
    values: np.ndarray,
    spec: PreprocessingSpec = FROZEN_SPEC,
) -> np.ndarray:
    """Clip stored CT values and linearly scale to [0, 1] float32.

    Raises ValueError if any non-finite value is present so corrupt data
    cannot silently propagate into training.
    """
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Input patch contains non-finite values.")
    clipped = np.clip(array, spec.clip_min, spec.clip_max)
    scaled = (clipped - spec.clip_min) / (spec.clip_max - spec.clip_min)
    return scaled.astype(np.float32, copy=False)


def patch_cache_key(
    raw_sha256: str,
    source_row: int,
    spec: PreprocessingSpec = FROZEN_SPEC,
    *, source_identity: str = "",
) -> str:
    """Deterministic cache key tying a patch to source bytes, row ID, and spec."""
    if not raw_sha256 or not isinstance(raw_sha256, str):
        raise ValueError("raw_sha256 must be a non-empty string.")
    if type(source_row) is not int or source_row < 2:
        raise ValueError("source_row must be an integer >= 2.")
    token = f"{spec.version}|{spec.digest}|{raw_sha256}|{source_row}|{source_identity}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def extract_candidate_patch(
    image: Any,
    center_world_xyz: Sequence[float],
    spec: PreprocessingSpec = FROZEN_SPEC,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract a normalized (1, Z, Y, X) float32 patch in physical coordinates.

    Args:
        image: Scalar 3D SimpleITK.Image with valid origin/spacing/direction.
        center_world_xyz: Candidate (x, y, z) physical/world coordinate.
        spec: Frozen PreprocessingSpec (defaults to Decision 005 spec).

    Returns:
        (tensor_array, metadata) where tensor_array has shape (1, Z, Y, X)
        and dtype float32 scaled to [0, 1].
    """
    import SimpleITK as sitk

    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D SimpleITK image.")

    origin_xyz = spec.output_origin_xyz(center_world_xyz)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    resampled = sitk.Resample(
        image,
        list(spec.size_xyz),
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkLinear,
        list(origin_xyz),
        list(spec.spacing_xyz_mm),
        list(direction),
        float(spec.pad_value),
        sitk.sitkFloat32,
    )

    # Track how much of the physical grid lies outside source voxel-centre bounds.
    z, y, x = np.indices(tuple(reversed(spec.size_xyz)), dtype=np.float64)
    output_indices = np.stack([x, y, z], axis=-1)
    world = np.asarray(origin_xyz, dtype=np.float64) + output_indices * np.asarray(
        spec.spacing_xyz_mm, dtype=np.float64
    )
    src_dir = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    src_affine = src_dir @ np.diag(np.asarray(image.GetSpacing(), dtype=np.float64))
    src_inv = np.linalg.inv(src_affine)
    src_indices = (world - np.asarray(image.GetOrigin(), dtype=np.float64)) @ src_inv.T
    src_size = np.asarray(image.GetSize(), dtype=np.float64)
    valid = (
        (src_indices >= -1e-7) & (src_indices <= src_size - 1.0 + 1e-7)
    ).all(axis=-1)

    raw_values = sitk.GetArrayFromImage(resampled)
    raw_values[~valid] = spec.pad_value
    normalized = normalize_intensity(raw_values, spec=spec)
    tensor_array = np.expand_dims(normalized, axis=0)  # (1, Z, Y, X)

    metadata: dict[str, Any] = {
        "preprocessing_version": spec.version,
        "preprocessing_spec_sha256": spec.digest,
        "size_xyz": list(spec.size_xyz),
        "spacing_xyz_mm": list(spec.spacing_xyz_mm),
        "voxel_support_fov_mm": [
            n * s for n, s in zip(spec.size_xyz, spec.spacing_xyz_mm)
        ],
        "origin_xyz": list(origin_xyz),
        "direction": list(direction),
        "center_world_xyz": [float(c) for c in center_world_xyz],
        "source_origin_xyz": list(image.GetOrigin()),
        "source_spacing_xyz": list(image.GetSpacing()),
        "source_direction": list(image.GetDirection()),
        "source_size_xyz": list(image.GetSize()),
        "source_center_index_xyz": list(
            image.TransformPhysicalPointToContinuousIndex(
                tuple(float(c) for c in center_world_xyz)
            )
        ),
        "interpolation": "linear",
        "boundary_policy": f"constant_pad_{spec.pad_value}",
        "outside_source_center_bounds_fraction": float(1.0 - valid.mean()),
        "intensity_units": (
            "LUNA16 int16 stored values (consistent with HU; explicit MHD scaling fields absent)"
        ),
        "clip_range": [spec.clip_min, spec.clip_max],
        "output_range": [0.0, 1.0],
        "output_dtype": "float32",
        "output_shape_czyx": list(tensor_array.shape),
    }
    return tensor_array, metadata
