"""Unit tests for the frozen Track B preprocessing specification (Decision 005)."""

from __future__ import annotations

import importlib.util
import unittest

from luna16.preprocessing import (
    FROZEN_SPEC,
    PREPROCESSING_VERSION,
    PreprocessingSpec,
    patch_cache_key,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SITK = importlib.util.find_spec("SimpleITK") is not None


class PreprocessingSpecTests(unittest.TestCase):
    def test_frozen_spec_matches_decision_005(self) -> None:
        self.assertEqual(FROZEN_SPEC.version, PREPROCESSING_VERSION)
        self.assertEqual(FROZEN_SPEC.size_xyz, (64, 64, 64))
        self.assertEqual(FROZEN_SPEC.spacing_xyz_mm, (1.0, 1.0, 1.0))
        self.assertEqual(FROZEN_SPEC.clip_min, -1000.0)
        self.assertEqual(FROZEN_SPEC.clip_max, 400.0)
        self.assertEqual(FROZEN_SPEC.pad_value, -1000.0)

    def test_invalid_spec_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PreprocessingSpec(clip_min=400.0, clip_max=-1000.0)
        with self.assertRaises(ValueError):
            PreprocessingSpec(pad_value=-2048.0)  # outside [-1000, 400]
        with self.assertRaises(ValueError):
            PreprocessingSpec(size_xyz=(1, 64, 64))
        with self.assertRaises(ValueError):
            PreprocessingSpec(spacing_xyz_mm=(1.0, 0.0, 1.0))

    def test_cache_key_deterministic_and_sensitive_to_inputs(self) -> None:
        k1 = patch_cache_key("abc123", 42)
        k2 = patch_cache_key("abc123", 42)
        k3 = patch_cache_key("abc123", 43)
        k4 = patch_cache_key("def456", 42)
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k1, k4)
        with self.assertRaises(ValueError):
            patch_cache_key("", 42)
        with self.assertRaises(ValueError):
            patch_cache_key("abc123", 1)


@unittest.skipUnless(HAS_NUMPY, "NumPy required for intensity tests")
class IntensityNormalizationTests(unittest.TestCase):
    def test_clips_scanner_padding_and_metal_spikes(self) -> None:
        import numpy as np
        from luna16.preprocessing import normalize_intensity

        raw = np.array([-3024.0, -2048.0, -1024.0, -1000.0, -300.0, 400.0, 3095.0])
        scaled = normalize_intensity(raw)
        self.assertEqual(scaled.dtype, np.float32)
        self.assertTrue(np.all(scaled >= 0.0) and np.all(scaled <= 1.0))
        np.testing.assert_allclose(
            scaled,
            [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0],
            atol=1e-6,
        )

    def test_nonfinite_values_rejected(self) -> None:
        import numpy as np
        from luna16.preprocessing import normalize_intensity

        with self.assertRaises(ValueError):
            normalize_intensity(np.array([0.0, float("nan"), 10.0]))


@unittest.skipUnless(HAS_NUMPY and HAS_SITK, "NumPy and SimpleITK required")
class ExtractionTests(unittest.TestCase):
    def test_physical_patch_shape_padding_and_non_identity_direction(self) -> None:
        import numpy as np
        import SimpleITK as sitk
        from luna16.preprocessing import extract_candidate_patch

        arr = np.full((24, 24, 24), -300, dtype=np.int16)
        img = sitk.GetImageFromArray(arr)
        img.SetOrigin((10.0, -20.0, 30.0))
        img.SetSpacing((0.7, 0.7, 2.0))
        img.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))

        # Place candidate at the image corner so part of the 64 mm patch pads.
        corner_world = img.TransformIndexToPhysicalPoint((0, 0, 0))
        tensor, meta = extract_candidate_patch(img, corner_world)
        self.assertEqual(tensor.shape, (1, 64, 64, 64))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreater(meta["outside_source_center_bounds_fraction"], 0.0)
        self.assertAlmostEqual(float(tensor.min()), 0.0, places=6)  # air-padded -1000 -> 0.0
        self.assertAlmostEqual(float(tensor.max()), 0.5, places=5)  # -300 -> (-300+1000)/1400 = 0.5


if __name__ == "__main__":
    unittest.main()
