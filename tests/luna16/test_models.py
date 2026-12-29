"""Unit tests for the three predeclared Track B 3D architectures."""

from __future__ import annotations

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch required for 3D model tests")
class ModelArchitectureTests(unittest.TestCase):
    def test_all_registered_models_produce_finite_binary_logits(self) -> None:
        import torch
        from luna16.models import MODEL_REGISTRY, build_model, count_parameters

        torch.manual_seed(42)
        x = torch.rand(2, 1, 64, 64, 64)
        param_counts = {}

        for name in MODEL_REGISTRY:
            model = build_model(name)
            model.eval()
            with torch.no_grad():
                logits = model(x)
            self.assertEqual(tuple(logits.shape), (2, 2))
            self.assertTrue(torch.isfinite(logits).all())
            counts = count_parameters(model)
            self.assertGreater(counts["total_parameters"], 0)
            self.assertEqual(counts["total_parameters"], counts["trainable_parameters"])
            param_counts[name] = counts["total_parameters"]

        self.assertLess(param_counts["compact3d"], param_counts["resnet3d18"])
        self.assertLess(param_counts["depthwise3d"], param_counts["resnet3d18"])

    def test_factory_rejects_invalid_model_and_classes(self) -> None:
        from luna16.models import build_model

        with self.assertRaises(ValueError):
            build_model("unknown_net")
        with self.assertRaises(ValueError):
            build_model("resnet3d18", num_classes=3)


if __name__ == "__main__":
    unittest.main()
