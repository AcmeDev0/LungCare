"""Unit tests for scan-disjoint fold splits and Track B evaluation math."""

from __future__ import annotations

import importlib.util
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def _synthetic_manifest() -> list[dict]:
    rows = []
    row_id = 2
    for subset in range(10):
        for scan_idx in range(3):
            uid = f"scan_{subset}_{scan_idx}"
            for label in (0, 1, 0):
                rows.append(
                    {
                        "source_row": row_id,
                        "seriesuid": uid,
                        "subset": f"subset{subset}",
                        "label": label,
                        "raw_sha256": f"sha_{subset}_{scan_idx}",
                    }
                )
                row_id += 1
    return rows


@unittest.skipUnless(HAS_NUMPY, "NumPy required for split integrity tests")
class SplitIntegrityTests(unittest.TestCase):
    def test_split_scan_ids_disjoint_and_deterministic(self) -> None:
        from luna16.datasets import split_scan_ids

        ids = [f"s{i}" for i in range(20)]
        t1, v1 = split_scan_ids(ids, val_fraction=0.2, seed=42)
        t2, v2 = split_scan_ids(ids, val_fraction=0.2, seed=42)
        self.assertEqual(t1, t2)
        self.assertEqual(v1, v2)
        self.assertTrue(t1.isdisjoint(v1))
        self.assertEqual(t1 | v1, set(ids))

    def test_outer_fold_has_zero_scan_overlap_and_full_coverage(self) -> None:
        from luna16.datasets import make_outer_fold_records

        records = _synthetic_manifest()
        train, val, test = make_outer_fold_records(records, outer_fold=3, val_fraction=0.2, seed=42)
        self.assertEqual(len(train) + len(val) + len(test), len(records))
        t_scans = {r["seriesuid"] for r in train}
        v_scans = {r["seriesuid"] for r in val}
        e_scans = {r["seriesuid"] for r in test}
        self.assertTrue(t_scans.isdisjoint(v_scans))
        self.assertTrue(t_scans.isdisjoint(e_scans))
        self.assertTrue(v_scans.isdisjoint(e_scans))
        self.assertTrue(all(r["subset"] == "subset3" for r in test))


@unittest.skipUnless(HAS_NUMPY, "NumPy required for evaluation math tests")
class EvaluationMathTests(unittest.TestCase):
    def test_softmax_probs_pos_and_invalid_temperature(self) -> None:
        import numpy as np
        from luna16.evaluate import softmax_probs_pos

        logits = np.array([[0.0, 0.0], [10.0, -10.0], [-10.0, 10.0]])
        probs = softmax_probs_pos(logits, temperature=1.0)
        np.testing.assert_allclose(probs, [0.5, 0.0, 1.0], atol=1e-6)
        with self.assertRaises(ValueError):
            softmax_probs_pos(logits, temperature=0.0)

    def test_brier_ece_and_selective_risk(self) -> None:
        import numpy as np
        from luna16.evaluate import (
            brier_score_binary,
            expected_calibration_error,
            selective_risk,
        )

        y = np.array([0, 1, 0, 1])
        p = np.array([0.05, 0.95, 0.45, 0.55])
        self.assertAlmostEqual(brier_score_binary(y, p), 0.1025, places=6)
        ece = expected_calibration_error(y, p, n_bins=10)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        sel = selective_risk(y, p, min_confidence=0.8)
        self.assertAlmostEqual(sel["coverage"], 0.5, places=6)
        self.assertAlmostEqual(sel["risk"], 0.0, places=6)
        self.assertEqual(sel["retained"], 2)


@unittest.skipUnless(HAS_NUMPY and HAS_SKLEARN, "NumPy and scikit-learn required for bootstrap CI tests")
class BootstrapTests(unittest.TestCase):
    def test_scan_cluster_bootstrap_returns_intervals(self) -> None:
        import numpy as np
        from luna16.evaluate import scan_cluster_bootstrap_ci

        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        p = np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.3, 0.7])
        scans = ["a", "a", "b", "b", "c", "c", "d", "d"]
        cis = scan_cluster_bootstrap_ci(y, p, scans, replicates=50, seed=7)
        for key in ("auprc", "auroc", "brier"):
            self.assertIsNotNone(cis[key])
            self.assertLessEqual(cis[key]["lower_95"], cis[key]["upper_95"])


if __name__ == "__main__":
    unittest.main()
