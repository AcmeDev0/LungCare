"""Calibration, selective prediction, and scan-clustered metrics for Track B."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def softmax_probs_pos(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute positive-class probability from (N, 2) logits with temperature T > 0."""
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and strictly positive.")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected logits shape (N, 2); got {arr.shape}.")
    scaled = arr / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp[:, 1] / exp.sum(axis=1)).astype(np.float64)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature on VALIDATION logits only by minimizing binary NLL."""
    import torch
    import torch.nn.functional as F

    logits_t = torch.as_tensor(val_logits, dtype=torch.float32)
    labels_t = torch.as_tensor(val_labels, dtype=torch.long)
    log_temp = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

    def closure():
        optimizer.zero_grad()
        temp = log_temp.exp().clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temp.detach().exp().clamp(min=0.05, max=20.0).item())


def brier_score_binary(y_true: np.ndarray, prob_pos: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(prob_pos, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Top-label ECE with uniform probability bins."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob_pos, dtype=np.float64)
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= 0.5).astype(np.int64)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def selective_risk(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    min_confidence: float,
) -> dict[str, float | int | None]:
    """Compute retained coverage and error rate for confidence >= min_confidence.

    Abstention is strictly a research selective-prediction output, not a clinical referral.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob_pos, dtype=np.float64)
    conf = np.maximum(p, 1.0 - p)
    keep = conf >= float(min_confidence)
    coverage = float(keep.mean())
    if not np.any(keep):
        return {"min_confidence": float(min_confidence), "coverage": 0.0, "risk": None, "retained": 0}
    pred = (p[keep] >= 0.5).astype(np.int64)
    risk = float(np.mean(pred != y[keep]))
    return {
        "min_confidence": float(min_confidence),
        "coverage": coverage,
        "risk": risk,
        "retained": int(keep.sum()),
    }


def compute_binary_metrics(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    scan_ids: list[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute candidate-weighted and (when scan_ids supplied) scan-weighted metrics."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob_pos, dtype=np.float64)
    pred = (p >= threshold).astype(np.int64)

    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))

    result: dict[str, Any] = {
        "count": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "positive_prevalence": float(np.mean(y == 1)),
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": brier_score_binary(y, p),
        "ece_15_bins": expected_calibration_error(y, p, n_bins=15),
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }

    if scan_ids is not None:
        by_scan: dict[str, list[int]] = defaultdict(list)
        for idx, uid in enumerate(scan_ids):
            by_scan[uid].append(idx)
        scan_briers = [brier_score_binary(y[idxs], p[idxs]) for idxs in by_scan.values()]
        scan_fps = [int(np.sum((y[idxs] == 0) & (pred[idxs] == 1))) for idxs in by_scan.values()]
        result["scan_count"] = len(by_scan)
        result["scan_weighted_brier_mean"] = float(np.mean(scan_briers))
        result["false_positives_per_scan_mean"] = float(np.mean(scan_fps))

    return result


def scan_cluster_bootstrap_ci(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    scan_ids: list[str],
    replicates: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float] | None]:
    """Bootstrap 95% CIs by resampling whole scans (never independent rows)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob_pos, dtype=np.float64)
    by_scan: dict[str, list[int]] = defaultdict(list)
    for idx, uid in enumerate(scan_ids):
        by_scan[uid].append(idx)
    scans = sorted(by_scan.keys())
    if len(scans) < 2:
        raise ValueError("Scan-cluster bootstrap requires at least 2 scans.")

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {"auprc": [], "auroc": [], "brier": []}
    for _ in range(replicates):
        drawn = rng.choice(scans, size=len(scans), replace=True)
        idxs: list[int] = []
        for uid in drawn:
            idxs.extend(by_scan[uid])
        ys, ps = y[idxs], p[idxs]
        samples["brier"].append(brier_score_binary(ys, ps))
        if len(np.unique(ys)) == 2:
            samples["auprc"].append(float(average_precision_score(ys, ps)))
            samples["auroc"].append(float(roc_auc_score(ys, ps)))

    intervals: dict[str, dict[str, float] | None] = {}
    for key, values in samples.items():
        if not values:
            intervals[key] = None
        else:
            intervals[key] = {
                "lower_95": float(np.percentile(values, 2.5)),
                "upper_95": float(np.percentile(values, 97.5)),
                "valid_replicates": len(values),
            }
    return intervals
