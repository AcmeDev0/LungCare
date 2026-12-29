"""Scan-disjoint splits and cached 3D patch dataset for Track B (LUNA16)."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def _stable_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()


def split_scan_ids(
    scan_ids: list[str],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Deterministically split unique scan IDs into disjoint train and val sets."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must lie strictly between 0 and 1.")
    unique = sorted(set(scan_ids))
    if len(unique) < 2:
        raise ValueError("Need at least 2 unique scans to split into train and val.")

    ranked = sorted(unique, key=lambda uid: _stable_rank(uid, seed))
    n_val = max(1, min(len(unique) - 1, int(round(len(unique) * val_fraction))))
    val_scans = set(ranked[:n_val])
    train_scans = set(ranked[n_val:])
    assert train_scans.isdisjoint(val_scans)
    return train_scans, val_scans


def load_candidate_manifest(manifest_csv: Path) -> list[dict[str, Any]]:
    """Load and validate a candidate manifest CSV produced by the audit/QC stage."""
    required = {"source_row", "seriesuid", "subset", "class", "raw_sha256"}
    rows: list[dict[str, Any]] = []
    with Path(manifest_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest CSV has no header: {manifest_csv}")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Manifest CSV {manifest_csv} is missing columns: {sorted(missing)}"
            )
        seen_rows: set[int] = set()
        for raw in reader:
            source_row = int(raw["source_row"])
            if source_row in seen_rows:
                raise ValueError(f"Duplicate source_row {source_row} in manifest.")
            seen_rows.add(source_row)
            label = int(raw["class"])
            if label not in (0, 1):
                raise ValueError(
                    f"Invalid binary label {label} for source_row {source_row}."
                )
            subset = str(raw["subset"]).strip()
            if subset.isdigit():
                subset = f"subset{int(subset)}"
            uid = str(raw["seriesuid"]).strip()
            if not uid:
                raise ValueError(f"Empty seriesuid for source_row {source_row}.")
            raw_sha = str(raw["raw_sha256"]).strip()
            if not raw_sha:
                raise ValueError(f"Empty raw_sha256 for source_row {source_row}.")
            rows.append(
                {
                    "source_row": source_row,
                    "seriesuid": uid,
                    "subset": subset,
                    "label": label,
                    "raw_sha256": raw_sha,
                }
            )
    if not rows:
        raise ValueError(f"Manifest CSV contains no rows: {manifest_csv}")
    return rows


def make_outer_fold_records(
    records: list[dict[str, Any]],
    outer_fold: int,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition candidates by official outer subset and scan-grouped inner split.

    Guarantees:
    - Every candidate from the held-out official subset is in `test_records`.
    - Zero `seriesuid` overlap across train, val, and test.
    - All partitions contain both binary classes (fails visibly otherwise).
    """
    if not 0 <= outer_fold <= 9:
        raise ValueError("outer_fold must be an integer between 0 and 9.")
    target_subset = f"subset{outer_fold}"

    test_records = [r for r in records if r["subset"] == target_subset]
    dev_records = [r for r in records if r["subset"] != target_subset]
    if not test_records:
        raise ValueError(f"No candidates found for outer fold {target_subset}.")
    if not dev_records:
        raise ValueError(f"No development candidates remain outside {target_subset}.")

    dev_scans = [r["seriesuid"] for r in dev_records]
    train_scans, val_scans = split_scan_ids(
        dev_scans, val_fraction=val_fraction, seed=seed + outer_fold
    )
    train_records = [r for r in dev_records if r["seriesuid"] in train_scans]
    val_records = [r for r in dev_records if r["seriesuid"] in val_scans]

    # Explicit non-overlap check across all three partitions.
    t_ids = {r["seriesuid"] for r in train_records}
    v_ids = {r["seriesuid"] for r in val_records}
    e_ids = {r["seriesuid"] for r in test_records}
    if not (t_ids.isdisjoint(v_ids) and t_ids.isdisjoint(e_ids) and v_ids.isdisjoint(e_ids)):
        raise RuntimeError("CRITICAL: Scan leakage detected across train/val/test partitions.")

    for name, part in (("train", train_records), ("val", val_records), ("test", test_records)):
        labels = {r["label"] for r in part}
        if labels != {0, 1}:
            raise ValueError(
                f"Outer fold {outer_fold} {name} partition lacks both classes: {sorted(labels)}."
            )

    return train_records, val_records, test_records


def build_patch_cache_dataset(
    records: list[dict[str, Any]],
    cache_dir: Path,
    expected_shape: tuple[int, int, int, int] = (1, 64, 64, 64),
):
    """Build a PyTorch Dataset reading frozen `.npy` candidate patches from cache."""
    import torch
    from torch.utils.data import Dataset

    from .preprocessing import patch_cache_key

    root = Path(cache_dir).resolve()

    class CachedPatchDataset(Dataset):
        def __init__(self) -> None:
            self.records = records

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int):
            rec = self.records[index]
            key = patch_cache_key(rec["raw_sha256"], int(rec["source_row"]))
            path = root / key[:2] / f"{key}.npy"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing cached patch for source_row={rec['source_row']}: {path}"
                )
            array = np.load(path, allow_pickle=False)
            if array.shape != expected_shape:
                raise ValueError(
                    f"Patch {path} has shape {array.shape}; expected {expected_shape}."
                )
            if not np.isfinite(array).all():
                raise ValueError(f"Patch {path} contains non-finite values.")
            tensor = torch.from_numpy(array.astype(np.float32, copy=False))
            return tensor, int(rec["label"]), int(rec["source_row"]), rec["seriesuid"]

    return CachedPatchDataset()


def make_balanced_sampler(records: list[dict[str, Any]]):
    """Inverse-frequency WeightedRandomSampler for training partitions ONLY."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    counts = {0: 0, 1: 0}
    for rec in records:
        counts[int(rec["label"])] += 1
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError("Cannot build balanced sampler with a missing binary class.")
    weights = [1.0 / counts[int(rec["label"])] for rec in records]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(records),
        replacement=True,
    )
