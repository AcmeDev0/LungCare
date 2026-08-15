"""
LungCare Dataset Cleaning and Leakage Resolution

Purpose
-------
Detect and safely resolve dataset duplication and train/validation leakage.

The script:
    1. Scans train/validation images.
    2. Computes SHA-256 file hashes.
    3. Detects duplicate image contents.
    4. Detects cross-split leakage.
    5. Checks label consistency.
    6. Produces CSV reports.
    7. Optionally removes only safe validation duplicates.

IMPORTANT
---------
This script does NOT modify the dataset by default.

Use:
    python clean_dataset.py

to inspect the dataset.

Use:
    python clean_dataset.py --fix

to remove confirmed same-label validation duplicates.

Cross-class duplicates are NEVER automatically deleted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "models" / "metrics" / "dataset"

DEFAULT_MODALITY = "ct"

SPLITS = ["train", "val"]
CLASSES = ["benign", "malignant", "normal"]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# Hashing
# ============================================================

def calculate_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """
    Calculate SHA-256 hash of an image file.
    """

    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# Dataset scanning
# ============================================================

def scan_dataset(modality: str):
    """
    Scan train/validation directories.

    Returns:
        list of dictionaries describing every image.
    """

    dataset_root = DATA_ROOT / modality

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_root}"
        )

    records = []

    for split in SPLITS:

        split_dir = dataset_root / split

        if not split_dir.exists():
            logger.warning(
                "Missing split directory: %s",
                split_dir,
            )
            continue

        for class_name in CLASSES:

            class_dir = split_dir / class_name

            if not class_dir.exists():
                logger.warning(
                    "Missing class directory: %s",
                    class_dir,
                )
                continue

            for path in class_dir.rglob("*"):

                if not path.is_file():
                    continue

                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                try:
                    file_hash = calculate_sha256(path)

                    records.append(
                        {
                            "split": split,
                            "label": class_name,
                            "path": path,
                            "relative_path": path.relative_to(PROJECT_ROOT),
                            "filename": path.name,
                            "sha256": file_hash,
                            "size_bytes": path.stat().st_size,
                        }
                    )

                except Exception as exc:
                    logger.error(
                        "Could not process %s: %s",
                        path,
                        exc,
                    )

    return records


# ============================================================
# Group records by hash
# ============================================================

def group_by_hash(records):
    groups = defaultdict(list)

    for record in records:
        groups[record["sha256"]].append(record)

    return groups


# ============================================================
# Find duplicates
# ============================================================

def find_duplicates(records):

    groups = group_by_hash(records)

    duplicate_groups = {
        image_hash: items
        for image_hash, items in groups.items()
        if len(items) > 1
    }

    return duplicate_groups


# ============================================================
# Find train/validation leakage
# ============================================================

def find_cross_split_duplicates(records):

    groups = group_by_hash(records)

    leakage = []

    for image_hash, items in groups.items():

        train_items = [
            item for item in items
            if item["split"] == "train"
        ]

        val_items = [
            item for item in items
            if item["split"] == "val"
        ]

        if train_items and val_items:

            labels = {
                item["label"]
                for item in items
            }

            label_status = (
                "same_label"
                if len(labels) == 1
                else "CONFLICTING_LABELS"
            )

            leakage.append(
                {
                    "sha256": image_hash,
                    "label_status": label_status,
                    "labels": sorted(labels),
                    "train_items": train_items,
                    "val_items": val_items,
                }
            )

    return leakage


# ============================================================
# Report duplicate groups
# ============================================================

def write_duplicate_report(
    duplicate_groups,
    output_path: Path,
):

    rows = []

    for image_hash, items in duplicate_groups.items():

        labels = sorted(
            {
                item["label"]
                for item in items
            }
        )

        splits = sorted(
            {
                item["split"]
                for item in items
            }
        )

        if len(labels) == 1:
            label_status = "same_label"
        else:
            label_status = "CONFLICTING_LABELS"

        for item in items:

            rows.append(
                {
                    "sha256": image_hash,
                    "label_status": label_status,
                    "labels": "|".join(labels),
                    "splits": "|".join(splits),
                    "split": item["split"],
                    "label": item["label"],
                    "path": str(item["relative_path"]),
                    "filename": item["filename"],
                    "size_bytes": item["size_bytes"],
                }
            )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sha256",
                "label_status",
                "labels",
                "splits",
                "split",
                "label",
                "path",
                "filename",
                "size_bytes",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Write leakage report
# ============================================================

def write_leakage_report(
    leakage,
    output_path: Path,
):

    rows = []

    for group in leakage:

        for train_item in group["train_items"]:

            for val_item in group["val_items"]:

                rows.append(
                    {
                        "sha256": group["sha256"],
                        "label_status": group["label_status"],
                        "train_label": train_item["label"],
                        "train_path": str(
                            train_item["relative_path"]
                        ),
                        "val_label": val_item["label"],
                        "val_path": str(
                            val_item["relative_path"]
                        ),
                    }
                )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sha256",
                "label_status",
                "train_label",
                "train_path",
                "val_label",
                "val_path",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Backup
# ============================================================

def create_backup(dataset_root: Path) -> Path:

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_root = (
        PROJECT_ROOT
        / "dataset_backups"
        / f"{dataset_root.name}_{timestamp}"
    )

    logger.info(
        "Creating dataset backup..."
    )

    shutil.copytree(
        dataset_root,
        backup_root,
    )

    logger.info(
        "Backup created: %s",
        backup_root,
    )

    return backup_root


# ============================================================
# Remove safe leakage
# ============================================================

def remove_safe_leakage(
    leakage,
    dataset_root: Path,
):

    safe_groups = [
        group
        for group in leakage
        if group["label_status"] == "same_label"
    ]

    conflicting_groups = [
        group
        for group in leakage
        if group["label_status"] == "CONFLICTING_LABELS"
    ]

    logger.info(
        "Safe leakage groups: %d",
        len(safe_groups),
    )

    logger.info(
        "Conflicting-label groups: %d",
        len(conflicting_groups),
    )

    if conflicting_groups:

        logger.warning(
            "Conflicting-label duplicates will NOT be removed."
        )

    if not safe_groups:
        logger.info(
            "No safe leakage found to remove."
        )
        return 0

    backup_root = create_backup(dataset_root)

    logger.info(
        "Removing validation copies of safe duplicates..."
    )

    removed = 0

    for group in safe_groups:

        for val_item in group["val_items"]:

            val_path = val_item["path"]

            if not val_path.exists():
                continue

            logger.info(
                "REMOVE VAL: %s",
                val_item["relative_path"],
            )

            val_path.unlink()

            removed += 1

    logger.info(
        "Removed %d validation images.",
        removed,
    )

    logger.info(
        "Original dataset backed up at: %s",
        backup_root,
    )

    return removed


# ============================================================
# Main analysis
# ============================================================

def analyze(modality: str, fix: bool):

    dataset_root = DATA_ROOT / modality

    logger.info("=" * 70)
    logger.info("LUNGCARE DATASET CLEANING")
    logger.info("=" * 70)
    logger.info("Modality : %s", modality.upper())
    logger.info("Dataset  : %s", dataset_root)
    logger.info("")

    # --------------------------------------------------------
    # Scan
    # --------------------------------------------------------

    records = scan_dataset(modality)

    logger.info(
        "Images scanned: %d",
        len(records),
    )

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    logger.info("")
    logger.info("CLASS DISTRIBUTION")

    for split in SPLITS:

        logger.info("")
        logger.info(split.upper())

        for class_name in CLASSES:

            count = sum(
                1
                for item in records
                if item["split"] == split
                and item["label"] == class_name
            )

            logger.info(
                "  %-12s : %5d",
                class_name,
                count,
            )

    # --------------------------------------------------------
    # Duplicate detection
    # --------------------------------------------------------

    duplicate_groups = find_duplicates(records)

    duplicate_images = sum(
        len(items)
        for items in duplicate_groups.values()
    )

    logger.info("")
    logger.info(
        "Duplicate groups       : %d",
        len(duplicate_groups),
    )

    logger.info(
        "Images involved        : %d",
        duplicate_images,
    )

    # --------------------------------------------------------
    # Leakage
    # --------------------------------------------------------

    leakage = find_cross_split_duplicates(records)

    logger.info("")
    logger.info(
        "Cross-split duplicate groups: %d",
        len(leakage),
    )

    same_label = [
        item
        for item in leakage
        if item["label_status"] == "same_label"
    ]

    conflicting = [
        item
        for item in leakage
        if item["label_status"] == "CONFLICTING_LABELS"
    ]

    logger.info(
        "Same-label leakage          : %d",
        len(same_label),
    )

    logger.info(
        "Conflicting-label leakage   : %d",
        len(conflicting),
    )

    # --------------------------------------------------------
    # Reports
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    duplicate_report = (
        REPORT_DIR
        / f"duplicate_report_{modality}.csv"
    )

    leakage_report = (
        REPORT_DIR
        / f"leakage_report_{modality}.csv"
    )

    write_duplicate_report(
        duplicate_groups,
        duplicate_report,
    )

    write_leakage_report(
        leakage,
        leakage_report,
    )

    logger.info("")
    logger.info(
        "Duplicate report → %s",
        duplicate_report,
    )

    logger.info(
        "Leakage report   → %s",
        leakage_report,
    )

    # --------------------------------------------------------
    # Print leakage details
    # --------------------------------------------------------

    if leakage:

        logger.info("")
        logger.info("=" * 70)
        logger.info("CROSS-SPLIT LEAKAGE")
        logger.info("=" * 70)

        for index, group in enumerate(
            leakage,
            start=1,
        ):

            logger.info(
                "\n[%d] %s",
                index,
                group["label_status"],
            )

            logger.info(
                "Hash: %s",
                group["sha256"],
            )

            for item in group["train_items"]:

                logger.info(
                    "TRAIN [%s] %s",
                    item["label"],
                    item["relative_path"],
                )

            for item in group["val_items"]:

                logger.info(
                    "VAL   [%s] %s",
                    item["label"],
                    item["relative_path"],
                )

    # --------------------------------------------------------
    # Optional fix
    # --------------------------------------------------------

    if fix:

        logger.info("")
        logger.info("=" * 70)
        logger.info("APPLYING SAFE LEAKAGE FIX")
        logger.info("=" * 70)

        removed = remove_safe_leakage(
            leakage,
            dataset_root,
        )

        logger.info(
            "Images removed: %d",
            removed,
        )

    else:

        logger.info("")
        logger.info(
            "DRY RUN: No files were modified."
        )

        if same_label:

            logger.info(
                "Run with --fix to remove validation copies "
                "of same-label leakage."
            )

    logger.info("")
    logger.info("=" * 70)
    logger.info("CLEANING COMPLETE")
    logger.info("=" * 70)


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="LungCare dataset cleaning and leakage resolution."
    )

    parser.add_argument(
        "--modality",
        choices=["ct", "xray"],
        default=DEFAULT_MODALITY,
    )

    parser.add_argument(
        "--fix",
        action="store_true",
        help=(
            "Remove validation copies of confirmed "
            "same-label train/validation duplicates."
        ),
    )

    args = parser.parse_args()

    analyze(
        modality=args.modality,
        fix=args.fix,
    )


if __name__ == "__main__":
    main()