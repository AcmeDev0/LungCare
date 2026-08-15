"""
LungCare — Dataset Verification

Purpose
-------
Perform structural and integrity checks before model training/evaluation.

Checks
------
1. Dataset directory structure
2. Expected class mapping
3. Class distribution
4. Image readability
5. Image dimensions
6. Image channels
7. Duplicate filenames
8. Exact duplicate image content
9. Train/validation overlap
10. Image statistics
11. Dataset imbalance
12. Generates a machine-readable JSON report

Expected structure
------------------

data/
└── ct/
    ├── train/
    │   ├── benign/
    │   ├── malignant/
    │   └── normal/
    │
    └── val/
        ├── benign/
        ├── malignant/
        └── normal/

The same structure applies to xray/.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DATA_DIR,
    DATASET_REPORT_DIR,
    IMAGE_SIZE,
    get_modality_dir,
)

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger("lungcare.dataset")


# =============================================================================
# IMAGE CONFIGURATION
# =============================================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# =============================================================================
# HELPERS
# =============================================================================


def find_images(directory: Path):
    """
    Recursively find supported image files.
    """

    if not directory.exists():
        return []

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """
    SHA-256 hash of a file.
    """

    sha = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()


def pixel_hash(path: Path) -> str:
    """
    Hash decoded pixel content.

    This catches duplicate images even when their file encoding
    differs.
    """

    with Image.open(path) as image:
        image = image.convert("RGB")

        array = np.asarray(image)

        return hashlib.sha256(array.tobytes()).hexdigest()


def inspect_image(path: Path):
    """
    Read basic image properties.
    """

    with Image.open(path) as image:
        image.verify()

    with Image.open(path) as image:
        rgb = image.convert("RGB")

        array = np.asarray(rgb, dtype=np.float32)

        return {
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "channels": len(image.getbands()),
            "mean": float(array.mean()),
            "std": float(array.std()),
            "min": float(array.min()),
            "max": float(array.max()),
        }


# =============================================================================
# STRUCTURE CHECK
# =============================================================================


def verify_structure(modality_dir: Path):
    """
    Verify the expected ImageFolder structure.
    """

    result = {
        "valid": True,
        "missing_directories": [],
        "unexpected_class_directories": [],
    }

    for split in ("train", "val"):

        split_dir = modality_dir / split

        if not split_dir.exists():
            result["valid"] = False
            result["missing_directories"].append(str(split_dir))
            continue

        actual_classes = sorted(
            path.name for path in split_dir.iterdir() if path.is_dir()
        )

        expected_classes = sorted(CLASS_NAMES)

        unexpected = sorted(set(actual_classes) - set(expected_classes))

        missing = sorted(set(expected_classes) - set(actual_classes))

        for cls in missing:
            result["valid"] = False
            result["missing_directories"].append(str(split_dir / cls))

        result["unexpected_class_directories"].extend(
            [str(split_dir / cls) for cls in unexpected]
        )

    if result["unexpected_class_directories"]:
        result["valid"] = False

    return result


# =============================================================================
# CLASS DISTRIBUTION
# =============================================================================


def analyze_distribution(modality_dir: Path):
    """
    Count images in every split/class.
    """

    distribution = {}

    for split in ("train", "val"):

        distribution[split] = {}

        for class_name in CLASS_NAMES:

            class_dir = modality_dir / split / class_name

            images = find_images(class_dir)

            distribution[split][class_name] = len(images)

    return distribution


# =============================================================================
# IMAGE INTEGRITY
# =============================================================================


def analyze_images(modality_dir: Path):
    """
    Inspect every image for corruption and collect statistics.
    """

    report = {
        "total_images": 0,
        "corrupted_images": [],
        "images_by_mode": Counter(),
        "images_by_size": Counter(),
        "channel_counts": Counter(),
        "statistics": {},
    }

    all_images = []

    for split in ("train", "val"):

        for class_name in CLASS_NAMES:

            class_dir = modality_dir / split / class_name

            images = find_images(class_dir)

            for image_path in images:

                all_images.append(
                    {
                        "path": image_path,
                        "split": split,
                        "class": class_name,
                    }
                )

                report["total_images"] += 1

                try:
                    info = inspect_image(image_path)

                    report["images_by_mode"][info["mode"]] += 1

                    report["images_by_size"][f"{info['width']}x{info['height']}"] += 1

                    report["channel_counts"][str(info["channels"])] += 1

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError,
                ) as exc:

                    logger.warning(
                        f"Corrupted/unreadable image: " f"{image_path} — {exc}"
                    )

                    report["corrupted_images"].append(
                        {
                            "path": str(image_path),
                            "error": str(exc),
                        }
                    )

    report["images_by_mode"] = dict(report["images_by_mode"])

    report["images_by_size"] = dict(report["images_by_size"])

    report["channel_counts"] = dict(report["channel_counts"])

    return report, all_images


# =============================================================================
# DUPLICATE ANALYSIS
# =============================================================================


def analyze_duplicates(records):
    """
    Detect duplicate filenames and duplicate image content.
    """

    filename_map = defaultdict(list)

    file_hash_map = defaultdict(list)

    pixel_hash_map = defaultdict(list)

    for record in records:

        path = record["path"]

        filename_map[path.name].append(str(path))

        try:
            fhash = file_hash(path)

            file_hash_map[fhash].append(str(path))

            phash = pixel_hash(path)

            pixel_hash_map[phash].append(str(path))

        except Exception as exc:

            logger.warning(f"Could not hash {path}: {exc}")

    duplicate_filenames = {
        name: paths for name, paths in filename_map.items() if len(paths) > 1
    }

    duplicate_files = {
        digest: paths for digest, paths in file_hash_map.items() if len(paths) > 1
    }

    duplicate_pixels = {
        digest: paths for digest, paths in pixel_hash_map.items() if len(paths) > 1
    }

    return {
        "duplicate_filenames": duplicate_filenames,
        "duplicate_file_content": duplicate_files,
        "duplicate_pixel_content": duplicate_pixels,
    }


# =============================================================================
# TRAIN/VALIDATION LEAKAGE
# =============================================================================


def analyze_split_leakage(records):
    """
    Detect exact image duplication across train and validation.
    """

    hashes = defaultdict(list)

    for record in records:

        try:
            digest = pixel_hash(record["path"])

            hashes[digest].append(
                {
                    "path": str(record["path"]),
                    "split": record["split"],
                    "class": record["class"],
                }
            )

        except Exception:
            continue

    leakage = {}

    for digest, entries in hashes.items():

        splits = {entry["split"] for entry in entries}

        if len(splits) > 1:

            leakage[digest] = entries

    return leakage


# =============================================================================
# IMAGE STATISTICS
# =============================================================================


def analyze_statistics(records):
    """
    Compute global and class-specific image statistics.
    """

    global_values = []

    class_values = defaultdict(list)

    for record in records:

        try:
            info = inspect_image(record["path"])

            global_values.append(info["mean"])

            class_values[record["class"]].append(info["mean"])

        except Exception:
            continue

    result = {
        "global_mean_intensity": None,
        "global_std_intensity": None,
        "class_mean_intensity": {},
    }

    if global_values:

        result["global_mean_intensity"] = float(np.mean(global_values))

        result["global_std_intensity"] = float(np.std(global_values))

    for class_name, values in class_values.items():

        result["class_mean_intensity"][class_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return result


# =============================================================================
# IMBALANCE ANALYSIS
# =============================================================================


def analyze_imbalance(distribution):
    """
    Calculate imbalance ratios.
    """

    result = {}

    for split, counts in distribution.items():

        values = list(counts.values())

        if not values:
            continue

        maximum = max(values)
        minimum = min(values)

        result[split] = {
            "max_class": max(
                counts,
                key=counts.get,
            ),
            "min_class": min(
                counts,
                key=counts.get,
            ),
            "max_count": maximum,
            "min_count": minimum,
            "imbalance_ratio": (float(maximum / minimum) if minimum > 0 else None),
        }

    return result


# =============================================================================
# IMAGE SIZE ANALYSIS
# =============================================================================


def analyze_dimensions(records):
    """
    Analyze original image dimensions.
    """

    widths = []
    heights = []

    for record in records:

        try:

            with Image.open(record["path"]) as image:

                widths.append(image.width)
                heights.append(image.height)

        except Exception:
            continue

    if not widths:
        return {}

    return {
        "width": {
            "min": int(min(widths)),
            "max": int(max(widths)),
            "mean": float(np.mean(widths)),
        },
        "height": {
            "min": int(min(heights)),
            "max": int(max(heights)),
            "mean": float(np.mean(heights)),
        },
        "target_training_size": [
            IMAGE_SIZE,
            IMAGE_SIZE,
        ],
    }


# =============================================================================
# REPORT
# =============================================================================


def build_report(modality: str):

    modality_dir = get_modality_dir(modality)

    logger.info("=" * 70)
    logger.info("LUNGCARE DATASET VERIFICATION")
    logger.info("=" * 70)

    logger.info(f"Modality : {modality.upper()}")
    logger.info(f"Dataset  : {modality_dir}")

    # -------------------------------------------------------------------------
    # Structure
    # -------------------------------------------------------------------------

    logger.info("\n[1/8] Checking directory structure...")

    structure = verify_structure(modality_dir)

    if structure["valid"]:
        logger.info("✓ Directory structure valid")
    else:
        logger.error("✗ Directory structure problems detected")

    # -------------------------------------------------------------------------
    # Distribution
    # -------------------------------------------------------------------------

    logger.info("\n[2/8] Checking class distribution...")

    distribution = analyze_distribution(modality_dir)

    for split, counts in distribution.items():

        logger.info(f"\n{split.upper()}")

        for class_name in CLASS_NAMES:

            logger.info(f"  {class_name:<12}: " f"{counts[class_name]:>6,}")

    # -------------------------------------------------------------------------
    # Image integrity
    # -------------------------------------------------------------------------

    logger.info("\n[3/8] Checking image integrity...")

    integrity, records = analyze_images(modality_dir)

    logger.info(f"Images scanned : {integrity['total_images']:,}")

    logger.info(f"Corrupted      : " f"{len(integrity['corrupted_images'])}")

    # -------------------------------------------------------------------------
    # Duplicates
    # -------------------------------------------------------------------------

    logger.info("\n[4/8] Checking duplicates...")

    duplicates = analyze_duplicates(records)

    logger.info(
        f"Duplicate filenames     : " f"{len(duplicates['duplicate_filenames'])}"
    )

    logger.info(
        f"Duplicate file content  : " f"{len(duplicates['duplicate_file_content'])}"
    )

    logger.info(
        f"Duplicate pixel content : " f"{len(duplicates['duplicate_pixel_content'])}"
    )

    # -------------------------------------------------------------------------
    # Leakage
    # -------------------------------------------------------------------------

    logger.info("\n[5/8] Checking train/validation leakage...")

    leakage = analyze_split_leakage(records)

    logger.info(f"Cross-split duplicates : {len(leakage)}")

    # -------------------------------------------------------------------------
    # Statistics
    # -------------------------------------------------------------------------

    logger.info("\n[6/8] Computing image statistics...")

    statistics = analyze_statistics(records)

    logger.info(
        f"Global mean intensity : " f"{statistics.get('global_mean_intensity')}"
    )

    logger.info(f"Global std intensity  : " f"{statistics.get('global_std_intensity')}")

    # -------------------------------------------------------------------------
    # Dimensions
    # -------------------------------------------------------------------------

    logger.info("\n[7/8] Checking image dimensions...")

    dimensions = analyze_dimensions(records)

    logger.info(f"Width  : {dimensions.get('width')}")

    logger.info(f"Height : {dimensions.get('height')}")

    # -------------------------------------------------------------------------
    # Imbalance
    # -------------------------------------------------------------------------

    logger.info("\n[8/8] Calculating class imbalance...")

    imbalance = analyze_imbalance(distribution)

    for split, result in imbalance.items():

        logger.info(
            f"{split.upper()} imbalance ratio: " f"{result['imbalance_ratio']:.2f}"
        )

    # -------------------------------------------------------------------------
    # Final report
    # -------------------------------------------------------------------------

    report = {
        "project": "LungCare",
        "modality": modality,
        "dataset_path": str(modality_dir),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": {key: int(value) for key, value in CLASS_TO_IDX.items()},
        "num_classes": len(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "structure": structure,
        "distribution": distribution,
        "integrity": integrity,
        "duplicates": duplicates,
        "train_validation_leakage": leakage,
        "statistics": statistics,
        "dimensions": dimensions,
        "imbalance": imbalance,
    }

    return report


# =============================================================================
# SAVE REPORT
# =============================================================================


def save_report(report, modality):

    DATASET_REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = DATASET_REPORT_DIR / f"dataset_verification_{modality}.json"

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    logger.info(f"\nReport saved → {output_path}")

    return output_path


# =============================================================================
# FINAL STATUS
# =============================================================================


def print_final_status(report):

    print("\n")
    print("=" * 70)
    print("LUNGCARE DATASET VERIFICATION — FINAL STATUS")
    print("=" * 70)

    structure_ok = report["structure"]["valid"]

    corrupted = len(report["integrity"]["corrupted_images"])

    leakage = len(report["train_validation_leakage"])

    duplicate_pixels = len(report["duplicates"]["duplicate_pixel_content"])

    print(f"Directory structure : " f"{'PASS' if structure_ok else 'FAIL'}")

    print(
        f"Corrupted images    : "
        f"{'PASS' if corrupted == 0 else f'FAIL ({corrupted})'}"
    )

    print(
        f"Train/val leakage   : " f"{'PASS' if leakage == 0 else f'FAIL ({leakage})'}"
    )

    print(
        f"Duplicate pixels    : "
        f"{'PASS' if duplicate_pixels == 0 else f'WARNING ({duplicate_pixels})'}"
    )

    print("=" * 70)

    if structure_ok and corrupted == 0 and leakage == 0:
        print("DATASET STATUS: READY FOR MODEL ANALYSIS")
    else:
        print("DATASET STATUS: REVIEW REQUIRED")

    print("=" * 70)


# =============================================================================
# CLI
# =============================================================================


def main():

    parser = argparse.ArgumentParser(
        description="Verify LungCare CT/X-ray dataset integrity."
    )

    parser.add_argument(
        "--modality",
        choices=["ct", "xray"],
        default="ct",
        help="Dataset modality to verify.",
    )

    args = parser.parse_args()

    report = build_report(modality=args.modality)

    save_report(report, args.modality)

    print_final_status(report)


if __name__ == "__main__":
    main()
