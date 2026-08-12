"""
=============================================================================
Lung Cancer Detector — Data Preparation Script
=============================================================================

Purpose:
    Organise raw downloaded images into the train/val/class structure
    expected by scripts/train.py:

        data/<modality>/train/{normal,benign,malignant}/
        data/<modality>/val/{normal,benign,malignant}/

This script supports THREE common starting situations:

  1. "flat"   — One folder per class, all images mixed together.
                e.g. raw/normal/*.png, raw/malignant/*.png
                → Script will split into train/val automatically.

  2. "presplit" — Already split into train/val by the source dataset,
                but with different class folder names.
                e.g. raw/train/Normal/, raw/train/Adenocarcinoma/
                → Script remaps class names via a mapping dict.

  3. "csv"    — A CSV file with columns: filepath,label
                → Script reads labels from CSV and copies/splits accordingly.

-----------------------------------------------------------------------------
USAGE EXAMPLES
-----------------------------------------------------------------------------

# 1. Flat folders, auto-split 80/20, copy into data/xray/
python scripts/prepare_data.py \
    --mode flat \
    --source raw_data/chest_xray_kaggle \
    --modality xray \
    --val-split 0.2

# 2. Pre-split dataset with custom class name mapping
python scripts/prepare_data.py \
    --mode presplit \
    --source raw_data/IQ-OTHNCCD \
    --modality ct \
    --class-map "Normal cases=normal,Bengin cases=benign,Malignant cases=malignant"

# 3. CSV-labelled dataset
python scripts/prepare_data.py \
    --mode csv \
    --source raw_data/images \
    --csv raw_data/labels.csv \
    --modality ct \
    --val-split 0.2

-----------------------------------------------------------------------------
NOTES
-----------------------------------------------------------------------------
- Images are COPIED by default (originals untouched). Use --move to move
  instead (saves disk space for large datasets).
- A manifest CSV is written to data/<modality>/manifest.csv recording every
  source file → destination mapping, for full data lineage/audit purposes
  (see Project Charter, Section 9.2 — Data Governance).
- Supported image extensions: .png .jpg .jpeg .bmp .tif .tiff .dcm
=============================================================================
"""

import argparse
import csv
import logging
import random
import shutil
from pathlib import Path
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}
TARGET_CLASSES = ["normal", "benign", "malignant"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def validate_target_class(name: str) -> str:
    """Ensure a class name maps to one of the three target classes."""
    name_lower = name.strip().lower()
    if name_lower not in TARGET_CLASSES:
        raise ValueError(
            f"Invalid target class '{name}'. Must be one of: {TARGET_CLASSES}. "
            f"Use --class-map to remap source class names."
        )
    return name_lower


def parse_class_map(raw: str) -> dict:
    """
    Parse a class mapping string like:
        "Normal cases=normal,Bengin cases=benign,Malignant cases=malignant"
    into a dict: {"Normal cases": "normal", ...}
    """
    if not raw:
        return {}
    mapping = {}
    for pair in raw.split(","):
        src, tgt = pair.split("=")
        mapping[src.strip()] = validate_target_class(tgt)
    return mapping


def find_images(folder: Path) -> list[Path]:
    """Recursively find all valid image files in a folder."""
    return sorted([
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ])


def copy_or_move(src: Path, dst: Path, move: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))


def write_manifest(rows: list[dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source_path", "dest_path", "class", "split"])
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Manifest written → {out_path} ({len(rows)} entries)")


def split_files(files: list[Path], val_split: float, seed: int = 42) -> tuple[list[Path], list[Path]]:
    """Shuffle and split a list of files into (train, val)."""
    files = files.copy()
    random.Random(seed).shuffle(files)
    n_val = max(1, int(len(files) * val_split)) if len(files) > 1 else 0
    return files[n_val:], files[:n_val]


# ─────────────────────────────────────────────────────────────────────────────
# Mode 1: Flat — single folder per class, needs splitting
# ─────────────────────────────────────────────────────────────────────────────
def process_flat(source: Path, dest_root: Path, val_split: float, move: bool,
                  class_map: dict, seed: int) -> list[dict]:
    """
    Expects:
        source/<class_name>/*.{png,jpg,...}
    """
    manifest = []
    class_folders = [p for p in source.iterdir() if p.is_dir()]

    if not class_folders:
        raise ValueError(f"No class subfolders found in {source}")

    for class_folder in class_folders:
        src_class_name = class_folder.name
        target_class = class_map.get(src_class_name, src_class_name)
        target_class = validate_target_class(target_class)

        files = find_images(class_folder)
        if not files:
            logger.warning(f"No images found in {class_folder} — skipping")
            continue

        train_files, val_files = split_files(files, val_split, seed)
        logger.info(
            f"[{src_class_name} → {target_class}] "
            f"{len(files)} images → {len(train_files)} train / {len(val_files)} val"
        )

        for split_name, file_list in [("train", train_files), ("val", val_files)]:
            for f in file_list:
                dest = dest_root / split_name / target_class / f.name
                # Avoid filename collisions across different source class folders
                if dest.exists():
                    dest = dest.with_stem(f"{src_class_name}_{f.stem}")
                copy_or_move(f, dest, move)
                manifest.append({
                    "source_path": str(f),
                    "dest_path": str(dest),
                    "class": target_class,
                    "split": split_name,
                })

    return manifest


# ─────────────────────────────────────────────────────────────────────────────
# Mode 2: Pre-split — source already has train/ val/ (or test/) structure
# ─────────────────────────────────────────────────────────────────────────────
def process_presplit(source: Path, dest_root: Path, move: bool, class_map: dict) -> list[dict]:
    """
    Expects:
        source/train/<class_name>/*.{png,jpg,...}
        source/val/<class_name>/*.{png,jpg,...}   (or source/test/...)
    """
    manifest = []

    # Map common split-folder name variants → our target names
    split_aliases = {
        "train": "train", "training": "train",
        "val": "val", "valid": "val", "validation": "val", "test": "val",
    }

    found_splits = [
        p for p in source.iterdir()
        if p.is_dir() and p.name.lower() in split_aliases
    ]
    if not found_splits:
        raise ValueError(
            f"No train/val/test folders found in {source}. "
            f"Expected e.g. {source}/train/, {source}/val/"
        )

    for split_folder in found_splits:
        target_split = split_aliases[split_folder.name.lower()]
        class_folders = [p for p in split_folder.iterdir() if p.is_dir()]

        for class_folder in class_folders:
            src_class_name = class_folder.name
            target_class = class_map.get(src_class_name, src_class_name)
            try:
                target_class = validate_target_class(target_class)
            except ValueError as e:
                logger.warning(f"Skipping unmapped class '{src_class_name}': {e}")
                continue

            files = find_images(class_folder)
            logger.info(
                f"[{split_folder.name}/{src_class_name} → {target_split}/{target_class}] "
                f"{len(files)} images"
            )

            for f in files:
                dest = dest_root / target_split / target_class / f.name
                if dest.exists():
                    dest = dest.with_stem(f"{src_class_name}_{f.stem}")
                copy_or_move(f, dest, move)
                manifest.append({
                    "source_path": str(f),
                    "dest_path": str(dest),
                    "class": target_class,
                    "split": target_split,
                })

    return manifest


# ─────────────────────────────────────────────────────────────────────────────
# Mode 3: CSV — labels provided in a CSV file
# ─────────────────────────────────────────────────────────────────────────────
def process_csv(source: Path, csv_path: Path, dest_root: Path, val_split: float,
                 move: bool, class_map: dict, seed: int) -> list[dict]:
    """
    Expects a CSV with at least columns: filepath, label
    filepath is relative to `source`.
    """
    manifest = []
    by_class: dict[str, list[Path]] = defaultdict(list)

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "filepath" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(
                f"CSV must have 'filepath' and 'label' columns. Found: {reader.fieldnames}"
            )
        for row in reader:
            label = class_map.get(row["label"], row["label"])
            label = validate_target_class(label)
            filepath = source / row["filepath"]
            if not filepath.exists():
                logger.warning(f"File listed in CSV not found, skipping: {filepath}")
                continue
            by_class[label].append(filepath)

    for target_class, files in by_class.items():
        train_files, val_files = split_files(files, val_split, seed)
        logger.info(
            f"[{target_class}] {len(files)} images → "
            f"{len(train_files)} train / {len(val_files)} val"
        )
        for split_name, file_list in [("train", train_files), ("val", val_files)]:
            for f in file_list:
                dest = dest_root / split_name / target_class / f.name
                if dest.exists():
                    dest = dest.with_stem(f"{f.parent.name}_{f.stem}")
                copy_or_move(f, dest, move)
                manifest.append({
                    "source_path": str(f),
                    "dest_path": str(dest),
                    "class": target_class,
                    "split": split_name,
                })

    return manifest


# ─────────────────────────────────────────────────────────────────────────────
# Summary report
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(dest_root: Path):
    logger.info("\n" + "=" * 50)
    logger.info(f"  DATASET SUMMARY — {dest_root}")
    logger.info("=" * 50)
    total = 0
    for split in ["train", "val"]:
        split_dir = dest_root / split
        if not split_dir.exists():
            continue
        for cls in TARGET_CLASSES:
            cls_dir = split_dir / cls
            count = len(find_images(cls_dir)) if cls_dir.exists() else 0
            total += count
            logger.info(f"  {split:6s} / {cls:10s} : {count:5d} images")
    logger.info("-" * 50)
    logger.info(f"  TOTAL: {total} images")
    logger.info("=" * 50)

    # Warn on empty classes
    for split in ["train", "val"]:
        for cls in TARGET_CLASSES:
            cls_dir = dest_root / split / cls
            if not cls_dir.exists() or not find_images(cls_dir):
                logger.warning(
                    f"  '{split}/{cls}' is EMPTY. "
                    f"train.py's ImageFolder loader will fail on missing/empty class dirs."
                )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Organise raw lung imaging data into data/<modality>/train|val/{normal,benign,malignant}/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=["flat", "presplit", "csv"], required=True,
                         help="Layout of the source dataset")
    parser.add_argument("--source", required=True, type=Path,
                         help="Path to the raw downloaded dataset folder")
    parser.add_argument("--modality", choices=["ct", "xray"], required=True,
                         help="Target modality folder under data/")
    parser.add_argument("--dest", type=Path, default=Path("data"),
                         help="Root data directory (default: data/)")
    parser.add_argument("--csv", type=Path, default=None,
                         help="Path to CSV file (required for --mode csv)")
    parser.add_argument("--val-split", type=float, default=0.2,
                         help="Fraction of data to use for validation (flat/csv modes only)")
    parser.add_argument("--class-map", type=str, default="",
                         help='Map source class names to {normal,benign,malignant}, '
                              'e.g. "Normal cases=normal,Bengin cases=benign,Malignant cases=malignant"')
    parser.add_argument("--move", action="store_true",
                         help="Move files instead of copying (saves disk space)")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed for train/val split reproducibility")

    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(f"Source directory not found: {args.source}")

    dest_root = args.dest / args.modality
    class_map = parse_class_map(args.class_map)

    logger.info(f"Mode: {args.mode} | Source: {args.source} | Dest: {dest_root}")
    if class_map:
        logger.info(f"Class mapping: {class_map}")
    if args.move:
        logger.warning("--move enabled: source files will be MOVED, not copied.")

    if args.mode == "flat":
        manifest = process_flat(args.source, dest_root, args.val_split, args.move, class_map, args.seed)
    elif args.mode == "presplit":
        manifest = process_presplit(args.source, dest_root, args.move, class_map)
    elif args.mode == "csv":
        if not args.csv:
            parser.error("--csv is required when --mode csv")
        manifest = process_csv(args.source, args.csv, dest_root, args.val_split, args.move, class_map, args.seed)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    write_manifest(manifest, dest_root / "manifest.csv")
    print_summary(dest_root)

    logger.info(
        "\nNext step: run a smoke test —\n"
        f"  python scripts/train.py --modality {args.modality}\n"
    )


if __name__ == "__main__":
    main()
