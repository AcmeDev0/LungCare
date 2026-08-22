from pathlib import Path
from collections import Counter
import hashlib
import json
import shutil
import csv

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = PROJECT_ROOT / "data_clean" / "ct"
OUTPUT_DIR = PROJECT_ROOT / "data_final" / "ct"

REPORT_DIR = PROJECT_ROOT / "models" / "metrics" / "dataset"
SUMMARY_FILE = REPORT_DIR / "final_split_summary_ct.json"
MANIFEST_FILE = REPORT_DIR / "final_split_manifest_ct.csv"

CLASSES = ["benign", "malignant", "normal"]

RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def sha256(path):
    hasher = hashlib.sha256()

    with open(path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)

    return hasher.hexdigest()


def collect_images():
    """
    Combine the existing deduplicated train + validation folders.
    """

    records = []

    for old_split in ["train", "val"]:
        for class_name in CLASSES:

            class_dir = SOURCE_DIR / old_split / class_name

            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Missing directory: {class_dir}"
                )

            for path in class_dir.iterdir():

                if (
                    path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS
                ):

                    records.append(
                        {
                            "path": path,
                            "class": class_name,
                            "original_split": old_split,
                        }
                    )

    return records


def check_duplicates(records):
    """
    Ensure no exact duplicate files remain before splitting.
    """

    hashes = {}

    for record in records:

        image_hash = sha256(record["path"])

        if image_hash in hashes:

            raise RuntimeError(
                "\nDuplicate detected before final split:\n"
                f"{hashes[image_hash]}\n"
                f"{record['path']}\n"
                "\nStop here and investigate."
            )

        hashes[image_hash] = record["path"]
        record["sha256"] = image_hash


def create_split(records):

    labels = [r["class"] for r in records]

    train_records, temp_records = train_test_split(
        records,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    temp_labels = [r["class"] for r in temp_records]

    relative_test_ratio = TEST_RATIO / (VAL_RATIO + TEST_RATIO)

    val_records, test_records = train_test_split(
        temp_records,
        test_size=relative_test_ratio,
        random_state=RANDOM_STATE,
        stratify=temp_labels,
    )

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }


def prepare_output():
    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"\n{OUTPUT_DIR} already exists.\n"
            "Delete it manually if you want to regenerate the split."
        )

    for split in ["train", "val", "test"]:
        for class_name in CLASSES:

            directory = OUTPUT_DIR / split / class_name
            directory.mkdir(parents=True, exist_ok=True)


def copy_files(splits):

    manifest = []

    for split_name, records in splits.items():

        for record in records:

            source = record["path"]

            destination = (
                OUTPUT_DIR
                / split_name
                / record["class"]
                / source.name
            )

            shutil.copy2(source, destination)

            manifest.append(
                {
                    "filename": source.name,
                    "class": record["class"],
                    "split": split_name,
                    "original_split": record["original_split"],
                    "sha256": record["sha256"],
                    "source_path": str(source),
                    "final_path": str(destination),
                }
            )

    return manifest


def verify_split(manifest):

    split_hashes = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    for row in manifest:
        split_hashes[row["split"]].add(row["sha256"])

    train_val = split_hashes["train"] & split_hashes["val"]
    train_test = split_hashes["train"] & split_hashes["test"]
    val_test = split_hashes["val"] & split_hashes["test"]

    if train_val or train_test or val_test:

        raise RuntimeError(
            "LEAKAGE DETECTED BETWEEN FINAL SPLITS"
        )

    return True


def count_classes(records):

    counts = Counter(r["class"] for r in records)

    return {
        class_name: counts.get(class_name, 0)
        for class_name in CLASSES
    }


def save_reports(splits, manifest):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "project": "LungCare",
        "modality": "CT",
        "random_state": RANDOM_STATE,
        "split_strategy": "stratified image-level split",
        "ratios": {
            "train": TRAIN_RATIO,
            "val": VAL_RATIO,
            "test": TEST_RATIO,
        },
        "total_images": sum(len(v) for v in splits.values()),
        "distribution": {
            split: {
                "total": len(records),
                "classes": count_classes(records),
            }
            for split, records in splits.items()
        },
        "exact_duplicate_leakage": False,
        "patient_level_split": False,
        "patient_level_note": (
            "Patient identifiers are not currently available. "
            "This is an image-level stratified split."
        ),
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(
        MANIFEST_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "class",
                "split",
                "original_split",
                "sha256",
                "source_path",
                "final_path",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest)

    return summary


def print_summary(summary):

    print("\n" + "=" * 65)
    print("FINAL LUNGCARE CT SPLIT")
    print("=" * 65)

    print(
        f"\nTotal unique images: "
        f"{summary['total_images']}"
    )

    for split in ["train", "val", "test"]:

        data = summary["distribution"][split]

        print(
            f"\n{split.upper()} "
            f"({data['total']} images)"
        )

        for class_name, count in data["classes"].items():

            print(
                f"  {class_name:<12}: {count}"
            )

    print("\nExact duplicate leakage: PASS (0)")
    print("Patient-level split: NOT VERIFIED")

    print(f"\nDataset → {OUTPUT_DIR}")
    print(f"Summary → {SUMMARY_FILE}")
    print(f"Manifest → {MANIFEST_FILE}")

    print("\nDATASET READY FOR TRAINING PIPELINE")
    print("=" * 65)


def main():

    print("=" * 65)
    print("LUNGCARE FINAL DATASET SPLITTER")
    print("=" * 65)

    print(f"\nSource : {SOURCE_DIR}")
    print(f"Output : {OUTPUT_DIR}")

    records = collect_images()

    print(
        f"\nUnique candidate images: {len(records)}"
    )

    print("\nChecking duplicates...")
    check_duplicates(records)

    print("Duplicate check: PASS")

    print("\nCreating stratified 70/15/15 split...")

    splits = create_split(records)

    prepare_output()

    print("Copying files...")
    manifest = copy_files(splits)

    print("Checking final split leakage...")
    verify_split(manifest)

    summary = save_reports(
        splits,
        manifest,
    )

    print_summary(summary)


if __name__ == "__main__":
    main()