from pathlib import Path
import json
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = PROJECT_ROOT / "data" / "ct"
OUTPUT_DIR = PROJECT_ROOT / "data_clean" / "ct"
VERIFICATION_FILE = (
    PROJECT_ROOT
    / "models"
    / "metrics"
    / "dataset"
    / "dataset_verification_ct.json"
)


def load_duplicate_pairs():
    with open(VERIFICATION_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    duplicates = data.get("duplicates", {}).get("duplicate_pixel_content", {})

    pairs = []
    for paths in duplicates.values():
        if len(paths) >= 2:
            pairs.append([Path(p) for p in paths])

    return pairs


def copy_dataset():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists.\n"
            "Delete it manually if you want to regenerate the clean dataset."
        )

    shutil.copytree(SOURCE_DIR, OUTPUT_DIR)


def remove_duplicates(pairs):
    removed = []

    for pair in pairs:
        # Keep the first image.
        keep = pair[0]

        for duplicate in pair[1:]:
            try:
                relative_path = duplicate.relative_to(SOURCE_DIR)
            except ValueError:
                print(f"WARNING: Could not map path: {duplicate}")
                continue

            target = OUTPUT_DIR / relative_path

            if target.exists():
                target.unlink()

                removed.append(
                    {
                        "kept": str(keep),
                        "removed": str(duplicate),
                    }
                )

    return removed


def main():
    print("=" * 60)
    print("LungCare CT Duplicate Removal")
    print("=" * 60)

    print(f"\nSource: {SOURCE_DIR}")
    print(f"Output: {OUTPUT_DIR}")

    pairs = load_duplicate_pairs()

    print(f"\nDuplicate pairs detected: {len(pairs)}")

    copy_dataset()

    removed = remove_duplicates(pairs)

    print(f"Files removed: {len(removed)}")
    print(f"Clean dataset: {OUTPUT_DIR}")

    # Save an audit log.
    audit_dir = PROJECT_ROOT / "models" / "metrics" / "dataset"
    audit_dir.mkdir(parents=True, exist_ok=True)

    audit_file = audit_dir / "ct_duplicate_removal.json"

    audit = {
        "source": str(SOURCE_DIR),
        "output": str(OUTPUT_DIR),
        "duplicate_pairs_detected": len(pairs),
        "files_removed": len(removed),
        "removed_files": removed,
    }

    with open(audit_file, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"Audit log: {audit_file}")
    print("\nDone.")


if __name__ == "__main__":
    main()