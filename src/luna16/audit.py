"""Command-line entry point for the read-only LUNA16 metadata audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .metadata import (
    AuditError,
    inspect_dataset,
    write_audit_outputs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate candidates_V2.csv joins and LUNA16 MetaImage metadata. "
            "This command does not download data or read voxel arrays."
        )
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Directory containing official subset0 through subset9 folders.",
    )
    parser.add_argument(
        "--candidate-csv",
        required=True,
        type=Path,
        help="Path to the official candidates_V2.csv file.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New or empty output directory outside the dataset tree.",
    )
    args = parser.parse_args(argv)
    if args.candidate_csv.name != "candidates_V2.csv":
        parser.error("--candidate-csv must point to candidates_V2.csv.")

    try:
        candidates, scans, report = inspect_dataset(
            args.data_root, args.candidate_csv
        )
        write_audit_outputs(
            args.output_dir, candidates, scans, report, args.data_root
        )
    except AuditError as error:
        print(f"LUNA16 audit failed: {error}", file=sys.stderr)
        return 2

    print(
        f"Audit status: {report['status']}; "
        f"{report['candidate_rows']} candidates; "
        f"{report['scan_count']} scans; "
        f"{report['candidates_outside_volume_bounds']} candidates outside bounds."
    )
    print(f"Audit outputs: {args.output_dir.resolve()}")
    return 0 if report["status"] != "review_required" else 2


if __name__ == "__main__":
    raise SystemExit(main())
