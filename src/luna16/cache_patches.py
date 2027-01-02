"""Resumable physical-coordinate 3D patch cache builder (Decision 005).

Reads verified LUNA16 `.mhd`/`.raw` volumes and `candidates_V2.csv`, writes
frozen `(1, 64, 64, 64)` float32 `.npy` patches keyed by `patch_cache_key()`,
and emits the `cache_manifest.csv` consumed by `python -m luna16.train`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from .metadata import _read_mhd, discover_scans, read_candidates
from .preprocessing import FROZEN_SPEC, extract_candidate_patch, patch_cache_key


def _discover_selected_scans(data_root: Path, allowed_subsets: set[str]):
    """Read only the explicitly requested subset folders (for low-disk streaming)."""
    root = data_root.resolve()
    scans = {}
    for subset in sorted(allowed_subsets):
        subset_path = root / subset
        if not subset_path.is_dir():
            raise FileNotFoundError(f"Requested subset directory not found: {subset_path}")
        headers = sorted(
            (p for p in subset_path.iterdir() if p.suffix.lower() == ".mhd"),
            key=lambda p: p.name.casefold(),
        )
        if not headers:
            raise FileNotFoundError(f"No MetaImage headers found in {subset_path}")
        for header in headers:
            scan = _read_mhd(header, root)
            if scan.seriesuid in scans:
                raise ValueError(f"Scan {scan.seriesuid!r} appears in multiple subsets.")
            scans[scan.seriesuid] = scan
    return scans


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_subsets(value: str | None) -> set[str] | None:
    if not value:
        return None
    subsets = set()
    for token in value.split(","):
        t = token.strip()
        if not t:
            continue
        if t.isdigit() and 0 <= int(t) <= 9:
            subsets.add(f"subset{int(t)}")
        elif t.startswith("subset") and t[6:].isdigit() and 0 <= int(t[6:]) <= 9:
            subsets.add(t)
        else:
            raise ValueError(f"Invalid subset specifier: {token!r}")
    return subsets


def main(argv: list[str] | None = None) -> int:
    import numpy as np
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)

    parser = argparse.ArgumentParser(
        description="Build a resumable LUNA16 3D patch cache using frozen Decision 005 spec."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument(
        "--subsets",
        type=str,
        default=None,
        help="Optional comma-separated subset filter (e.g. '0,1,2') for smoke tests.",
    )
    parser.add_argument(
        "--max-negatives-per-scan",
        type=int,
        default=None,
        help=(
            "Optional deterministic cap on negative candidates per scan for compute-limited "
            "development runs. Do NOT use when reporting full unbiased evaluation."
        ),
    )
    parser.add_argument(
        "--allow-partial-subsets",
        action="store_true",
        help=(
            "Permit running when only the subsets listed in --subsets exist on disk "
            "(useful for low-disk streaming: cache one subset, delete raw volume, repeat)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true", help="Explicit sampled engineering pilot only.")
    args = parser.parse_args(argv)

    if args.max_negatives_per_scan is not None and (not args.pilot or args.max_negatives_per_scan < 1):
        parser.error("Global negative capping requires explicit --pilot and a positive cap.")
    if args.candidate_csv.name != "candidates_V2.csv":
        parser.error("--candidate-csv must point to candidates_V2.csv.")

    allowed_subsets = _parse_subsets(args.subsets)
    if args.allow_partial_subsets and not allowed_subsets:
        parser.error("--allow-partial-subsets requires --subsets (e.g. --subsets 0).")
    rows, csv_sha = read_candidates(args.candidate_csv)
    scans = (
        _discover_selected_scans(args.data_root, allowed_subsets)
        if args.allow_partial_subsets and allowed_subsets is not None
        else discover_scans(args.data_root)
    )

    by_scan: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        uid = row["seriesuid"].strip()
        if uid not in scans:
            if args.allow_partial_subsets:
                continue
            raise ValueError(f"Candidate row {row['_source_row']} references unknown scan {uid!r}.")
        scan = scans[uid]
        if allowed_subsets is not None and scan.subset not in allowed_subsets:
            continue
        by_scan[uid].append(row)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    reused = 0
    manifest_rows: list[dict] = []
    start = time.perf_counter()

    scan_uids = sorted(by_scan.keys())
    for idx, uid in enumerate(scan_uids, start=1):
        scan = scans[uid]
        mhd_path = args.data_root / scan.mhd_relative_path
        raw_path = args.data_root / scan.raw_relative_path
        raw_sha = _sha256_file(raw_path)

        scan_rows = by_scan[uid]
        if args.max_negatives_per_scan is not None:
            positives = [r for r in scan_rows if int(r["class"]) == 1]
            negatives = [r for r in scan_rows if int(r["class"]) == 0]
            negatives.sort(
                key=lambda r: hashlib.sha256(
                    f"{args.seed}|{uid}|{r['_source_row']}".encode("utf-8")
                ).hexdigest()
            )
            scan_rows = positives + negatives[: args.max_negatives_per_scan]

        image = None
        for row in scan_rows:
            source_row = int(row["_source_row"])
            label = int(row["class"])
            key = patch_cache_key(raw_sha, source_row, spec=FROZEN_SPEC,
                                  source_identity=f"{csv_sha}|{scan.mhd_sha256}|{uid}|{row['coordX']}|{row['coordY']}|{row['coordZ']}")
            dest = args.cache_dir / key[:2] / f"{key}.npy"
            if dest.is_file():
                existing = np.load(dest, allow_pickle=False, mmap_mode="r")
                if existing.shape != (1, 64, 64, 64) or existing.dtype != np.float32 or not np.isfinite(existing).all():
                    raise ValueError(f"Invalid cached patch: {dest}")
                reused += 1
            else:
                if image is None:
                    image = sitk.ReadImage(str(mhd_path))
                center = (float(row["coordX"]), float(row["coordY"]), float(row["coordZ"]))
                tensor, _ = extract_candidate_patch(image, center, spec=FROZEN_SPEC)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".tmp.npy")
                np.save(tmp, tensor, allow_pickle=False)
                tmp.replace(dest)
                written += 1

            manifest_rows.append(
                {
                    "source_row": source_row,
                    "seriesuid": uid,
                    "subset": scan.subset,
                    "class": label,
                    "raw_sha256": raw_sha,
                    "cache_key": key,
                    "preprocessing_version": FROZEN_SPEC.version,
                }
            )
        if image is not None:
            del image
        if idx % 10 == 0 or idx == len(scan_uids):
            print(
                f"[{idx}/{len(scan_uids)}] scans | written={written} reused={reused}",
                flush=True,
            )

    temp_manifest = args.manifest_out.with_suffix(".tmp.csv")
    with temp_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_row",
                "seriesuid",
                "subset",
                "class",
                "raw_sha256",
                "cache_key",
                "preprocessing_version",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    temp_manifest.replace(args.manifest_out)
    summary = {
        "pilot": args.pilot,
        "subsets": sorted({r["subset"] for r in manifest_rows}),
        "manifest_sha256": _sha256_file(args.manifest_out),
        "candidate_count": len(rows),
        "candidate_csv_sha256": csv_sha,
        "preprocessing_version": FROZEN_SPEC.version,
        "preprocessing_spec_sha256": FROZEN_SPEC.digest,
        "scans_processed": len(scan_uids),
        "manifest_rows": len(manifest_rows),
        "patches_written": written,
        "patches_reused": reused,
        "max_negatives_per_scan": args.max_negatives_per_scan,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    summary_path = args.manifest_out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Cache complete. Manifest: {args.manifest_out} | Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
