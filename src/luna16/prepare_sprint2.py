"""Single Colab entry point: verify, extract, cache one official subset at a time.

All raw CTs and generated patches stay in the runtime workspace, not GitHub.
Existing Drive archives are read only. Sampled engineering runs are explicitly
marked pilot, never presented as a full LUNA16 benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from .metadata import read_candidates

# Official Zenodo v3 release files; checksum verification precedes extraction.
RECORDS = {
    "candidates_V2.zip": (3723295, "2d9c19aa140e6c6705bb81ee26742022"),
    "subset0.zip": (3723295, "1065b0f42b8c25cf29260fd924a3c3a2"),
    "subset1.zip": (3723295, "2eda28bb123543074f5cd849499b87ff"),
    "subset2.zip": (3723295, "685b484b085bcdb81c525f3b1bf97c51"),
    "subset3.zip": (3723295, "54707e9e8954af29326eed60f38ea321"),
    "subset4.zip": (3723295, "98225ccb1a41fc434631f63f4284796a"),
    "subset5.zip": (3723295, "395ec714c4123cf213fb7b08f05ee9cc"),
    "subset6.zip": (3723295, "d162df1444a6f2674ab8273c7f9e1520"),
    "subset7.zip": (4121926, "e99b8921990d1414bb5e92130371e8a3"),
    "subset8.zip": (4121926, "38260ca9a8741888997bcebedfabc3f1"),
    "subset9.zip": (4121926, "e55c473bbeebd712eb2224a58998be8e"),
}


def digest(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_archive(name: str, existing_dir: Path, download_dir: Path) -> Path:
    record, expected = RECORDS[name]
    existing = existing_dir / name
    if existing.is_file():
        if digest(existing, "md5") != expected:
            raise ValueError(f"Existing archive checksum mismatch: {existing}; left untouched.")
        print(f"Verified existing {name}", flush=True)
        return existing
    download_dir.mkdir(parents=True, exist_ok=True)
    local = download_dir / name
    if local.is_file():
        if digest(local, "md5") == expected:
            return local
        raise ValueError(f"Runtime archive checksum mismatch: {local}; remove it to retry.")
    staging = local.with_suffix(".zip.part")
    url = f"https://zenodo.org/records/{record}/files/{name}?download=1"
    print(f"Downloading {name} from official Zenodo record {record}...", flush=True)
    # Resume only when server confirms the exact byte range.
    start = staging.stat().st_size if staging.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with urllib.request.urlopen(request, timeout=120) as response:
        resumed = start and response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {start}-")
        if response.status == 206 and not resumed:
            raise RuntimeError("Server returned an unexpected partial content range.")
        length = response.headers.get("Content-Length")
        if length and int(length) + 512 * 1024**2 > shutil.disk_usage(download_dir).free:
            raise RuntimeError("Insufficient runtime disk for archive download.")
        with staging.open("ab" if resumed else "wb") as out:
            shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
    if digest(staging, "md5") != expected:
        raise ValueError(f"Downloaded {name} failed MD5 verification; inspect or remove partial archive.")
    staging.replace(local)
    print(f"Verified {name}", flush=True)
    return local


def extract_archive(archive: Path, root: Path, *, subset: int | None = None) -> None:
    """Validate paths and capacity; accept archives with nested directories."""
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = []
        for info in zf.infolist():
            path = Path(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Unsafe archive member: {info.filename}")
            if info.is_dir():
                continue
            if subset is None:
                if path.name != "candidates_V2.csv":
                    continue
                dest = root / path.name
            else:
                if path.suffix.lower() not in {".mhd", ".raw"}:
                    continue
                dest = root / f"subset{subset}" / path.name
            members.append((info, dest))
        targets = [dest for _, dest in members]
        if len(targets) != len(set(targets)) or not members:
            raise ValueError("Archive members missing or ambiguous.")
        if sum(info.file_size for info, _ in members) + 512 * 1024**2 > shutil.disk_usage(root).free:
            raise RuntimeError("Not enough runtime disk for verified extraction; free space or use pilot.")
        for info, dest in members:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as inp, dest.open("wb") as out:
                shutil.copyfileobj(inp, out, length=8 * 1024 * 1024)


def merge_manifests(paths: list[Path], out: Path, *, candidate_sha: str, candidate_count: int,
                    pilot: bool, cap: int | None) -> dict:
    rows = []
    seen = set()
    scans: dict[str, str] = {}
    fields = None
    for path in paths:
        summary = json.loads(path.with_suffix(".summary.json").read_text())
        if summary["candidate_csv_sha256"] != candidate_sha or summary["pilot"] != pilot or summary["max_negatives_per_scan"] != cap:
            raise ValueError("Subset manifest provenance mismatch.")
        if digest(path) != summary["manifest_sha256"]:
            raise ValueError("Subset manifest checksum mismatch.")
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if fields is None:
                fields = reader.fieldnames
            if reader.fieldnames != fields:
                raise ValueError("Inconsistent manifest columns.")
            current = list(reader)
        if len(current) != summary["manifest_rows"]:
            raise ValueError("Subset manifest count mismatch.")
        for row in current:
            source_row, uid, subset = row["source_row"], row["seriesuid"], row["subset"]
            if source_row in seen or (uid in scans and scans[uid] != subset):
                raise ValueError("Duplicate candidate or cross-subset scan.")
            seen.add(source_row)
            scans[uid] = subset
            rows.append(row)
    subsets = sorted(set(scans.values()))
    if not pilot and (len(rows) != candidate_count or subsets != [f"subset{i}" for i in range(10)]):
        raise ValueError("Full-study manifest is missing candidates or official subsets.")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.csv")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)
    summary = {
        "pilot": pilot, "subsets": subsets, "scan_count": len(scans),
        "manifest_rows": len(rows), "candidate_count": candidate_count,
        "positive_count": sum(int(row["class"]) for row in rows),
        "max_negatives_per_scan": cap, "candidate_csv_sha256": candidate_sha,
        "manifest_sha256": digest(out),
        "note": "Sampled pilot; no full benchmark claims." if pilot else "Complete unfiltered candidate collection.",
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-archives", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--subsets", default="0,1")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--max-negatives-per-scan", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    subsets = sorted({int(x) for x in args.subsets.split(",")})
    if len(subsets) < 2 or any(not 0 <= x <= 9 for x in subsets):
        parser.error("Specify at least two official subsets from 0 to 9.")
    if args.pilot:
        if args.max_negatives_per_scan is None or args.max_negatives_per_scan < 1:
            parser.error("Pilot requires a positive --max-negatives-per-scan.")
    elif subsets != list(range(10)) or args.max_negatives_per_scan is not None:
        parser.error("Full preparation must use all ten subsets without global negative capping.")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    archives = work / "archives"
    data = work / "extracted"
    cache = work / "cache"
    csv_path = data / "candidates_V2.csv"
    candidate_archive = get_archive("candidates_V2.zip", args.existing_archives, archives)
    extract_archive(candidate_archive, data)
    rows, candidate_sha = read_candidates(csv_path)
    candidate_count = len(rows)
    # Refuse an impractical full cache before downloading more data.
    if not args.pilot and candidate_count * (64**3 * 4 + 128) + 20 * 1024**3 > shutil.disk_usage(work).free:
        raise RuntimeError("Full uncompressed cache exceeds runtime disk; run the pilot or use a larger research volume.")
    manifests = []
    for subset in subsets:
        archive = get_archive(f"subset{subset}.zip", args.existing_archives, archives)
        print(f"Extracting subset{subset}", flush=True)
        extract_archive(archive, data, subset=subset)
        manifest = work / f"manifest_subset{subset}.csv"
        cmd = [sys.executable, "-m", "luna16.cache_patches", "--data-root", str(data),
               "--candidate-csv", str(csv_path), "--cache-dir", str(cache),
               "--manifest-out", str(manifest), "--subsets", str(subset),
               "--allow-partial-subsets", "--seed", str(args.seed)]
        if args.pilot:
            cmd += ["--pilot", "--max-negatives-per-scan", str(args.max_negatives_per_scan)]
        subprocess.run(cmd, check=True)
        manifests.append(manifest)
        # Generated runtime extraction only; never remove existing Drive files.
        shutil.rmtree(data / f"subset{subset}")
        if archive.parent == archives:
            archive.unlink()
    summary = merge_manifests(manifests, work / "manifest.csv", candidate_sha=candidate_sha,
                              candidate_count=candidate_count, pilot=args.pilot, cap=args.max_negatives_per_scan)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
