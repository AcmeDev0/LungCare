"""Read-only validation of LUNA16 candidate and MetaImage metadata."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .geometry import Matrix3, Vector3, VolumeGeometry

CANDIDATE_COLUMNS = ("seriesuid", "coordX", "coordY", "coordZ", "class")
ELEMENT_BYTES = {
    "MET_CHAR": 1,
    "MET_UCHAR": 1,
    "MET_SHORT": 2,
    "MET_USHORT": 2,
    "MET_INT": 4,
    "MET_UINT": 4,
    "MET_LONG": 4,
    "MET_ULONG": 4,
    "MET_FLOAT": 4,
    "MET_DOUBLE": 8,
}


class AuditError(ValueError):
    """Raised when source metadata is invalid or cannot be safely interpreted."""


@dataclass(frozen=True)
class Candidate:
    source_row: int
    seriesuid: str
    world_x: float
    world_y: float
    world_z: float
    label_value: int
    label_name: str
    subset: str
    continuous_index_x: float
    continuous_index_y: float
    continuous_index_z: float
    within_volume_bounds: bool
    source_values_json: str


@dataclass(frozen=True)
class Scan:
    seriesuid: str
    subset: str
    mhd_relative_path: str
    raw_relative_path: str
    raw_size_bytes: int
    mhd_sha256: str
    dimensions: tuple[int, int, int]
    spacing: Vector3
    origin: Vector3
    direction: Matrix3
    element_type: str
    byte_order_msb: bool
    header_size_bytes: int
    geometry: VolumeGeometry


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parts(value: str, count: int, field: str) -> list[str]:
    parts = value.split()
    if len(parts) != count:
        raise AuditError(f"{field} must contain exactly {count} values.")
    return parts


def _integer_triple(value: str, field: str) -> tuple[int, int, int]:
    parts = _parts(value, 3, field)
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError as error:
        raise AuditError(f"{field} contains an invalid value: {value!r}.") from error


def _float_triple(value: str, field: str) -> Vector3:
    parts = _parts(value, 3, field)
    try:
        parsed = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as error:
        raise AuditError(f"{field} contains an invalid value: {value!r}.") from error
    if not all(math.isfinite(item) for item in parsed):
        raise AuditError(f"{field} must contain only finite values.")
    return parsed


def _float_matrix(value: str, field: str) -> Matrix3:
    parts = _parts(value, 9, field)
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as error:
        raise AuditError(f"{field} contains an invalid value: {value!r}.") from error
    if not all(math.isfinite(item) for item in values):
        raise AuditError(f"{field} must contain only finite values.")
    return (
        (values[0], values[1], values[2]),
        (values[3], values[4], values[5]),
        (values[6], values[7], values[8]),
    )


def _read_mhd(path: Path, data_root: Path) -> Scan:
    fields: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise AuditError(f"Cannot read ASCII MetaImage header {path}: {error}") from error

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise AuditError(f"{path}:{line_number}: expected a key=value field.")
        key, value = (part.strip() for part in stripped.split("=", 1))
        if key in fields:
            raise AuditError(f"{path}:{line_number}: duplicate MetaImage field {key!r}.")
        fields[key] = value

    if fields.get("NDims") != "3":
        raise AuditError(f"{path}: NDims must be explicitly 3.")
    if fields.get("BinaryData", "").lower() != "true":
        raise AuditError(f"{path}: BinaryData must be explicitly true.")
    if fields.get("CompressedData", "").lower() != "false":
        raise AuditError(f"{path}: CompressedData must be explicitly false.")
    if fields.get("ElementNumberOfChannels", "1") != "1":
        raise AuditError(f"{path}: only single-channel volumes are supported.")

    try:
        dimensions = _integer_triple(fields["DimSize"], "DimSize")
        spacing = _float_triple(fields["ElementSpacing"], "ElementSpacing")
        matrix = _float_matrix(fields["TransformMatrix"], "TransformMatrix")
    except KeyError as error:
        raise AuditError(f"{path}: missing required MetaImage field {error.args[0]!r}.") from error

    origin_keys = [key for key in ("Offset", "Origin", "Position") if key in fields]
    if not origin_keys:
        raise AuditError(f"{path}: explicit Offset, Origin, or Position is required.")
    origins = {
        key: _float_triple(fields[key], key)
        for key in origin_keys
    }
    origin = origins[origin_keys[0]]
    if any(values != origin for values in origins.values()):
        raise AuditError(f"{path}: conflicting MetaImage origin fields: {origin_keys}.")

    if "BinaryDataByteOrderMSB" in fields and "ElementByteOrderMSB" in fields:
        if fields["BinaryDataByteOrderMSB"].lower() != fields["ElementByteOrderMSB"].lower():
            raise AuditError(f"{path}: conflicting byte-order fields.")
    byte_order_value = fields.get(
        "BinaryDataByteOrderMSB", fields.get("ElementByteOrderMSB", "")
    ).lower()
    if byte_order_value not in ("true", "false"):
        raise AuditError(f"{path}: explicit binary byte order is required.")

    element_type = fields.get("ElementType", "")
    if element_type not in ELEMENT_BYTES:
        raise AuditError(f"{path}: unsupported or missing ElementType {element_type!r}.")
    try:
        header_size = int(fields.get("HeaderSize", "0"))
    except ValueError as error:
        raise AuditError(f"{path}: invalid HeaderSize.") from error
    if header_size < 0:
        raise AuditError(f"{path}: negative HeaderSize is unsupported.")

    raw_name = fields.get("ElementDataFile", "").strip('"')
    if not raw_name or raw_name.upper() == "LOCAL":
        raise AuditError(f"{path}: a separate ElementDataFile is required.")
    raw_path = (path.parent / raw_name).resolve()
    root = data_root.resolve()
    try:
        raw_relative = raw_path.relative_to(root)
    except ValueError as error:
        raise AuditError(f"{path}: raw image path escapes the dataset directory.") from error
    if not raw_path.is_file():
        raise AuditError(f"{path}: raw image file does not exist: {raw_path}.")

    expected_size = (
        math.prod(dimensions) * ELEMENT_BYTES[element_type] + header_size
    )
    actual_size = raw_path.stat().st_size
    if actual_size != expected_size:
        raise AuditError(
            f"{path}: raw image size is {actual_size} bytes; expected {expected_size}."
        )

    try:
        geometry = VolumeGeometry(
            dimensions=dimensions,
            spacing=spacing,
            origin=origin,
            direction=matrix,
        )
    except ValueError as error:
        raise AuditError(f"{path}: invalid volume geometry: {error}") from error
    try:
        mhd_relative = path.resolve().relative_to(root).as_posix()
    except ValueError as error:
        raise AuditError(f"MetaImage header escapes the dataset directory: {path}.") from error
    return Scan(
        seriesuid=path.stem,
        subset=path.parent.name,
        mhd_relative_path=mhd_relative,
        raw_relative_path=raw_relative.as_posix(),
        raw_size_bytes=actual_size,
        mhd_sha256=_sha256(path),
        dimensions=geometry.dimensions,
        spacing=geometry.spacing,
        origin=geometry.origin,
        direction=geometry.direction,
        element_type=element_type,
        byte_order_msb=byte_order_value == "true",
        header_size_bytes=header_size,
        geometry=geometry,
    )


def discover_scans(data_root: Path) -> dict[str, Scan]:
    """Read all scans under subset0..subset9 and validate volume metadata."""
    root = data_root.resolve()
    if not root.is_dir():
        raise AuditError(f"Dataset root is not a directory: {root}.")
    scans: dict[str, Scan] = {}
    for subset_index in range(10):
        subset = f"subset{subset_index}"
        subset_path = root / subset
        if not subset_path.is_dir():
            raise AuditError(f"Required official subset directory is missing: {subset_path}.")
        headers = sorted(
            (path for path in subset_path.iterdir() if path.suffix.lower() == ".mhd"),
            key=lambda path: path.name.casefold(),
        )
        if not headers:
            raise AuditError(f"No MetaImage headers found in {subset_path}.")
        for header in headers:
            scan = _read_mhd(header, root)
            if scan.seriesuid in scans:
                raise AuditError(
                    f"Scan {scan.seriesuid!r} appears in multiple subset directories."
                )
            scans[scan.seriesuid] = scan
    return scans


def read_candidates(csv_path: Path) -> tuple[list[dict[str, str]], str]:
    """Validate candidate columns and labels while retaining each source row."""
    if not csv_path.is_file():
        raise AuditError(f"Candidate CSV does not exist: {csv_path}.")
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None:
                raise AuditError(f"Candidate CSV has no header: {csv_path}.")
            missing = set(CANDIDATE_COLUMNS) - set(reader.fieldnames)
            if missing:
                raise AuditError(f"Candidate CSV is missing columns: {sorted(missing)}.")
            rows = []
            for source_row, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise AuditError(f"Candidate CSV row {source_row} has malformed columns.")
                rows.append({**row, "_source_row": str(source_row)})
    except OSError as error:
        raise AuditError(f"Cannot read candidate CSV {csv_path}: {error}") from error
    if not rows:
        raise AuditError("Candidate CSV contains no candidate rows.")
    for row in rows:
        if not row["seriesuid"].strip():
            raise AuditError(f"Candidate CSV row {row['_source_row']} has an empty seriesuid.")
        try:
            label = int(row["class"])
        except ValueError as error:
            raise AuditError(
                f"Candidate CSV row {row['_source_row']} has non-integer class "
                f"{row['class']!r}."
            ) from error
        if label not in (0, 1):
            raise AuditError(
                f"Candidate CSV row {row['_source_row']} has unsupported class {label}."
            )
        for coordinate in ("coordX", "coordY", "coordZ"):
            try:
                value = float(row[coordinate])
            except ValueError as error:
                raise AuditError(
                    f"Candidate CSV row {row['_source_row']} has invalid {coordinate}."
                ) from error
            if not math.isfinite(value):
                raise AuditError(
                    f"Candidate CSV row {row['_source_row']} has non-finite {coordinate}."
                )
    return rows, _sha256(csv_path)


def join_candidates(
    rows: list[dict[str, str]], scans: dict[str, Scan]
) -> list[Candidate]:
    """Join candidates by seriesuid, preserving source row and official subset."""
    candidates: list[Candidate] = []
    seen_rows: set[tuple[str, float, float, float, int]] = set()
    for row in rows:
        source_row = int(row["_source_row"])
        seriesuid = row["seriesuid"].strip()
        if seriesuid not in scans:
            raise AuditError(
                f"Candidate CSV row {source_row} references unknown scan {seriesuid!r}."
            )
        world: Vector3 = (
            float(row["coordX"]),
            float(row["coordY"]),
            float(row["coordZ"]),
        )
        label = int(row["class"])
        identity = (
            seriesuid,
            world[0],
            world[1],
            world[2],
            label,
        )
        if identity in seen_rows:
            raise AuditError(
                f"Candidate CSV row {source_row} duplicates an earlier candidate row."
            )
        seen_rows.add(identity)

        scan = scans[seriesuid]
        index = scan.geometry.world_to_continuous_index(world)
        original_values = {key: value for key, value in row.items() if key != "_source_row"}
        candidates.append(
            Candidate(
                source_row=source_row,
                seriesuid=seriesuid,
                world_x=world[0],
                world_y=world[1],
                world_z=world[2],
                label_value=label,
                label_name=(
                    "nodule_candidate" if label == 1 else "non_nodule_candidate"
                ),
                subset=scan.subset,
                continuous_index_x=index[0],
                continuous_index_y=index[1],
                continuous_index_z=index[2],
                within_volume_bounds=scan.geometry.contains_continuous_index(index),
                source_values_json=json.dumps(original_values, sort_keys=True),
            )
        )
    return candidates


def build_audit_report(
    candidates: list[Candidate],
    scans: dict[str, Scan],
    candidate_csv_sha256: str,
) -> dict[str, Any]:
    """Create reproducibility metadata without reading or changing voxel arrays."""
    class_counts = {
        "nodule_candidate": sum(
            candidate.label_name == "nodule_candidate" for candidate in candidates
        ),
        "non_nodule_candidate": sum(
            candidate.label_name == "non_nodule_candidate" for candidate in candidates
        ),
    }
    outside = sum(not candidate.within_volume_bounds for candidate in candidates)
    scan_candidate_counts: dict[str, int] = {}
    for candidate in candidates:
        scan_candidate_counts[candidate.seriesuid] = (
            scan_candidate_counts.get(candidate.seriesuid, 0) + 1
        )
    scans_by_subset = {
        f"subset{index}": sum(scan.subset == f"subset{index}" for scan in scans.values())
        for index in range(10)
    }
    candidates_by_subset = {
        f"subset{index}": sum(
            candidate.subset == f"subset{index}" for candidate in candidates
        )
        for index in range(10)
    }
    return {
        "audit_version": 1,
        "candidate_csv_sha256": candidate_csv_sha256,
        "candidate_rows": len(candidates),
        "candidate_counts_by_label": class_counts,
        "candidate_counts_by_subset": candidates_by_subset,
        "scan_count": len(scans),
        "scan_counts_by_subset": scans_by_subset,
        "candidate_scan_count": len(scan_candidate_counts),
        "candidates_outside_volume_bounds": outside,
        "coordinate_convention": (
            "Not independently verified; transforms apply MetaImage origin, direction, "
            "and spacing as stored without axis or LPS/RAS conversion."
        ),
        "intensity_semantics": (
            "Not verified; this metadata audit checks storage type and raw byte length, "
            "not HU calibration or source intensity scaling."
        ),
        "voxel_data_read": False,
        "status": (
            "review_required"
            if outside
            else "metadata_consistent_conventions_unverified"
        ),
    }


def write_audit_outputs(
    output_dir: Path,
    candidates: list[Candidate],
    scans: dict[str, Scan],
    report: dict[str, Any],
    data_root: Path,
) -> None:
    """Write manifests to a new directory outside the source dataset tree."""
    output = output_dir.resolve()
    root = data_root.resolve()
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        raise AuditError("Audit output directory must be outside the source dataset tree.")
    if output.exists() and any(output.iterdir()):
        raise AuditError(f"Audit output directory is not empty: {output}.")
    output.mkdir(parents=True, exist_ok=True)

    candidate_fields = list(asdict(candidates[0]).keys())
    with (output / "candidate_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(asdict(candidate) for candidate in candidates)

    scan_fields = [
        "seriesuid",
        "subset",
        "mhd_relative_path",
        "raw_relative_path",
        "raw_size_bytes",
        "mhd_sha256",
        "dimensions",
        "spacing",
        "origin",
        "direction",
        "element_type",
        "byte_order_msb",
        "header_size_bytes",
    ]
    with (output / "scan_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=scan_fields)
        writer.writeheader()
        for scan in sorted(scans.values(), key=lambda item: item.seriesuid):
            values = asdict(scan)
            values.pop("geometry")
            for key in ("dimensions", "spacing", "origin", "direction"):
                values[key] = json.dumps(values[key])
            writer.writerow(values)

    report["candidate_manifest_sha256"] = _sha256(output / "candidate_manifest.csv")
    report["scan_manifest_sha256"] = _sha256(output / "scan_manifest.csv")
    report["raw_volume_checksums"] = (
        "not_computed; raw volumes were not read, only their byte lengths were checked"
    )
    with (output / "audit_report.json").open("w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, sort_keys=True)
        destination.write("\n")


def inspect_dataset(data_root: Path, candidate_csv: Path) -> tuple[
    list[Candidate], dict[str, Scan], dict[str, Any]
]:
    """Inspect candidate joins and metadata while never loading voxel arrays."""
    rows, csv_checksum = read_candidates(candidate_csv)
    scans = discover_scans(data_root)
    candidates = join_candidates(rows, scans)
    report = build_audit_report(candidates, scans, csv_checksum)
    return candidates, scans, report


