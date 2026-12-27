"""Diagnostic preprocessing checks; no training-ready tensors or HU claims.

The module imports only the standard library until numerical functions run.
The Colab notebook embeds this exact source and records its SHA-256.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import ast
import io
import zipfile
import zlib
from pathlib import Path
from typing import Sequence


VERSION = "preprocessing-qc-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


@dataclass(frozen=True)
class PatchSpec:
    """Inspection grid: FOV means voxel-support extent N*spacing, not (N-1)*spacing."""

    size_xyz: tuple[int, int, int] = (64, 64, 64)
    spacing_xyz_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if len(self.size_xyz) != 3 or any(type(n) is not int or n < 2 for n in self.size_xyz):
            raise ValueError("Patch size must contain three integers >= 2")
        if len(self.spacing_xyz_mm) != 3 or any(
            not math.isfinite(s) or s <= 0 for s in self.spacing_xyz_mm
        ):
            raise ValueError("Patch spacing must contain three finite positive values")

    def geometry(self, center: Sequence[float]) -> dict:
        if len(center) != 3 or not all(math.isfinite(x) for x in center):
            raise ValueError("Candidate center must contain three finite coordinates")
        half = [(n - 1) / 2 for n in self.size_xyz]
        origin = [float(c - h * s) for c, h, s in zip(center, half, self.spacing_xyz_mm)]
        return {
            "size_xyz": list(self.size_xyz), "spacing_xyz_mm": list(self.spacing_xyz_mm),
            "origin_xyz": origin, "direction": [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            "center_world_xyz": [float(v) for v in center], "center_continuous_index_xyz": half,
            "voxel_support_fov_mm": [n * s for n, s in zip(self.size_xyz, self.spacing_xyz_mm)],
            "first_last_center_span_mm": [(n - 1) * s for n, s in zip(self.size_xyz, self.spacing_xyz_mm)],
            "coordinate_frame": "source physical frame; anatomical LPS/RAS naming unverified",
            "interpolation": "linear", "output_dtype": "float32",
            "antialias_filter": "none; diagnostic resampling only, training policy not selected",
            "output_to_input_physical_transform": "identity; same physical frame",
            "boundary_policy": "NaN outside source voxel-centre bounds; diagnostic only",
            "intensity_transform": "none; stored values retained",
            "training_ready": False,
        }


def select_examples(rows: list[dict], scans_per_label: int = 6, seed: int = 42) -> list[int]:
    """One candidate per scan per label, hash-ranked; independent of model/distance results."""
    if scans_per_label < 1:
        raise ValueError("scans_per_label must be positive")
    chosen = []
    for label in (0, 1):
        by_scan = {}
        for row in rows:
            if int(row["class"]) == label:
                by_scan.setdefault(str(row["seriesuid"]), []).append(int(row["source_row"]))
        scan_rank = lambda uid: hashlib.sha256(f"{seed}|{label}|{uid}".encode()).hexdigest()
        for uid in sorted(by_scan, key=scan_rank)[:scans_per_label]:
            row_rank = lambda n: hashlib.sha256(f"{seed}|{uid}|{n}".encode()).hexdigest()
            chosen.append(min(by_scan[uid], key=row_rank))
    return sorted(chosen)


def reference_relation(point: Sequence[float], references: list[dict]) -> dict:
    """Descriptive centre/diameter association, never a benchmark label assignment."""
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError("Invalid candidate point")
    if not references:
        return {"nearest_annotation_row": None, "nearest_distance_mm": None,
                "nearest_diameter_mm": None, "nearest_distance_over_radius": None,
                "within_any_reference_radius": False, "reference_radius_matches": 0}
    distances = []
    for ref in references:
        diameter = float(ref["diameter_mm"])
        xyz = [float(ref[k]) for k in ("coordX", "coordY", "coordZ")]
        if not math.isfinite(diameter) or diameter <= 0 or not all(math.isfinite(v) for v in xyz):
            raise ValueError("Invalid reference geometry")
        distance = math.dist(point, xyz)
        distances.append((distance, int(ref["annotation_row"]), diameter))
    distance, row, diameter = min(distances)
    matches = sum(d <= size / 2 for d, _, size in distances)
    return {"nearest_annotation_row": row, "nearest_distance_mm": distance,
            "nearest_diameter_mm": diameter, "nearest_distance_over_radius": distance / (diameter / 2),
            "within_any_reference_radius": bool(matches), "reference_radius_matches": matches}


def intensity_summary(array) -> dict:
    """Exact whole-volume finite extrema/counts; deterministic subsampled percentiles."""
    import numpy as np
    if array.ndim != 3:
        raise ValueError("Expected a scalar 3D volume")
    counts = {str(t): 0 for t in (-3024, -2048, -1024, -1000, 0, 3071)}
    total = finite_count = below = above = minimum_count = 0
    low, high = math.inf, -math.inf
    for plane in array:
        finite = plane[np.isfinite(plane)]
        total += plane.size
        finite_count += finite.size
        if finite.size:
            plane_min = float(finite.min())
            if plane_min < low:
                low, minimum_count = plane_min, int((finite == plane_min).sum())
            elif plane_min == low:
                minimum_count += int((finite == low).sum())
            high = max(high, float(finite.max()))
            below += int((finite < -1024).sum())
            above += int((finite > 3071).sum())
            for key in counts:
                counts[key] += int((finite == int(key)).sum())
    sample = array[::4, ::4, ::4].ravel()
    sample = sample[np.isfinite(sample)]
    # Six face counts intentionally count edges/corners more than once; named accordingly.
    faces = [array[0], array[-1], array[:, 0], array[:, -1], array[:, :, 0], array[:, :, -1]]
    result = {
        "dtype": str(array.dtype), "voxels": total, "nonfinite_voxels": total - finite_count,
        "exact_min": low if finite_count else None, "exact_max": high if finite_count else None,
        "exact_min_count": minimum_count, "exact_value_counts": counts,
        "below_minus1024_count": below, "above_3071_count": above,
        "six_face_entries_at_min": sum(int((f == low).sum()) for f in faces) if finite_count else 0,
        "six_face_entries": sum(f.size for f in faces),
        "sample_stride_zyx": [4, 4, 4], "sample_count": int(sample.size),
        "sample_percentiles_0_1_50_99_100": np.percentile(sample, [0, 1, 50, 99, 100]).tolist() if sample.size else [],
        "units": "unverified stored values", "thresholds_are_diagnostic_only": True,
    }
    return result


def physical_patch(image, point: Sequence[float], spec: PatchSpec):
    """Sample an inspection patch with explicit geometry and conservative support mask."""
    import numpy as np
    import SimpleITK as sitk
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D image")
    metadata = spec.geometry(point)
    patch = sitk.Resample(image, list(spec.size_xyz), sitk.Transform(3, sitk.sitkIdentity),
                          sitk.sitkLinear, metadata["origin_xyz"], list(spec.spacing_xyz_mm),
                          metadata["direction"], float("nan"), sitk.sitkFloat32)
    z, y, x = np.indices(tuple(reversed(spec.size_xyz)), dtype=float)
    output_indices = np.stack([x, y, z], axis=-1)
    world = np.asarray(metadata["origin_xyz"]) + output_indices * spec.spacing_xyz_mm
    D = np.asarray(image.GetDirection()).reshape(3, 3)
    affine = D @ np.diag(image.GetSpacing())
    inverse = np.linalg.inv(affine)
    source_indices = (world - image.GetOrigin()) @ inverse.T
    valid = ((source_indices >= -1e-7) & (source_indices <= np.asarray(image.GetSize()) - 1 + 1e-7)).all(axis=-1)
    values = sitk.GetArrayFromImage(patch)
    values[~valid] = np.nan
    corner_indices = source_indices[[0, 0, 0, 0, -1, -1, -1, -1],
                                    [0, 0, -1, -1, 0, 0, -1, -1],
                                    [0, -1, 0, -1, 0, -1, 0, -1]]
    metadata.update({
        "source_origin_xyz": list(image.GetOrigin()), "source_spacing_xyz": list(image.GetSpacing()),
        "source_direction": list(image.GetDirection()), "source_size_xyz": list(image.GetSize()),
        "source_center_index_xyz": list(image.TransformPhysicalPointToContinuousIndex(tuple(point))),
        "source_index_to_world_matrix": affine.tolist(), "world_to_source_index_matrix": inverse.tolist(),
        "source_index_aabb_min": corner_indices.min(axis=0).tolist(),
        "source_index_aabb_max": corner_indices.max(axis=0).tolist(),
        "source_integer_bounding_box_unclipped": [np.floor(corner_indices.min(axis=0)).astype(int).tolist(),
                                                 np.ceil(corner_indices.max(axis=0)).astype(int).tolist()],
        "outside_source_center_bounds_fraction": float(1 - valid.mean()),
        "nonfinite_inside_support": int((~np.isfinite(values) & valid).sum()),
        "support_mask_meaning": "source sampling validity; not a lung or nodule segmentation",
    })
    return values, valid, metadata


def synthetic_checks() -> dict:
    """Mandatory real resampling checks on a known physical linear ramp."""
    import numpy as np
    import SimpleITK as sitk
    z, y, x = np.indices((31, 33, 35), dtype=float)
    D = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    spacing = np.array([0.7, 1.3, 2.1])
    origin = np.array([10., -20., 30.])
    world = np.stack([x, y, z], axis=-1) @ (D @ np.diag(spacing)).T + origin
    ramp = world[..., 0] + 2 * world[..., 1] + 3 * world[..., 2]
    image = sitk.GetImageFromArray(ramp.astype(np.float32))
    image.SetOrigin(origin.tolist()); image.SetSpacing(spacing.tolist()); image.SetDirection(D.ravel().tolist())
    center = image.TransformContinuousIndexToPhysicalPoint((17.25, 16.5, 15.1))
    errors = []
    for size in ((8, 10, 12), (9, 9, 9)):
        spec = PatchSpec(size, (0.5, 0.5, 0.5))
        values, valid, meta = physical_patch(image, center, spec)
        assert valid.all(), "Interior phantom patch unexpectedly out of bounds"
        zz, yy, xx = np.indices(values.shape)
        points = np.stack([xx, yy, zz], axis=-1) * spec.spacing_xyz_mm + meta["origin_xyz"]
        expected = points[..., 0] + 2 * points[..., 1] + 3 * points[..., 2]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-4)
        recovered = np.array(meta["origin_xyz"]) + np.array(meta["center_continuous_index_xyz"]) * spec.spacing_xyz_mm
        np.testing.assert_allclose(recovered, center, rtol=0, atol=1e-10)
        errors.append(float(np.max(np.abs(values - expected))))
    boundary = image.TransformIndexToPhysicalPoint((0, 0, 0))
    values, valid, _ = physical_patch(image, boundary, PatchSpec((8, 8, 8)))
    assert valid.any() and (~valid).any() and np.isnan(values[~valid]).all()
    example = np.array([[[-3024, -1024], [0, 3071]], [[-2048, 5], [float("nan"), 4000]]])
    summary = intensity_summary(example)
    assert summary["nonfinite_voxels"] == 1 and summary["below_minus1024_count"] == 2
    assert summary["exact_min"] == -3024 and summary["exact_max"] == 4000
    return {"status": "passed", "linear_ramp_max_errors": errors,
            "nonidentity_direction": True, "anisotropic_source_spacing": True,
            "odd_and_even_patch_centers": True, "boundary_NaN_policy": True,
            "intensity_count_checks": True}


def save_overlay(values, meta: dict, references: list[dict], title: str, destination: Path) -> None:
    """Draw centre markers and schematic spherical-reference sections, not masks."""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    center = np.asarray(meta["center_continuous_index_xyz"])
    nearest = np.floor(center + 0.5).astype(int)
    finite = values[np.isfinite(values)]
    lo, hi = np.percentile(finite, [1, 99]) if finite.size else (0., 1.)
    if hi <= lo:
        hi = lo + 1
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    planes = [(values[nearest[2]], 0, 1, 2), (values[:, nearest[1], :], 0, 2, 1),
              (values[:, :, nearest[0]], 1, 2, 0)]
    for ax, (plane, a, b, fixed) in zip(axes, planes):
        ax.imshow(np.ma.masked_invalid(plane), cmap="gray", origin="lower", vmin=lo, vmax=hi,
                  aspect=meta["spacing_xyz_mm"][b] / meta["spacing_xyz_mm"][a])
        ax.axvline(center[a], color="tomato", lw=.6); ax.axhline(center[b], color="tomato", lw=.6)
        for ref in references:
            xyz = np.array([float(ref[k]) for k in ("coordX", "coordY", "coordZ")])
            idx = (xyz - meta["origin_xyz"]) / meta["spacing_xyz_mm"]
            radius = float(ref["diameter_mm"]) / 2
            distance = abs((idx[fixed] - nearest[fixed]) * meta["spacing_xyz_mm"][fixed])
            if distance <= radius:
                r_mm = math.sqrt(max(0., radius ** 2 - distance ** 2))
                ax.add_patch(Ellipse((idx[a], idx[b]),
                                    2 * r_mm / meta["spacing_xyz_mm"][a],
                                    2 * r_mm / meta["spacing_xyz_mm"][b],
                                    fill=False, color="cyan", lw=1))
        ax.set_xlim(-.5, plane.shape[1] - .5); ax.set_ylim(-.5, plane.shape[0] - .5)
        ax.set_title(f"source physical axes {'XYZ'[a]}{'XYZ'[b]}")
    fig.suptitle(title + "\nred: candidate; cyan: reference diameter sphere sections (not masks)", fontsize=10)
    fig.tight_layout(); fig.savefig(destination, dpi=140); plt.close(fig)


def verify_report(report_zip: Path) -> dict:
    """Read named report data without extracting or executing attached notebook code."""
    with zipfile.ZipFile(report_zip) as bundle:
        if len(bundle.namelist()) != len(set(bundle.namelist())):
            raise ValueError("Duplicate names in input report")
        checksums = json.loads(bundle.read("report_checksums.json"))
        for name, expected in checksums.items():
            digest = hashlib.sha256()
            with bundle.open(name) as source:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Input report checksum mismatch: {name}")
        required = ["scan_manifest.csv", "candidate_manifest_inspected.csv", "join_report.json",
                    "annotation_summary.json", "download_integrity.json", "visual_inspection_samples.json"]
        if not set(required).issubset(checksums):
            raise ValueError("Input report lacks checksums for required evidence")
        return {name: json.loads(bundle.read(name)) for name in required if name.endswith(".json")}


def run_qc(report_zip: Path, data_root: Path, archive_root: Path, output: Path,
           scans_per_label: int = 6, seed: int = 42) -> dict:
    """Audit all previously inspected scans; render a predetermined small sample.

    No input CSV is relabelled, filtered for training, or modified. Only diagnostic
    PNGs/tables are produced. The input report must come from the first notebook.
    """
    import numpy as np
    import pandas as pd
    import SimpleITK as sitk
    import platform
    import sys
    from datetime import datetime, timezone

    output = Path(output).resolve()
    for source in (Path(data_root).resolve(), Path(archive_root).resolve()):
        if output == source or source in output.parents:
            raise ValueError("Output must be outside source data/archive directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output directory for each run")
    output.mkdir(parents=True, exist_ok=True)
    evidence = verify_report(report_zip)
    write_json(output / "synthetic_checks.json", synthetic_checks())
    spec = PatchSpec()
    write_json(output / "run_config.json", {
        "version": VERSION, "utc": datetime.now(timezone.utc).isoformat(),
        "report_sha256": sha256_file(report_zip), "module_sha256": sha256_file(Path(__file__)),
        "patch_spec": asdict(spec), "examples_per_label_max": scans_per_label, "seed": seed,
        "example_selection": "hash-ranked scans; one hash-ranked row per scan per label",
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "pandas": pd.__version__, "SimpleITK": sitk.Version_VersionString(),
        "purpose": "diagnostic preprocessing validation; no training or fitted transforms",
    })
    with zipfile.ZipFile(report_zip) as bundle:
        scans = pd.read_csv(io.BytesIO(bundle.read("scan_manifest.csv")), dtype={"seriesuid": str})
        candidates = pd.read_csv(io.BytesIO(bundle.read("candidate_manifest_inspected.csv")), dtype={"seriesuid": str})
    if scans.seriesuid.duplicated().any() or candidates.source_row.duplicated().any():
        raise ValueError("Duplicated scan or source-row identity")
    previous = evidence["join_report.json"]
    if "inspected_scans" in previous and len(scans) != previous["inspected_scans"]:
        raise ValueError("Scan manifest count differs from prior report")
    if "inspected_candidates" in previous and len(candidates) != previous["inspected_candidates"]:
        raise ValueError("Candidate manifest count differs from prior report")
    if not set(candidates.seriesuid).issubset(set(scans.seriesuid)):
        raise ValueError("Unmatched candidate scan")
    if not candidates["class"].isin([0, 1]).all():
        raise ValueError("Invalid candidate label")
    if not np.isfinite(candidates[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite candidate coordinate")
    annotation_path = Path(archive_root) / "annotations.csv"
    if sha256_file(annotation_path) != evidence["annotation_summary.json"]["sha256"]:
        raise ValueError("Annotations differ from the inspected source")
    annotations = pd.read_csv(annotation_path, dtype={"seriesuid": str})
    required = ["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"]
    if not set(required).issubset(annotations.columns) or annotations[required].isna().any().any():
        raise ValueError("Invalid annotation table")
    if not np.isfinite(annotations[required[1:]].to_numpy(dtype=float)).all() or (annotations.diameter_mm <= 0).any():
        raise ValueError("Invalid annotation coordinates/diameters")
    annotations["annotation_row"] = np.arange(2, len(annotations) + 2)
    selected = select_examples(candidates.to_dict("records"), scans_per_label, seed)
    write_json(output / "selected_source_rows.json", selected)
    archive_records = {r["name"]: r for r in evidence["download_integrity.json"]}
    archive_members = {}
    for subset in sorted(set(int(v) for v in scans.subset)):
        name = f"subset{subset}.zip"
        archive = Path(archive_root) / name
        print(f"Verifying source archive {name}...", flush=True)
        if sha256_file(archive) != archive_records[name]["sha256"]:
            raise ValueError(f"Source archive changed: {name}")
        with zipfile.ZipFile(archive) as bundle:
            members = {}
            for item in bundle.infolist():
                if not item.is_dir() and Path(item.filename).suffix in (".raw", ".mhd"):
                    key = Path(item.filename).name
                    if key in members:
                        raise ValueError("Duplicate scan basename in source archive")
                    members[key] = (item.CRC, item.file_size)
            archive_members[subset] = members
    all_relations, intensity_records, patch_records, boundary_records = [], [], [], []
    for scan_number, (_, scan) in enumerate(scans.sort_values("seriesuid").iterrows(), start=1):
        previous_rows = len(all_relations)
        uid, subset = str(scan.seriesuid), int(scan.subset)
        print(f"Inspecting volume {scan_number}/{len(scans)}", flush=True)
        header = Path(data_root) / f"subset{subset}" / f"{uid}.mhd"
        if sha256_file(header) != scan.mhd_sha256:
            raise ValueError(f"Header changed for scan {uid}")
        fields = dict(line.split("=", 1) for line in header.read_text(encoding="ascii").splitlines()
                      if "=" in line and not line.lstrip().startswith("#"))
        fields = {k.strip(): v.strip() for k, v in fields.items()}
        raw = (header.parent / fields["ElementDataFile"].strip('"')).resolve()
        if raw.parent != header.parent.resolve():
            raise ValueError("Raw path escapes scan directory")
        crc, raw_digest = 0, hashlib.sha256()
        with raw.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                crc = zlib.crc32(chunk, crc); raw_digest.update(chunk)
        expected_crc, expected_size = archive_members[subset][raw.name]
        if raw.stat().st_size != expected_size or crc & 0xffffffff != expected_crc:
            raise ValueError(f"Extracted raw file differs from source archive for {uid}")
        image = sitk.ReadImage(str(header))
        for actual, key in ((image.GetSize(), "size_xyz"), (image.GetSpacing(), "spacing_xyz"),
                            (image.GetOrigin(), "origin_xyz"), (image.GetDirection(), "direction")):
            np.testing.assert_allclose(actual, ast.literal_eval(scan[key]), atol=1e-8, rtol=0)
        array = sitk.GetArrayViewFromImage(image)
        intensity = intensity_summary(array)
        intensity.update({"seriesuid": uid, "subset": subset, "raw_sha256": raw_digest.hexdigest(),
                          "mhd_sha256": scan.mhd_sha256,
                          "scaling_fields": {k: v for k, v in fields.items()
                              if any(token in k.lower() for token in ("slope", "intercept", "rescale", "intensity"))}})
        intensity_records.append(intensity)
        with (output / "intensity_scan_summaries.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(intensity, allow_nan=False) + "\n")
        if intensity["nonfinite_voxels"]:
            write_json(output / "intensity_scan_summaries.json", intensity_records)
            raise ValueError(f"Nonfinite source voxels in {uid}; report preserved")
        group = candidates.loc[candidates.seriesuid == uid]
        if not group.subset.eq(subset).all() or not group.outer_fold.eq(subset).all():
            raise ValueError("Official subset/fold mismatch")
        references = annotations.loc[annotations.seriesuid == uid].to_dict("records")
        source_D = np.array(image.GetDirection()).reshape(3, 3)
        source_A = source_D @ np.diag(image.GetSpacing())
        source_inverse = np.linalg.inv(source_A)
        half = (np.array(spec.size_xyz) - 1) * spec.spacing_xyz_mm / 2
        corners = np.array([[a, b, c] for a in (-half[0], half[0])
                            for b in (-half[1], half[1]) for c in (-half[2], half[2])])
        previous_patch_count = len(patch_records)
        for row in group.to_dict("records"):
            point = tuple(float(row[k]) for k in ("coordX", "coordY", "coordZ"))
            source_index = image.TransformPhysicalPointToContinuousIndex(point)
            np.testing.assert_allclose(source_index, [row[k] for k in ("index_x", "index_y", "index_z")], atol=1e-5, rtol=0)
            relation = reference_relation(point, references)
            all_relations.append({"source_row": int(row["source_row"]), "seriesuid": uid,
                                  "subset": subset, "original_label": int(row["class"]), **relation})
            corner_indices = (corners + point - np.array(image.GetOrigin())) @ source_inverse.T
            fully_inside = bool(((corner_indices >= 0) & (corner_indices <= np.array(image.GetSize()) - 1)).all())
            boundary_records.append({"source_row": int(row["source_row"]), "seriesuid": uid,
                                     "subset": subset, "all_patch_centres_inside_source": fully_inside})
            if int(row["source_row"]) in selected:
                values, valid, metadata = physical_patch(image, point, spec)
                metadata.update({"source_row": int(row["source_row"]), "seriesuid": uid, "subset": subset,
                                 "original_label": int(row["class"]), "raw_sha256": raw_digest.hexdigest(),
                                 "reference_relation": relation})
                patch_records.append(metadata)
                save_overlay(values, metadata, references,
                             f"Row {int(row['source_row'])} | original label {int(row['class'])} | 64 mm diagnostic grid",
                             output / f"candidate_{int(row['source_row'])}.png")
                del values, valid
        del array, image
        pd.DataFrame(all_relations[previous_rows:]).to_csv(
            output / "candidate_reference_relations.csv", index=False,
            mode="w" if scan_number == 1 else "a", header=scan_number == 1)
        pd.DataFrame(boundary_records[previous_rows:]).to_csv(
            output / "patch_boundary_audit.csv", index=False,
            mode="w" if scan_number == 1 else "a", header=scan_number == 1)
        if len(patch_records) != previous_patch_count:
            write_json(output / "diagnostic_patch_metadata.json", patch_records)
        write_json(output / "progress.json", {"completed_scans": scan_number, "total_scans": len(scans)})
    write_json(output / "intensity_scan_summaries.json", intensity_records)
    if not (output / "diagnostic_patch_metadata.json").exists():
        write_json(output / "diagnostic_patch_metadata.json", patch_records)
    relations = pd.DataFrame(all_relations)
    if len(relations) != len(candidates) or set(relations.source_row) != set(candidates.source_row):
        raise ValueError("Diagnostic output row coverage mismatch")
    if set(r["source_row"] for r in patch_records) != set(selected):
        raise ValueError("Not all preselected examples were rendered")
    summary = {
        "status": "qc_complete_pending_scientific_review", "scope": evidence["join_report.json"]["scope"],
        "scans": len(scans), "candidate_rows": len(candidates), "rendered_examples": len(patch_records),
        "positive_candidates_outside_all_reference_radii": int(((relations.original_label == 1) & ~relations.within_any_reference_radius).sum()),
        "negative_candidates_inside_a_reference_radius": int(((relations.original_label == 0) & relations.within_any_reference_radius).sum()),
        "association_rule": "Euclidean centre distance <= diameter/2; descriptive only, not official matching",
        "candidate_labels_changed": 0, "candidate_rows_excluded": 0,
        "patches_crossing_source_center_bounds": sum(not r["all_patch_centres_inside_source"] for r in boundary_records),
        "intensity_semantics_verified": False, "anatomical_frame_verified": False,
        "preprocessing_frozen": False, "training_ready": False,
        "next_review": ["source intensity/conversion evidence", "reference overlays and discrepancies",
                        "extreme-value handling", "boundary policy", "fold-safe preprocessing specification"],
    }
    write_json(output / "qc_summary.json", summary)
    return summary
