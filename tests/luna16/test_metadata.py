import csv
import json
from pathlib import Path
import tempfile
import unittest

from luna16.metadata import (
    AuditError,
    discover_scans,
    inspect_dataset,
    write_audit_outputs,
)


def _write_scan(subset_path: Path, seriesuid: str) -> None:
    (subset_path / f"{seriesuid}.raw").write_bytes(bytes(4 * 3 * 2 * 2))
    (subset_path / f"{seriesuid}.mhd").write_text(
        "\n".join(
            (
                "ObjectType = Image",
                "NDims = 3",
                "BinaryData = True",
                "CompressedData = False",
                "TransformMatrix = 0 -1 0 1 0 0 0 0 1",
                "Offset = 10 20 30",
                "ElementSpacing = 2 3 4",
                "DimSize = 4 3 2",
                "ElementType = MET_SHORT",
                "BinaryDataByteOrderMSB = False",
                f"ElementDataFile = {seriesuid}.raw",
                "",
            )
        ),
        encoding="ascii",
    )


class MetadataAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "dataset"
        self.root.mkdir()
        for index in range(10):
            subset_path = self.root / f"subset{index}"
            subset_path.mkdir()
            _write_scan(subset_path, f"scan-{index}")
        self.candidate_csv = Path(self.temporary.name) / "candidates_V2.csv"

    def _write_candidates(self, rows: list[list[str]]) -> None:
        with self.candidate_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("seriesuid", "coordX", "coordY", "coordZ", "class"))
            writer.writerows(rows)

    def test_candidate_rows_join_to_official_scan_subset_and_labels(self) -> None:
        self._write_candidates(
            [
                ["scan-3", "7", "22", "34", "0"],
                ["scan-3", "7", "22", "34", "1"],
            ]
        )

        candidates, scans, report = inspect_dataset(self.root, self.candidate_csv)

        self.assertEqual([candidate.source_row for candidate in candidates], [2, 3])
        self.assertEqual([candidate.subset for candidate in candidates], ["subset3"] * 2)
        self.assertEqual(
            [candidate.label_name for candidate in candidates],
            ["non_nodule_candidate", "nodule_candidate"],
        )
        self.assertTrue(all(candidate.within_volume_bounds for candidate in candidates))
        self.assertEqual(scans["scan-3"].geometry.world_to_continuous_index((7, 22, 34)), (1, 1, 1))
        self.assertEqual(report["candidate_counts_by_label"]["nodule_candidate"], 1)
        self.assertEqual(report["candidate_counts_by_label"]["non_nodule_candidate"], 1)
        self.assertEqual(report["candidate_scan_count"], 1)
        self.assertEqual(
            report["status"], "metadata_consistent_conventions_unverified"
        )

    def test_unknown_candidate_scan_fails_instead_of_being_dropped(self) -> None:
        self._write_candidates([["missing-scan", "7", "22", "34", "1"]])

        with self.assertRaisesRegex(AuditError, "unknown scan"):
            inspect_dataset(self.root, self.candidate_csv)

    def test_non_binary_class_fails_at_ingestion(self) -> None:
        self._write_candidates([["scan-3", "7", "22", "34", "2"]])

        with self.assertRaisesRegex(AuditError, "unsupported class"):
            inspect_dataset(self.root, self.candidate_csv)

    def test_numeric_duplicate_candidate_fails_even_with_different_formatting(self) -> None:
        self._write_candidates(
            [
                ["scan-3", "7", "22", "34", "1"],
                ["scan-3", "7.0", "22.0", "34.0", "1"],
            ]
        )

        with self.assertRaisesRegex(AuditError, "duplicates an earlier"):
            inspect_dataset(self.root, self.candidate_csv)

    def test_metaimage_raw_size_mismatch_fails(self) -> None:
        raw_path = self.root / "subset3" / "scan-3.raw"
        raw_path.write_bytes(b"short")

        with self.assertRaisesRegex(AuditError, "raw image size"):
            discover_scans(self.root)

    def test_candidate_outside_volume_is_reported_for_review(self) -> None:
        self._write_candidates([["scan-3", "7", "22", "40", "1"]])

        candidates, _, report = inspect_dataset(self.root, self.candidate_csv)

        self.assertFalse(candidates[0].within_volume_bounds)
        self.assertEqual(report["candidates_outside_volume_bounds"], 1)
        self.assertEqual(report["status"], "review_required")

    def test_manifests_are_written_only_to_external_output_directory(self) -> None:
        self._write_candidates([["scan-3", "7", "22", "34", "1"]])
        candidates, scans, report = inspect_dataset(self.root, self.candidate_csv)
        outside_output = Path(self.temporary.name) / "audit-output"
        source_bytes_before = (self.root / "subset3" / "scan-3.raw").read_bytes()

        write_audit_outputs(outside_output, candidates, scans, report, self.root)

        self.assertTrue((outside_output / "candidate_manifest.csv").is_file())
        self.assertTrue((outside_output / "scan_manifest.csv").is_file())
        self.assertTrue((outside_output / "audit_report.json").is_file())
        output_report = json.loads(
            (outside_output / "audit_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(output_report["candidate_manifest_sha256"]), 64)
        self.assertEqual(len(output_report["scan_manifest_sha256"]), 64)
        self.assertIn("not_computed", output_report["raw_volume_checksums"])
        self.assertEqual(
            (self.root / "subset3" / "scan-3.raw").read_bytes(), source_bytes_before
        )

    def test_manifest_output_inside_dataset_is_rejected(self) -> None:
        self._write_candidates([["scan-3", "7", "22", "34", "1"]])
        candidates, scans, report = inspect_dataset(self.root, self.candidate_csv)

        with self.assertRaisesRegex(AuditError, "outside the source dataset"):
            write_audit_outputs(
                self.root / "audit", candidates, scans, report, self.root
            )


if __name__ == "__main__":
    unittest.main()
