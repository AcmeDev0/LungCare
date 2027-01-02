"""Regression tests for pilot isolation, cache provenance and safe archive preparation."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from luna16.datasets import cap_training_negatives, make_outer_fold_records, require_study_manifest
from luna16.evaluate import selective_risk
from luna16.prepare_sprint2 import extract_archive, merge_manifests, digest
from luna16.preprocessing import patch_cache_key


class Sprint02Tests(unittest.TestCase):
    def records(self):
        return [dict(source_row=2+subset*12+scan*3+i, seriesuid=f"{subset}-{scan}",
                     subset=f"subset{subset}", label=label, raw_sha256="example")
                for subset in (0, 1) for scan in range(4) for i, label in enumerate((0,1,0))]

    def test_incomplete_manifest_requires_pilot(self):
        records = self.records()
        with self.assertRaisesRegex(ValueError, "all ten"):
            make_outer_fold_records(records, 0)
        train, val, test = make_outer_fold_records(records, 0, pilot=True)
        self.assertEqual(len(train)+len(val)+len(test), len(records))
        self.assertTrue(all(r["subset"] == "subset0" for r in test))
        before = test.copy()
        capped = cap_training_negatives(train, 1, 42)
        self.assertLess(len(capped), len(train))
        self.assertEqual(sum(r["label"] for r in capped), sum(r["label"] for r in train))
        self.assertEqual(test, before)

    def test_cache_key_binds_source_identity(self):
        self.assertNotEqual(patch_cache_key("raw", 2, source_identity="a"),
                            patch_cache_key("raw", 2, source_identity="b"))

    def test_zero_coverage_has_undefined_risk(self):
        self.assertIsNone(selective_risk(np.array([0, 1]), np.array([.49, .51]), .8)["risk"])

    def test_zip_extracts_csv_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            archive=root/"candidates_V2.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("nested/candidates_V2.csv", "seriesuid,coordX,coordY,coordZ,class\n")
            extract_archive(archive, root/"out")
            self.assertTrue((root/"out/candidates_V2.csv").is_file())
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../candidates_V2.csv", "bad")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                extract_archive(archive, root/"out")

    def test_merge_audits_manifest_and_fails_full_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            paths=[]
            records=[]
            for subset in (0,1):
                path=root/f"m{subset}.csv"
                with path.open("w", newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=["source_row","seriesuid","subset","class","raw_sha256","cache_key"])
                    writer.writeheader()
                    writer.writerow(dict(source_row=2+subset,seriesuid=f"scan{subset}",subset=f"subset{subset}",**{"class":1},raw_sha256="raw",cache_key="a"*64))
                path.with_suffix(".summary.json").write_text(json.dumps(dict(candidate_csv_sha256="csv", pilot=True,max_negatives_per_scan=12,manifest_sha256=digest(path),manifest_rows=1)))
                paths.append(path)
                records.append({"subset":f"subset{subset}"})
            out=root/"manifest.csv"
            meta=merge_manifests(paths,out,candidate_sha="csv",candidate_count=10,pilot=True,cap=12)
            self.assertEqual(meta["manifest_rows"],2)
            require_study_manifest(out,records,pilot=True)
            with self.assertRaises(ValueError):
                require_study_manifest(out,records,pilot=False)
            out.write_text("tampered")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                require_study_manifest(out,records,pilot=True)


if __name__ == "__main__":
    unittest.main()
