"""Offline invariants and optional numerical tests, also run inside Colab."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

from luna16.preprocessing_qc import (
    PatchSpec, reference_relation, select_examples, verify_report, synthetic_checks,
    physical_patch, intensity_summary,
    run_qc, sha256_file,
)


class SpecificationTests(unittest.TestCase):
    def test_even_and_odd_center_and_field_of_view(self):
        for n in (63, 64):
            spec = PatchSpec((n, n, n), (0.7, 1.3, 2.5))
            g = spec.geometry((10, -20, 30))
            for axis in range(3):
                self.assertAlmostEqual(g['origin_xyz'][axis] +
                    g['center_continuous_index_xyz'][axis] * spec.spacing_xyz_mm[axis], (10, -20, 30)[axis])
                self.assertAlmostEqual(g['voxel_support_fov_mm'][axis], n * spec.spacing_xyz_mm[axis])
                self.assertAlmostEqual(g['first_last_center_span_mm'][axis], (n-1) * spec.spacing_xyz_mm[axis])
            self.assertFalse(g['training_ready'])

    def test_invalid_spec_and_center(self):
        for dims, spacing in [((0, 64, 64), (1, 1, 1)), ((64, 64, 64), (1, 0, 1)),
                              ((64, 64, 64), (1, math.nan, 1))]:
            with self.assertRaises(ValueError):
                PatchSpec(dims, spacing)
        with self.assertRaises(ValueError):
            PatchSpec().geometry((math.inf, 0, 0))

    def test_reference_distance_and_multiple_matches(self):
        refs = [{'annotation_row': 2, 'coordX': 0, 'coordY': 0, 'coordZ': 0, 'diameter_mm': 10},
                {'annotation_row': 3, 'coordX': 3, 'coordY': 0, 'coordZ': 0, 'diameter_mm': 8}]
        result = reference_relation((3, 4, 0), refs)
        self.assertEqual(result['reference_radius_matches'], 2)
        self.assertEqual(result['nearest_annotation_row'], 3)
        self.assertEqual(result['nearest_distance_mm'], 4)
        self.assertEqual(result['nearest_distance_over_radius'], 1)
        self.assertIsNone(reference_relation((0, 0, 0), [])['nearest_distance_mm'])

    def test_bad_reference_fails(self):
        with self.assertRaises(ValueError):
            reference_relation((0, 0, 0), [{'annotation_row': 2, 'coordX': 0,
                'coordY': 0, 'coordZ': 0, 'diameter_mm': -1}])

    def test_selection_is_stable_and_spans_scans_per_label(self):
        rows = [{'seriesuid': str(scan), 'class': label, 'source_row': 2+scan*20+label*5+j}
                for scan in range(10) for label in (0, 1) for j in range(4)]
        selected = select_examples(rows, 3, 42)
        self.assertEqual(selected, select_examples(list(reversed(rows)), 3, 42))
        self.assertEqual(len(selected), 6)
        identities = [(r['seriesuid'], r['class']) for r in rows if r['source_row'] in selected]
        self.assertEqual(len(set(identities)), 6)

    def test_report_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('a.json', '{}')
                z.writestr('report_checksums.json', json.dumps({'a.json': hashlib.sha256(b'wrong').hexdigest()}))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify_report(path)


NUMERICAL = all(importlib.util.find_spec(m) is not None for m in ('numpy', 'SimpleITK'))


@unittest.skipUnless(NUMERICAL, 'NumPy and SimpleITK required; mandatory tests in Colab')
class NumericalTests(unittest.TestCase):
    def test_physical_ramp_resampling_and_boundaries(self):
        self.assertEqual(synthetic_checks()['status'], 'passed')

    def test_all_nonfinite_values_are_reported(self):
        import numpy as np
        result = intensity_summary(np.full((2, 2, 2), np.nan))
        self.assertEqual(result['nonfinite_voxels'], 8)
        self.assertIsNone(result['exact_min'])
        self.assertEqual(result['sample_count'], 0)

    def test_constant_values_and_fully_outside_patch(self):
        import numpy as np
        import SimpleITK as sitk
        image = sitk.GetImageFromArray(np.full((20, 20, 20), 17, dtype=np.int16))
        values, valid, _ = physical_patch(image, (10., 10., 10.), PatchSpec((4, 4, 4)))
        self.assertTrue(valid.all())
        np.testing.assert_equal(values, 17)
        values, valid, meta = physical_patch(image, (100., 100., 100.), PatchSpec((4, 4, 4)))
        self.assertFalse(valid.any())
        self.assertTrue(np.isnan(values).all())
        self.assertEqual(meta['outside_source_center_bounds_fraction'], 1.)


@unittest.skipUnless(NUMERICAL and all(importlib.util.find_spec(m) is not None
                    for m in ('pandas', 'matplotlib')), 'Full scientific stack required')
class IntegrationTests(unittest.TestCase):
    def test_tiny_dataset_completes_without_relabelling_or_training_claims(self):
        import numpy as np
        import pandas as pd
        import SimpleITK as sitk
        import matplotlib
        matplotlib.use('Agg')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'; subset = data / 'subset0'; subset.mkdir(parents=True)
            archives = root / 'archives'; archives.mkdir()
            image = sitk.GetImageFromArray(np.full((32, 32, 32), -800, dtype=np.int16))
            header = subset / 'synthetic.mhd'
            sitk.WriteImage(image, str(header), False)
            with zipfile.ZipFile(archives / 'subset0.zip', 'w') as z:
                for file in subset.iterdir():
                    z.write(file, 'subset0/' + file.name)
            pd.DataFrame([dict(seriesuid='synthetic', coordX=16, coordY=16, coordZ=16,
                               diameter_mm=6)]).to_csv(archives / 'annotations.csv', index=False)
            scan = dict(seriesuid='synthetic', subset=0, mhd_sha256=sha256_file(header),
                        size_xyz=str(image.GetSize()), spacing_xyz=str(image.GetSpacing()),
                        origin_xyz=str(image.GetOrigin()), direction=str(image.GetDirection()))
            rows = [dict(source_row=n, seriesuid='synthetic', subset=0, outer_fold=0,
                         coordX=x, coordY=x, coordZ=x, index_x=x, index_y=x, index_z=x,
                         **{'class': label}) for n, x, label in [(2, 16., 1), (3, 3., 0)]]
            content = {'scan_manifest.csv': pd.DataFrame([scan]).to_csv(index=False).encode(),
                       'candidate_manifest_inspected.csv': pd.DataFrame(rows).to_csv(index=False).encode(),
                       'join_report.json': b'{"scope":"partial_inspection"}',
                       'annotation_summary.json': json.dumps({'sha256': sha256_file(archives / 'annotations.csv')}).encode(),
                       'download_integrity.json': json.dumps([{'name': 'subset0.zip',
                           'sha256': sha256_file(archives / 'subset0.zip')}]).encode(),
                       'visual_inspection_samples.json': b'[]'}
            report = root / 'report.zip'
            with zipfile.ZipFile(report, 'w') as z:
                for name, value in content.items():
                    z.writestr(name, value)
                z.writestr('report_checksums.json', json.dumps({n: hashlib.sha256(v).hexdigest()
                                                              for n, v in content.items()}))
            summary = run_qc(report, data, archives, root / 'out', scans_per_label=1)
            self.assertEqual(summary['candidate_rows'], 2)
            self.assertEqual(summary['rendered_examples'], 2)
            self.assertEqual(summary['candidate_labels_changed'], 0)
            self.assertFalse(summary['training_ready'])
            self.assertEqual(summary['positive_candidates_outside_all_reference_radii'], 0)
            self.assertEqual(len(list((root / 'out').glob('candidate_*.png'))), 2)


if __name__ == '__main__':
    unittest.main()
