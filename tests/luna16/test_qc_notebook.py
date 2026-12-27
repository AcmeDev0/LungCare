"""Ensure the portable notebook actually carries the tested repository source."""
import ast
import base64
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class NotebookTests(unittest.TestCase):
    def test_code_compiles_and_snapshots_match(self):
        notebook = json.loads((ROOT / 'notebooks/luna16_preprocessing_qc.ipynb').read_text(encoding='utf-8'))
        payload = None
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            compile(source, '<notebook-cell>', 'exec')
            self.assertEqual(cell['outputs'], [])
            tree = ast.parse(source)
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PAYLOAD' for t in node.targets):
                    payload = ast.literal_eval(node.value)
        self.assertIsNotNone(payload)
        for name, relative in [('preprocessing_qc.py', 'src/luna16/preprocessing_qc.py'),
                               ('test_preprocessing_qc.py', 'tests/luna16/test_preprocessing_qc.py')]:
            self.assertEqual(base64.b64decode(payload[name]).decode(), (ROOT / relative).read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
