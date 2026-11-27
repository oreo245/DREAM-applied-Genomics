"""Fast, dependency-free checks of the curated frozen results package."""
import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dream_results import read_scores, render
from helper_scripts.verify_snapshot import verify


class ResultsPackageTests(unittest.TestCase):
    def test_packaged_files_and_complete_tables(self):
        self.assertGreater(verify(ROOT)['files_verified'], 20)

    def test_capped_scope_is_not_complete_test(self):
        self.assertEqual(len(read_scores('capped-test-12')), 7)
        self.assertIn('full uncapped TEST', render(read_scores('capped-test-12'), 'capped-test-12', 'markdown'))

    def test_latest_reference_is_reported(self):
        rows = read_scores('capped-test-12')
        self.assertEqual(max(rows, key=lambda row: float(row['protein_mean']))['model'], 'R0')

    def test_json_round_trip(self):
        rows = read_scores('validation')
        self.assertEqual(json.loads(render(rows, 'validation', 'json'))['models'], rows)

    def test_unsupported_validation_model_fails_explicitly(self):
        run = subprocess.run([sys.executable, str(ROOT / 'dream_results.py'), '--scope', 'validation', '--model', 'R0'], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('absent from this cohort', run.stderr)


if __name__ == '__main__':
    unittest.main()
