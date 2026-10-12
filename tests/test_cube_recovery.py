"""Interruption handling must preserve evidence and refuse scientific/code failures."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_cube_cohort.py'
spec = importlib.util.spec_from_file_location('cube_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RecoveryTest(unittest.TestCase):
    def test_partial_json_and_log_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp) / 'batch-000'
            batch.mkdir()
            (batch/'result.json').write_text('{"completed":')
            batch.with_suffix('.log').write_text('last successful step')
            self.assertFalse(runner.prepare_batch(batch,[1],42,'A',True))
            archive=Path(tmp)/'interrupted/batch-000-attempt-01'
            self.assertEqual((archive/'partial/result.json').read_text(),'{"completed":')
            self.assertEqual((archive/'output.log').read_text(),'last successful step')
            self.assertFalse(batch.exists())

    def test_code_failure_is_not_silently_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch=Path(tmp)/'batch-000';batch.mkdir()
            (batch/'failure.json').write_text('{"traceback":"invalid action"}')
            with self.assertRaises(RuntimeError):
                runner.prepare_batch(batch,[1],42,'A',True)
            self.assertTrue((batch/'failure.json').exists())

    def test_retry_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch=Path(tmp)/'batch-000'
            for i in range(3):
                batch.mkdir()
                self.assertFalse(runner.prepare_batch(batch,[1],42,'A',True))
            batch.mkdir()
            with self.assertRaises(RuntimeError):
                runner.prepare_batch(batch,[1],42,'A',True)
            self.assertTrue(batch.exists())


if __name__=='__main__':
    unittest.main()
