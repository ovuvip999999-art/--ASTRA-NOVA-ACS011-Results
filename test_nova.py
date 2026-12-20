import tempfile
import unittest
from pathlib import Path
from nova.engine import BaselineEngine
from nova.identity import computation_key
from nova.storage import ResultStore

class NovaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.engine = BaselineEngine(ResultStore(Path(self.tmp.name) / "test.sqlite3"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_identity_is_stable(self):
        self.assertEqual(
            computation_key("sum", "1", {"b": 2, "a": 1}),
            computation_key("sum", "1", {"a": 1, "b": 2}),
        )

    def test_version_changes_identity(self):
        self.assertNotEqual(
            computation_key("sum", "1", [1, 2]),
            computation_key("sum", "2", [1, 2]),
        )

    def test_first_run_then_reuse(self):
        calls = {"n": 0}
        def compute(x):
            calls["n"] += 1
            return sum(x)
        first = self.engine.run("sum", "1", [2, 3], compute)
        second = self.engine.run("sum", "1", [2, 3], compute)
        self.assertEqual(first.strategy, "recompute")
        self.assertEqual(second.strategy, "reuse")
        self.assertEqual(first.result, second.result)
        self.assertEqual(calls["n"], 2)  # two calls for initial independent verification

    def test_unverified_result_not_stored(self):
        with self.assertRaises(RuntimeError):
            self.engine.run("bad", "1", [1], lambda x: 999, verify=lambda a, b: False)

if __name__ == "__main__":
    unittest.main()
