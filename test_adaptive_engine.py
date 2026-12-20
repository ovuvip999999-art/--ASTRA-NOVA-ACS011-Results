
import tempfile
import unittest
from pathlib import Path

from nova.adaptive_engine import AdaptiveEngine, AdaptiveRunReport


class TestAdaptiveEngine(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_engine(self, **options):
        return AdaptiveEngine(
            database_dir=self.database_dir,
            **options,
        )

    def test_nondeterministic_tasks_bypass_cache(self):
        calls = []

        def compute(value):
            calls.append(value)
            return value * 2

        with self.make_engine() as engine:
            first = engine.run("double", "v1", 5, compute)
            second = engine.run("double", "v1", 5, compute)

        self.assertEqual(first.result, 10)
        self.assertEqual(second.result, 10)
        self.assertEqual(first.strategy, "recompute")
        self.assertEqual(second.strategy, "recompute")
        self.assertEqual(len(calls), 2)

    def test_deterministic_computation_can_reuse(self):
        calls = []

        def compute(value):
            calls.append(value)
            return value * 2

        with self.make_engine(compute_cost_prior_ns=10_000_000) as engine:
            first = engine.run("double", "v1", 5, compute, deterministic=True)
            second = engine.run("double", "v1", 5, compute, deterministic=True)

        self.assertEqual(first.result, 10)
        self.assertEqual(second.result, 10)
        self.assertEqual(len(calls), 2)
        self.assertEqual(second.strategy, "session_reuse")

    def test_algorithm_and_version_isolation(self):
        with self.make_engine() as engine:
            a = engine.run("algorithm-a", "v1", 5, lambda x: x + 1, deterministic=True)
            b = engine.run("algorithm-b", "v1", 5, lambda x: x + 2, deterministic=True)
            c = engine.run("algorithm-a", "v2", 5, lambda x: x + 3, deterministic=True)

        self.assertEqual((a.result, b.result, c.result), (6, 7, 8))
        self.assertEqual(len({a.key, b.key, c.key}), 3)

    def test_verification_failure_is_not_cached(self):
        with self.make_engine() as engine:
            with self.assertRaises(RuntimeError):
                engine.run(
                    "bad-compute",
                    "v1",
                    5,
                    lambda x: x,
                    verify=lambda result, reference: False,
                    deterministic=True,
                )

    def test_persistent_reuse_after_reopen(self):
        calls = []

        def compute(value):
            calls.append(value)
            return value * 3

        options = {"compute_cost_prior_ns": 10_000_000}

        first_engine = self.make_engine(**options)
        try:
            first = first_engine.run("triple", "v1", 4, compute, deterministic=True)
            second = first_engine.run("triple", "v1", 4, compute, deterministic=True)

            self.assertEqual(first.result, 12)
            self.assertEqual(second.result, 12)
            self.assertEqual(second.strategy, "session_reuse")
        finally:
            first_engine.close()

        second_engine = self.make_engine(**options)
        try:
            third = second_engine.run("triple", "v1", 4, compute, deterministic=True)

            self.assertEqual(third.result, 12)
            self.assertEqual(third.strategy, "persistent_reuse")
        finally:
            second_engine.close()

        self.assertEqual(len(calls), 2)

    def test_none_result(self):
        with self.make_engine() as engine:
            first = engine.run("none-task", "v1", {"x": 1}, lambda _: None, deterministic=True)
            second = engine.run("none-task", "v1", {"x": 1}, lambda _: None, deterministic=True)

        self.assertIsNone(first.result)
        self.assertIsNone(second.result)

    def test_custom_verifier(self):
        with self.make_engine() as engine:
            report = engine.run(
                "custom-check",
                "v1",
                5,
                lambda x: x + 1,
                verify=lambda result, reference: result == reference,
                deterministic=True,
            )

        self.assertIsInstance(report, AdaptiveRunReport)
        self.assertEqual(report.result, 6)

    def test_closed_engine_rejects_execution(self):
        engine = self.make_engine()
        engine.close()

        with self.assertRaises(RuntimeError):
            engine.run("task", "v1", 1, lambda x: x)


if __name__ == "__main__":
    unittest.main()
