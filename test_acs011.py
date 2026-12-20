"""Unit tests for ACS-011 adaptive execution modes and recurrence."""

import tempfile
import unittest
from pathlib import Path

from benchmarks.ca_acs_011 import RecurrenceAwareACS


class ACS011Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.database = Path(self.tmp.name) / "acs011.sqlite3"
        self.calls = []

        def compute(values):
            self.calls.append(list(values))
            return sum(value * value for value in values)

        self.compute = compute

    def tearDown(self):
        self.tmp.cleanup()

    def make_controller(self, **kwargs):
        return RecurrenceAwareACS(
            self.database,
            self.compute,
            compute_cost_prior_ns=10_000_000,
            lookup_cost_prior_ns=1,
            write_cost_prior_ns=1,
            **kwargs,
        )

    def test_first_seen_key_skips_persistent_probe(self):
        controller = self.make_controller()
        try:
            result, action = controller.run([1, 2, 3])
            diagnostics = controller.get_diagnostics()

            self.assertEqual(result, 14)
            self.assertEqual(action, "recompute")
            self.assertEqual(diagnostics["history_first_seen"], 1)
            self.assertEqual(diagnostics["persistent_probe_skips"], 1)
            self.assertEqual(diagnostics["persistent_probes"], 0)
        finally:
            controller.close()

    def test_session_reuse_and_persistent_admission(self):
        controller = self.make_controller()
        try:
            first, first_action = controller.run([2, 3])
            second, second_action = controller.run([2, 3])

            self.assertEqual(first, 13)
            self.assertEqual(second, 13)
            self.assertEqual(first_action, "recompute")
            self.assertEqual(second_action, "session_reuse")
            self.assertEqual(
                controller.get_diagnostics()["persistent_admissions"], 1
            )
        finally:
            controller.close()

    def test_recurrence_survives_controller_restart(self):
        first_controller = self.make_controller()
        try:
            first_controller.run([4, 5])
            first_controller.run([4, 5])
        finally:
            first_controller.close()

        second_controller = self.make_controller()
        try:
            result, action = second_controller.run([4, 5])
            diagnostics = second_controller.get_diagnostics()

            self.assertEqual(result, 41)
            self.assertEqual(action, "persistent_reuse")
            self.assertEqual(diagnostics["history_recurrences"], 1)
            self.assertEqual(diagnostics["persistent_hits"], 1)
        finally:
            second_controller.close()

    def test_different_key_never_reuses_other_key_result(self):
        controller = self.make_controller()
        try:
            first, _ = controller.run([1, 2])
            second, action = controller.run([1, 3])

            self.assertEqual(first, 5)
            self.assertEqual(second, 10)
            self.assertEqual(action, "recompute")
            self.assertEqual(len(self.calls), 2)
        finally:
            controller.close()

    def test_unique_keys_are_recorded_independently(self):
        controller = self.make_controller()
        try:
            for value in range(10):
                result, action = controller.run([value, value + 1])
                self.assertEqual(
                    result, value * value + (value + 1) ** 2
                )
                self.assertEqual(action, "recompute")

            diagnostics = controller.get_diagnostics()
            self.assertEqual(diagnostics["history_first_seen"], 10)
            self.assertEqual(diagnostics["persistent_probes"], 0)
        finally:
            controller.close()

    def test_repeated_key_is_detected_after_session_eviction(self):
        controller = self.make_controller(capacity=1)
        try:
            controller.run([10])
            controller.run([10])  # Admit the result to SQLite.
            controller.run([20])  # Evict [10] from session memory.

            result, action = controller.run([10])

            self.assertEqual(result, 100)
            self.assertEqual(action, "persistent_reuse")
            self.assertEqual(
                controller.get_diagnostics()["history_recurrences"], 1
            )
        finally:
            controller.close()

    def test_cheap_computation_bypasses_key_and_sqlite(self):
        controller = RecurrenceAwareACS(
            self.database,
            self.compute,
            compute_cost_prior_ns=2_500,
        )
        try:
            first, first_action = controller.run([3, 4])
            second, second_action = controller.run([3, 4])
            diagnostics = controller.get_diagnostics()

            self.assertEqual((first, second), (25, 25))
            self.assertEqual(first_action, "recompute")
            self.assertEqual(second_action, "recompute")
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(diagnostics["low_cost_bypass_requests"], 2)
            self.assertEqual(diagnostics["key_generation_ns"], 0)
            self.assertFalse(diagnostics["storage_initialized"])
            self.assertFalse(self.database.exists())
        finally:
            controller.close()

    def test_medium_computation_uses_session_cache_without_sqlite(self):
        controller = RecurrenceAwareACS(
            self.database,
            self.compute,
            compute_cost_prior_ns=300_000,
        )
        try:
            first, first_action = controller.run([3, 4])
            second, second_action = controller.run([3, 4])
            diagnostics = controller.get_diagnostics()

            self.assertEqual(first, 25)
            self.assertEqual(second, 25)
            self.assertEqual(first_action, "recompute")
            self.assertEqual(second_action, "session_reuse")
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(diagnostics["session_only_requests"], 2)
            self.assertFalse(diagnostics["storage_initialized"])
            self.assertFalse(self.database.exists())
        finally:
            controller.close()

    def test_unknown_cost_starts_direct_then_adapts_to_session_mode(self):
        controller = RecurrenceAwareACS(
            self.database,
            self.compute,
            compute_cost_prior_ns=0,
        )
        try:
            controller.run([5, 6])
            first_diagnostics = controller.get_diagnostics()
            self.assertEqual(first_diagnostics["execution_mode"], "direct")

            controller.run([5, 6])
            diagnostics = controller.get_diagnostics()

            # The small computation remains direct; it never opens SQLite.
            self.assertEqual(diagnostics["low_cost_bypass_requests"], 2)
            self.assertFalse(diagnostics["storage_initialized"])
        finally:
            controller.close()


if __name__ == "__main__":
    unittest.main()
