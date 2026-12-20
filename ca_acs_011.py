
"""ACS-011: Recurrence-aware adaptive computation selection."""

from __future__ import annotations

import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Callable

from benchmarks.baselines import SQLiteCache, input_key


class RecurrenceAwareACS:
    """Select direct, session-only, or persistent reuse using cost estimates."""

    name = "ca_acs_v6_recurrence_aware"

    def __init__(
        self,
        database_path: str | Path,
        compute: Callable[[Any], Any],
        compute_cost_prior_ns: float = 0.0,
        capacity: int = 256,
        reuse_horizon: int = 8,
        admission_margin: float = 0.20,
        probe_margin: float = 1.15,
        lookup_cost_prior_ns: float = 3_000_000.0,
        write_cost_prior_ns: float = 7_000_000.0,
        minimum_compute_cost_ns: float = 50_000.0,
    ):
        self.database_path = str(database_path)
        self.compute = compute

        self.capacity = max(1, int(capacity))
        self.reuse_horizon = max(1, int(reuse_horizon))
        self.admission_margin = max(0.0, float(admission_margin))
        self.probe_margin = max(1.0, float(probe_margin))
        self.minimum_compute_cost_ns = max(
            0.0, float(minimum_compute_cost_ns)
        )

        self.candidates: OrderedDict[str, Any] = OrderedDict()
        self.persisted_keys: set[str] = set()

        self.compute_cost_ns = max(0.0, float(compute_cost_prior_ns))
        self.lookup_cost_ns = max(0.0, float(lookup_cost_prior_ns))
        self.write_cost_ns = max(0.0, float(write_cost_prior_ns))
        self.alpha = 0.20

        self._closed = False
        self._lock = threading.RLock()

        self.cache: SQLiteCache | None = None
        self._history_db: sqlite3.Connection | None = None
        self._storage_initialized = False
        self._history_counts: dict[str, int] = {}
        self._history_pending: dict[str, int] = {}

        self.diagnostics = {
            "requests": 0,
            "computations": 0,
            "session_hits": 0,
            "persistent_hits": 0,
            "persistent_misses": 0,
            "persistent_probes": 0,
            "persistent_probe_skips": 0,
            "persistent_admissions": 0,
            "admission_skips": 0,
            "candidate_misses": 0,
            "history_first_seen": 0,
            "history_recurrences": 0,
            "history_updates": 0,
            "recurrence_probes": 0,
            "recurrence_probe_misses": 0,
            "evictions": 0,
            "key_generation_ns": 0,
            "candidate_lookup_ns": 0,
            "history_lookup_update_ns": 0,
            "history_load_ns": 0,
            "controller_setup_ns": 0,
            "persistent_lookup_ns": 0,
            "persistent_write_ns": 0,
            "compute_ns": 0,
            "history_flush_ns": 0,
            "low_cost_bypass_requests": 0,
            "session_only_requests": 0,
            "storage_initializations": 0,
        }

        setup_start = perf_counter_ns()
        if self._execution_mode() == "persistent":
            self._ensure_storage()
        self.diagnostics["controller_setup_ns"] += (
            perf_counter_ns() - setup_start
        )

    def _persistent_threshold_ns(self) -> float:
        probe_threshold = self.lookup_cost_ns * self.probe_margin
        admission_threshold = (
            self.lookup_cost_ns
            + self.write_cost_ns
            * (1.0 + self.admission_margin)
            / self.reuse_horizon
        )
        return max(probe_threshold, admission_threshold)

    def _execution_mode(self) -> str:
        estimate = self.compute_cost_ns

        if estimate <= 0 or estimate < self.minimum_compute_cost_ns:
            return "direct"

        if estimate >= self._persistent_threshold_ns():
            return "persistent"

        return "session"

    def _ensure_storage(self) -> None:
        if self._storage_initialized:
            return

        database = Path(self.database_path)
        database.parent.mkdir(parents=True, exist_ok=True)

        cache = None
        history_db = None
        load_start = perf_counter_ns()

        try:
            cache = SQLiteCache(self.database_path)
            history_db = sqlite3.connect(self.database_path)

            with history_db:
                history_db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS recurrence_history (
                        key TEXT PRIMARY KEY,
                        seen_count INTEGER NOT NULL
                            CHECK(seen_count >= 1)
                    )
                    """
                )

            rows = history_db.execute(
                "SELECT key, seen_count FROM recurrence_history"
            )

            history_counts = {
                str(key): int(count)
                for key, count in rows
            }

        except Exception:
            if history_db is not None:
                history_db.close()

            if cache is not None:
                close_method = getattr(cache, "close", None)
                if callable(close_method):
                    close_method()

            raise

        self.cache = cache
        self._history_db = history_db
        self._history_counts = history_counts
        self._storage_initialized = True

        self.diagnostics["history_load_ns"] += (
            perf_counter_ns() - load_start
        )
        self.diagnostics["storage_initializations"] += 1

    def _update(self, old: float, new: float) -> float:
        if old <= 0:
            return new

        return (1.0 - self.alpha) * old + self.alpha * new

    def _observe_key(self, key: str) -> int:
        previous = self._history_counts.get(key, 0)

        self._history_counts[key] = previous + 1
        self._history_pending[key] = (
            self._history_pending.get(key, 0) + 1
        )

        return previous

    def _flush_history(self) -> None:
        if not self._history_pending:
            return

        if self._history_db is None:
            raise RuntimeError("History pending without an open database")

        rows = list(self._history_pending.items())

        with self._history_db:
            self._history_db.executemany(
                """
                INSERT INTO recurrence_history(key, seen_count)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    seen_count = seen_count + excluded.seen_count
                """,
                rows,
            )

        self._history_pending.clear()

    def _remember(self, key: str, result: Any) -> None:
        self.candidates[key] = result
        self.candidates.move_to_end(key)

        while len(self.candidates) > self.capacity:
            self.candidates.popitem(last=False)
            self.diagnostics["evictions"] += 1

    def _should_probe(self, prior_observations: int) -> bool:
        if prior_observations <= 0 or self.compute_cost_ns <= 0:
            return False

        return (
            self.compute_cost_ns
            > self.lookup_cost_ns * self.probe_margin
        )

    def _should_admit(self) -> bool:
        expected_saving = self.reuse_horizon * max(
            0.0,
            self.compute_cost_ns - self.lookup_cost_ns,
        )

        required_cost = self.write_cost_ns * (
            1.0 + self.admission_margin
        )

        return expected_saving > required_cost

    def _compute_direct(self, inputs: Any):
        start = perf_counter_ns()
        result = self.compute(inputs)
        elapsed = perf_counter_ns() - start

        self.diagnostics["compute_ns"] += elapsed
        self.diagnostics["computations"] += 1
        self.diagnostics["low_cost_bypass_requests"] += 1

        self.compute_cost_ns = max(
            self.compute_cost_ns,
            float(elapsed),
        )

        return result, "recompute"

    def run(self, inputs: Any):
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot run a closed ACS controller")

            self.diagnostics["requests"] += 1
            mode = self._execution_mode()

            if mode == "direct":
                return self._compute_direct(inputs)

            if mode == "persistent" and not self._storage_initialized:
                setup_start = perf_counter_ns()
                self._ensure_storage()
                self.diagnostics["controller_setup_ns"] += (
                    perf_counter_ns() - setup_start
                )

            if mode == "session":
                self.diagnostics["session_only_requests"] += 1

            start = perf_counter_ns()
            key = input_key(inputs)
            self.diagnostics["key_generation_ns"] += (
                perf_counter_ns() - start
            )

            start = perf_counter_ns()

            if key in self.candidates:
                result = self.candidates[key]
                self.candidates.move_to_end(key)

                self.diagnostics["candidate_lookup_ns"] += (
                    perf_counter_ns() - start
                )
                self.diagnostics["session_hits"] += 1

                if mode == "session":
                    self.diagnostics["admission_skips"] += 1

                elif key not in self.persisted_keys:
                    if self._should_admit():
                        if self.cache is None:
                            raise RuntimeError(
                                "Persistent cache is not initialized"
                            )

                        write_start = perf_counter_ns()
                        self.cache.put(key, result)
                        elapsed = perf_counter_ns() - write_start

                        self.diagnostics["persistent_write_ns"] += elapsed
                        self.diagnostics["persistent_admissions"] += 1

                        self.write_cost_ns = self._update(
                            self.write_cost_ns,
                            float(elapsed),
                        )

                        self.persisted_keys.add(key)

                    else:
                        self.diagnostics["admission_skips"] += 1

                return result, "session_reuse"

            self.diagnostics["candidate_lookup_ns"] += (
                perf_counter_ns() - start
            )
            self.diagnostics["candidate_misses"] += 1

            if mode == "session":
                self.diagnostics["persistent_probe_skips"] += 1
                result = self._compute_and_remember(inputs, key)
                return result, "recompute"

            start = perf_counter_ns()
            prior_observations = self._observe_key(key)
            self.diagnostics["history_lookup_update_ns"] += (
                perf_counter_ns() - start
            )
            self.diagnostics["history_updates"] += 1

            if prior_observations:
                self.diagnostics["history_recurrences"] += 1
            else:
                self.diagnostics["history_first_seen"] += 1

            if self._should_probe(prior_observations):
                if self.cache is None:
                    raise RuntimeError("Persistent cache is not initialized")

                self.diagnostics["persistent_probes"] += 1
                self.diagnostics["recurrence_probes"] += 1

                start = perf_counter_ns()
                found, cached = self.cache.get_with_status(key)
                lookup_elapsed = perf_counter_ns() - start

                self.diagnostics["persistent_lookup_ns"] += lookup_elapsed
                self.lookup_cost_ns = self._update(
                    self.lookup_cost_ns,
                    float(lookup_elapsed),
                )

                if found:
                    self.diagnostics["persistent_hits"] += 1
                    self.persisted_keys.add(key)
                    self._remember(key, cached)
                    return cached, "persistent_reuse"

                self.diagnostics["persistent_misses"] += 1
                self.diagnostics["recurrence_probe_misses"] += 1

            else:
                self.diagnostics["persistent_probe_skips"] += 1

            result = self._compute_and_remember(inputs, key)
            return result, "recompute"

    def _compute_and_remember(self, inputs: Any, key: str):
        start = perf_counter_ns()
        result = self.compute(inputs)
        compute_elapsed = perf_counter_ns() - start

        self.diagnostics["compute_ns"] += compute_elapsed
        self.diagnostics["computations"] += 1

        self.compute_cost_ns = self._update(
            self.compute_cost_ns,
            float(compute_elapsed),
        )

        self._remember(key, result)
        return result

    def get_diagnostics(self):
        with self._lock:
            data = dict(self.diagnostics)
            data.update({
                "candidate_entries": len(self.candidates),
                "persisted_keys": len(self.persisted_keys),
                "pending_history_keys": len(self._history_pending),
                "loaded_history_keys": len(self._history_counts),
                "estimated_compute_cost_ns": self.compute_cost_ns,
                "estimated_lookup_cost_ns": self.lookup_cost_ns,
                "estimated_write_cost_ns": self.write_cost_ns,
                "minimum_compute_cost_ns": self.minimum_compute_cost_ns,
                "persistent_mode_threshold_ns": self._persistent_threshold_ns(),
                "execution_mode": self._execution_mode(),
                "storage_initialized": self._storage_initialized,
            })

            return data

    def close(self):
        with self._lock:
            if self._closed:
                return

            try:
                if self._storage_initialized:
                    start = perf_counter_ns()
                    self._flush_history()
                    self.diagnostics["history_flush_ns"] += (
                        perf_counter_ns() - start
                    )

            finally:
                try:
                    if self._history_db is not None:
                        self._history_db.close()

                finally:
                    try:
                        if self.cache is not None:
                            method = getattr(self.cache, "close", None)
                            if callable(method):
                                method()

                    finally:
                        self._closed = True
