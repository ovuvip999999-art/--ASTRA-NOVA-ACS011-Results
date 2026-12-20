
"""ACS benchmark baseline strategies."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


def input_key(inputs: Any) -> str:
    payload = json.dumps(
        inputs,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SQLiteCache:
    """SQLite cache supporting arbitrary-size JSON-compatible results."""

    def __init__(self, database_path: str | Path):
        self.database_path = str(database_path)

        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS results (
                    key TEXT PRIMARY KEY,
                    result TEXT NOT NULL
                )
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database_path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get_with_status(self, key: str) -> tuple[bool, Any]:
        """Return whether a key exists, including stored JSON null values."""
        with self._connect() as db:
            row = db.execute(
                "SELECT result FROM results WHERE key = ?",
                (key,),
            ).fetchone()

        if row is None:
            return False, None

        return True, json.loads(row[0])

    def get(self, key: str) -> Any | None:
        """Backward-compatible lookup API."""
        _, result = self.get_with_status(key)
        return result

    def put(self, key: str, result: Any) -> None:
        encoded = json.dumps(
            result,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO results(key, result) VALUES (?, ?)",
                (key, encoded),
            )


def deterministic_compute(inputs: list[int]) -> int:
    return sum(value * value for value in inputs)


class AlwaysRecompute:
    name = "always_recompute"

    def __init__(self, compute: Callable = deterministic_compute):
        self.compute = compute

    def run(self, inputs: list[int]) -> tuple[Any, str]:
        return self.compute(inputs), "recompute"


class ExactCache:
    name = "exact_cache"

    def __init__(
        self,
        database_path: str | Path,
        compute: Callable = deterministic_compute,
    ):
        self.cache = SQLiteCache(database_path)
        self.compute = compute

    def run(self, inputs: list[int]) -> tuple[Any, str]:
        key = input_key(inputs)
        cached = self.cache.get(key)

        if cached is not None:
            return cached, "reuse"

        result = self.compute(inputs)
        self.cache.put(key, result)
        return result, "recompute"


class AdaptiveACS:
    """Legacy adaptive baseline retained for compatibility."""

    name = "adaptive_acs"

    def __init__(
        self,
        database_path: str | Path,
        compute: Callable = deterministic_compute,
        alpha: float = 0.25,
    ):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        self.cache = SQLiteCache(database_path)
        self.compute = compute
        self.alpha = alpha
        self.compute_cost: float | None = None
        self.lookup_cost: float | None = None
        self.hits = 0
        self.misses = 0

    def _update(self, old: float | None, value: float) -> float:
        if old is None:
            return value
        return self.alpha * value + (1 - self.alpha) * old

    def run(self, inputs: list[int]) -> tuple[Any, str]:
        key = input_key(inputs)

        start = time.perf_counter_ns()
        cached = self.cache.get(key)
        lookup_elapsed = time.perf_counter_ns() - start
        self.lookup_cost = self._update(
            self.lookup_cost, float(lookup_elapsed)
        )

        if cached is not None:
            self.hits += 1
            return cached, "reuse"

        self.misses += 1

        start = time.perf_counter_ns()
        result = self.compute(inputs)
        compute_elapsed = time.perf_counter_ns() - start
        self.compute_cost = self._update(
            self.compute_cost, float(compute_elapsed)
        )

        self.cache.put(key, result)
        return result, "recompute"
