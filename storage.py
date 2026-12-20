
"""Local SQLite store for verified deterministic results.

Connections are explicitly closed after every operation.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class ResultStore:
    def __init__(self, path: str | Path = "nova-results.sqlite3"):
        self.path = str(path)

        with self._connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS results (
                    key TEXT PRIMARY KEY,
                    result_json TEXT NOT NULL
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Manage transaction and guarantee connection closure."""
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, key: str) -> tuple[bool, Any]:
        with self._connection() as db:
            row = db.execute(
                "SELECT result_json FROM results WHERE key = ?",
                (key,),
            ).fetchone()

        if row is None:
            return False, None

        return True, json.loads(row[0])

    def put_verified(
        self,
        key: str,
        result: Any,
        reference: Any,
    ) -> None:
        if result != reference:
            raise ValueError(
                "Refusing to store an unverified result"
            )

        encoded = json.dumps(
            result,
            sort_keys=True,
            separators=(",", ":"),
        )

        with self._connection() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO results(key, result_json)
                VALUES (?, ?)
                """,
                (key, encoded),
            )
