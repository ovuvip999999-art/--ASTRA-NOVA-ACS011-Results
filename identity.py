"""Stable identities for deterministic computations."""
from __future__ import annotations
import hashlib
import json
from typing import Any

def canonical_bytes(value: Any) -> bytes:
    """Serialize JSON-compatible input deterministically."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False
    ).encode("utf-8")

def computation_key(algorithm_id: str, version: str, inputs: Any) -> str:
    if not algorithm_id or not version:
        raise ValueError("algorithm_id and version must be non-empty")
    payload = {
        "algorithm_id": algorithm_id,
        "version": version,
        "inputs": inputs,
    }
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()
