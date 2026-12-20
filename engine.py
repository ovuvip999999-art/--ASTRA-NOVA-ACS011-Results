"""First NOVA baseline: exact reuse or full recomputation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
from .identity import computation_key
from .storage import ResultStore

@dataclass
class RunReport:
    strategy: str
    result: Any
    key: str

class BaselineEngine:
    def __init__(self, store: ResultStore):
        self.store = store

    def run(
        self,
        algorithm_id: str,
        version: str,
        inputs: Any,
        compute: Callable[[Any], Any],
        verify: Callable[[Any, Any], bool] | None = None,
    ) -> RunReport:
        key = computation_key(algorithm_id, version, inputs)
        found, cached = self.store.get(key)
        if found:
            # Exact key match permits reuse only for deterministic, versioned tasks.
            return RunReport("reuse", cached, key)

        result = compute(inputs)
        reference = compute(inputs)
        is_valid = verify(result, reference) if verify else result == reference
        if not is_valid:
            raise RuntimeError("Result verification failed; result not stored")
        self.store.put_verified(key, result, reference)
        return RunReport("recompute", result, key)
