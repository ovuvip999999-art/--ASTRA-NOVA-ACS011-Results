
"""NOVA adaptive engine backed by ACS-011.

The original BaselineEngine remains available and unchanged.
Adaptive caching is explicitly opt-in for deterministic computations.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from benchmarks.ca_acs_011 import RecurrenceAwareACS
from .identity import computation_key


@dataclass
class AdaptiveRunReport:
    strategy: str
    result: Any
    key: str


class AdaptiveEngine:
    """Version-aware, verification-gated ACS-011 integration."""

    def __init__(
        self,
        database_dir: str | Path = "nova-adaptive-cache",
        compute_cost_prior_ns: float = 0.0,
        capacity: int = 256,
    ):
        self.database_dir = Path(database_dir)
        self.compute_cost_prior_ns = compute_cost_prior_ns
        self.capacity = capacity
        self._controllers: dict[
            tuple[str, str], RecurrenceAwareACS
        ] = {}
        self._callable_identities: dict[
            tuple[str, str], tuple[str | None, str | None]
        ] = {}
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def _callable_identity(
        function: Callable | None,
    ) -> str | None:
        """Create a stable fingerprint for a registered callable."""
        if function is None:
            return None

        bound_self = getattr(function, "__self__", None)
        target = getattr(function, "__func__", function)
        code = getattr(target, "__code__", None)

        if code is None:
            return (
                f"callable-object:{type(function).__module__}."
                f"{type(function).__qualname__}:{id(function)}"
            )

        closure = getattr(target, "__closure__", None)

        closure_identity = None
        if closure:
            closure_identity = tuple(
                (
                    type(cell.cell_contents).__module__,
                    type(cell.cell_contents).__qualname__,
                    id(cell.cell_contents),
                )
                for cell in closure
            )

        payload = {
            "module": getattr(target, "__module__", None),
            "qualname": getattr(target, "__qualname__", None),
            "bytecode": code.co_code.hex(),
            "constants": repr(code.co_consts),
            "names": code.co_names,
            "varnames": code.co_varnames,
            "argcount": code.co_argcount,
            "posonlyargcount": code.co_posonlyargcount,
            "kwonlyargcount": code.co_kwonlyargcount,
            "defaults": repr(getattr(target, "__defaults__", None)),
            "kwdefaults": repr(getattr(target, "__kwdefaults__", None)),
            "closure": closure_identity,
            "bound_instance": (
                id(bound_self)
                if bound_self is not None
                else None
            ),
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=repr,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    def _database_path(
        self,
        algorithm_id: str,
        version: str,
    ) -> Path:
        identity = json.dumps(
            [algorithm_id, version],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

        digest = hashlib.sha256(identity).hexdigest()
        return self.database_dir / f"{digest}.sqlite3"

    def _controller(
        self,
        algorithm_id: str,
        version: str,
        compute: Callable[[Any], Any],
        verify: Callable[[Any, Any], bool] | None,
    ) -> RecurrenceAwareACS:
        identity = (algorithm_id, version)

        callable_identity = (
            self._callable_identity(compute),
            self._callable_identity(verify),
        )

        existing_identity = self._callable_identities.get(identity)

        if existing_identity is not None:
            if existing_identity != callable_identity:
                raise ValueError(
                    "A different compute function or verifier was "
                    "registered for this algorithm/version. "
                    "Use a new algorithm version."
                )

            return self._controllers[identity]

        def verified_compute(payload: dict[str, Any]) -> Any:
            inputs = payload["inputs"]

            result = compute(inputs)
            reference = compute(inputs)

            valid = (
                verify(result, reference)
                if verify is not None
                else result == reference
            )

            if not valid:
                raise RuntimeError(
                    "Result verification failed; result not cached"
                )

            try:
                json.dumps(
                    result,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "ACS-011 requires JSON-compatible results"
                ) from error

            return result

        controller = RecurrenceAwareACS(
            database_path=self._database_path(
                algorithm_id,
                version,
            ),
            compute=verified_compute,
            compute_cost_prior_ns=self.compute_cost_prior_ns,
            capacity=self.capacity,
        )

        self._controllers[identity] = controller
        self._callable_identities[identity] = callable_identity

        return controller

    def run(
        self,
        algorithm_id: str,
        version: str,
        inputs: Any,
        compute: Callable[[Any], Any],
        verify: Callable[[Any, Any], bool] | None = None,
        *,
        deterministic: bool = False,
    ) -> AdaptiveRunReport:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "Cannot run a closed adaptive engine"
                )

            key = computation_key(
                algorithm_id,
                version,
                inputs,
            )

            if not deterministic:
                return AdaptiveRunReport(
                    strategy="recompute",
                    result=compute(inputs),
                    key=key,
                )

            controller = self._controller(
                algorithm_id,
                version,
                compute,
                verify,
            )

            payload = {
                "algorithm_id": algorithm_id,
                "version": version,
                "inputs": inputs,
            }

            result, strategy = controller.run(payload)

            return AdaptiveRunReport(
                strategy=strategy,
                result=result,
                key=key,
            )

    def get_diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                f"{algorithm}:{version}": (
                    controller.get_diagnostics()
                )
                for (algorithm, version), controller
                in self._controllers.items()
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return

            try:
                for controller in self._controllers.values():
                    controller.close()
            finally:
                self._closed = True

    def __enter__(self) -> "AdaptiveEngine":
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "Cannot reopen a closed adaptive engine"
                )
            return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()
