"""Model-scoped circuit breaker registry (CLOSED / OPEN / HALF_OPEN)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import threading
import time
from typing import Literal

from pydantic import BaseModel

logger = logging.getLogger("excelrag.circuit_breaker")

CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitBreakerSnapshot(BaseModel):
    """Serializable health snapshot for a single LLM model."""

    model_name: str
    state: CircuitState
    failure_count: int
    failure_threshold: int
    recovery_timeout_seconds: int
    cooldown_remaining_seconds: float
    total_failures: int
    total_successes: int
    last_error_code: str | None = None


@dataclass
class _ModelCircuitEntry:
    model_name: str
    state: CircuitState = "CLOSED"
    failure_count: int = 0
    failure_threshold: int = 3
    recovery_timeout_seconds: int = 60
    opened_at: float | None = None
    last_error_code: str | None = None
    total_failures: int = 0
    total_successes: int = 0
    half_open_in_flight: bool = False


class CircuitBreakerRegistry:
    """Thread-safe registry maintaining independent circuit breakers per model."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _ModelCircuitEntry] = {}

    def _get_or_create(
        self,
        model_name: str,
        *,
        failure_threshold: int,
        recovery_timeout_seconds: int,
    ) -> _ModelCircuitEntry:
        entry = self._entries.get(model_name)
        if entry is None:
            entry = _ModelCircuitEntry(
                model_name=model_name,
                failure_threshold=failure_threshold,
                recovery_timeout_seconds=recovery_timeout_seconds,
            )
            self._entries[model_name] = entry
        else:
            entry.failure_threshold = failure_threshold
            entry.recovery_timeout_seconds = recovery_timeout_seconds
        return entry

    def allow_request(
        self,
        model_name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: int = 60,
    ) -> bool:
        """Return True if a call to model_name is permitted right now."""
        now = time.monotonic()
        with self._lock:
            entry = self._get_or_create(
                model_name,
                failure_threshold=failure_threshold,
                recovery_timeout_seconds=recovery_timeout_seconds,
            )
            if entry.state == "CLOSED":
                return True

            if entry.state == "OPEN":
                assert entry.opened_at is not None
                elapsed = now - entry.opened_at
                if elapsed >= entry.recovery_timeout_seconds:
                    entry.state = "HALF_OPEN"
                    entry.half_open_in_flight = True
                    logger.info(
                        json.dumps(
                            {
                                "event": "excelrag_circuit_breaker",
                                "model": model_name,
                                "transition": "OPEN->HALF_OPEN",
                                "elapsed_s": round(elapsed, 2),
                            }
                        )
                    )
                    return True
                return False

            # HALF_OPEN: allow only one concurrent probe request at a time
            if not entry.half_open_in_flight:
                entry.half_open_in_flight = True
                return True
            return False

    def record_success(self, model_name: str) -> None:
        """Reset failure counters and close circuit on a successful response."""
        with self._lock:
            entry = self._entries.get(model_name)
            if entry is None:
                entry = _ModelCircuitEntry(model_name=model_name)
                self._entries[model_name] = entry
            prev_state = entry.state
            entry.state = "CLOSED"
            entry.failure_count = 0
            entry.opened_at = None
            entry.half_open_in_flight = False
            entry.total_successes += 1
            if prev_state != "CLOSED":
                logger.info(
                    json.dumps(
                        {
                            "event": "excelrag_circuit_breaker",
                            "model": model_name,
                            "transition": f"{prev_state}->CLOSED",
                        }
                    )
                )

    def record_failure(
        self,
        model_name: str,
        *,
        error_code: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: int = 60,
    ) -> CircuitState:
        """Record a transient model failure and open the breaker if threshold reached."""
        now = time.monotonic()
        with self._lock:
            entry = self._get_or_create(
                model_name,
                failure_threshold=failure_threshold,
                recovery_timeout_seconds=recovery_timeout_seconds,
            )
            entry.failure_count += 1
            entry.total_failures += 1
            entry.last_error_code = error_code
            entry.half_open_in_flight = False

            if entry.state == "HALF_OPEN" or entry.failure_count >= failure_threshold:
                prev_state = entry.state
                entry.state = "OPEN"
                entry.opened_at = now
                if prev_state != "OPEN":
                    logger.warning(
                        json.dumps(
                            {
                                "event": "excelrag_circuit_breaker",
                                "model": model_name,
                                "transition": f"{prev_state}->OPEN",
                                "failure_count": entry.failure_count,
                                "error_code": error_code,
                                "recovery_timeout_s": recovery_timeout_seconds,
                            }
                        )
                    )
            return entry.state

    def get_snapshot(
        self,
        model_name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: int = 60,
    ) -> CircuitBreakerSnapshot:
        """Return current state snapshot for model_name without mutating counters."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(model_name)
            if entry is None:
                return CircuitBreakerSnapshot(
                    model_name=model_name,
                    state="CLOSED",
                    failure_count=0,
                    failure_threshold=failure_threshold,
                    recovery_timeout_seconds=recovery_timeout_seconds,
                    cooldown_remaining_seconds=0.0,
                    total_failures=0,
                    total_successes=0,
                )
            cooldown = 0.0
            if entry.state == "OPEN" and entry.opened_at is not None:
                cooldown = max(
                    0.0,
                    round(entry.recovery_timeout_seconds - (now - entry.opened_at), 2),
                )
            return CircuitBreakerSnapshot(
                model_name=entry.model_name,
                state=entry.state,
                failure_count=entry.failure_count,
                failure_threshold=entry.failure_threshold,
                recovery_timeout_seconds=entry.recovery_timeout_seconds,
                cooldown_remaining_seconds=cooldown,
                total_failures=entry.total_failures,
                total_successes=entry.total_successes,
                last_error_code=entry.last_error_code,
            )

    def get_all_snapshots(self) -> list[CircuitBreakerSnapshot]:
        """Return snapshots for all tracked models."""
        with self._lock:
            names = sorted(self._entries.keys())
        return [self.get_snapshot(name) for name in names]

    def clear(self) -> None:
        """Reset all circuit breaker states (used in tests or manual admin reset)."""
        with self._lock:
            self._entries.clear()


_registry = CircuitBreakerRegistry()


def get_circuit_breaker_registry() -> CircuitBreakerRegistry:
    """Return the shared per-model circuit breaker registry."""
    return _registry
