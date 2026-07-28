"""Deterministic SQS visibility heartbeat and lease-loss handling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from training_worker.ports import ClockPort, QueuePort


class HeartbeatStatus(StrEnum):
    WAITING = "waiting"
    RENEWED = "renewed"
    RETRYING = "retrying"
    LEASE_LOST = "lease-lost"


@dataclass(frozen=True, slots=True)
class HeartbeatPolicy:
    visibility_timeout_seconds: int
    renew_interval_seconds: int
    retry_interval_seconds: int
    max_consecutive_failures: int

    def __post_init__(self) -> None:
        for label, value in {
            "visibility_timeout_seconds": self.visibility_timeout_seconds,
            "renew_interval_seconds": self.renew_interval_seconds,
            "retry_interval_seconds": self.retry_interval_seconds,
            "max_consecutive_failures": self.max_consecutive_failures,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label} must be a positive integer")
        if self.renew_interval_seconds >= self.visibility_timeout_seconds:
            raise ValueError("renew interval must be shorter than the visibility timeout")
        if self.retry_interval_seconds >= self.renew_interval_seconds:
            raise ValueError("retry interval must be shorter than the renew interval")


class LeaseHeartbeat:
    """Renew one receipt; repeated failure permanently invalidates ownership."""

    def __init__(
        self,
        *,
        queue: QueuePort,
        clock: ClockPort,
        receipt_handle: str,
        policy: HeartbeatPolicy,
    ) -> None:
        self._queue = queue
        self._clock = clock
        self._receipt_handle = receipt_handle
        self._policy = policy
        self._next_renewal = clock.monotonic() + policy.renew_interval_seconds
        self._failures = 0
        self._lease_valid = True

    @property
    def lease_valid(self) -> bool:
        return self._lease_valid

    def tick(self) -> HeartbeatStatus:
        if not self._lease_valid:
            return HeartbeatStatus.LEASE_LOST
        now = self._clock.monotonic()
        if now < self._next_renewal:
            return HeartbeatStatus.WAITING
        try:
            self._queue.change_visibility(
                self._receipt_handle,
                timeout_seconds=self._policy.visibility_timeout_seconds,
            )
        except Exception:
            self._failures += 1
            if self._failures >= self._policy.max_consecutive_failures:
                self._lease_valid = False
                return HeartbeatStatus.LEASE_LOST
            self._next_renewal = now + self._policy.retry_interval_seconds
            return HeartbeatStatus.RETRYING
        self._failures = 0
        self._next_renewal = now + self._policy.renew_interval_seconds
        return HeartbeatStatus.RENEWED
