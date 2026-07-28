from __future__ import annotations

import pytest
from conftest import FakeClock, FakeQueue

from training_worker.heartbeat import (
    HeartbeatPolicy,
    HeartbeatStatus,
    LeaseHeartbeat,
)


def policy() -> HeartbeatPolicy:
    return HeartbeatPolicy(
        visibility_timeout_seconds=30,
        renew_interval_seconds=10,
        retry_interval_seconds=2,
        max_consecutive_failures=2,
    )


def test_heartbeat_renews_before_visibility_expiry() -> None:
    queue = FakeQueue()
    clock = FakeClock()
    heartbeat = LeaseHeartbeat(
        queue=queue,
        clock=clock,
        receipt_handle="receipt-1",
        policy=policy(),
    )

    assert heartbeat.tick() is HeartbeatStatus.WAITING
    clock.advance(10)
    assert heartbeat.tick() is HeartbeatStatus.RENEWED
    assert queue.visibility_calls == [("receipt-1", 30)]
    assert heartbeat.lease_valid


def test_repeated_visibility_failure_permanently_loses_lease() -> None:
    queue = FakeQueue()
    queue.visibility_failures = 2
    clock = FakeClock()
    heartbeat = LeaseHeartbeat(
        queue=queue,
        clock=clock,
        receipt_handle="receipt-1",
        policy=policy(),
    )

    clock.advance(10)
    assert heartbeat.tick() is HeartbeatStatus.RETRYING
    clock.advance(2)
    assert heartbeat.tick() is HeartbeatStatus.LEASE_LOST
    assert not heartbeat.lease_valid
    assert heartbeat.tick() is HeartbeatStatus.LEASE_LOST


def test_heartbeat_policy_rejects_unsafe_schedule() -> None:
    with pytest.raises(ValueError, match="renew interval"):
        HeartbeatPolicy(
            visibility_timeout_seconds=30,
            renew_interval_seconds=30,
            retry_interval_seconds=2,
            max_consecutive_failures=2,
        )
    with pytest.raises(ValueError, match="retry interval"):
        HeartbeatPolicy(
            visibility_timeout_seconds=30,
            renew_interval_seconds=10,
            retry_interval_seconds=10,
            max_consecutive_failures=2,
        )
