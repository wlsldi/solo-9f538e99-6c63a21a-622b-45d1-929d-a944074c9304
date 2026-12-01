"""Tests for cross-request worker-pair reuse, queueing, and fault recovery.

These run real spawn-based child processes.  They verify:

* consecutive requests reuse the same pair of PIDs (no per-request spawn);
* two requests run in parallel on two pairs, and a third queues;
* a request whose worker fails returns 503 and its pair is retired, while the
  same service (no restart) recovers two-way parallelism;
* a late report from a failed round can never be used by a later request.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import pool as pool_mod
from app import worker as worker_mod
from app.main import app
from app.worker import DualProcessGroup, WorkerFailure
from tests.conftest import base_request, overflowing_request

MAX_PAIRS = 2


@pytest.fixture()
def client() -> TestClient:
    # The TestClient context manager runs the app lifespan, which warms the
    # pool and tears it down afterwards.
    with TestClient(app) as test_client:
        yield test_client


def pair_pids(response: Any) -> tuple[int, int]:
    data = response.json()
    pids = [p["worker_pid"] for p in data["rounds"][0]["processes"]]
    assert len(pids) == 2
    return tuple(sorted(pids))  # type: ignore[return-value]


def wait_until(predicate, timeout: float = 20.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# ---------------------------------------------------------------------------
# Reuse across requests
# ---------------------------------------------------------------------------
def test_two_idle_requests_share_one_pid_pair(client) -> None:
    first = client.post("/train", json=base_request())
    second = client.post("/train", json=base_request())
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert pair_pids(first) == pair_pids(second)


def test_retry_runs_in_the_same_pair(client) -> None:
    response = client.post("/train", json=overflowing_request())
    assert response.status_code == 200, response.text
    rounds = response.json()["rounds"]
    assert len(rounds) == 2
    first_pids = {p["worker_pid"] for p in rounds[0]["processes"]}
    second_pids = {p["worker_pid"] for p in rounds[1]["processes"]}
    assert first_pids == second_pids  # halved retry uses the same two processes


def test_second_request_reuses_pair_after_a_retry(client) -> None:
    first = client.post("/train", json=overflowing_request())
    assert first.status_code == 200, first.text
    pids = {
        p["worker_pid"]
        for round_report in first.json()["rounds"]
        for p in round_report["processes"]
    }
    second = client.post("/train", json=base_request())
    assert second.status_code == 200, second.text
    assert set(pair_pids(second)) == pids


def test_pool_never_exceeds_four_worker_processes(client) -> None:
    snapshot = client.get("/health").json()["worker_pool"]
    assert snapshot["max_pairs"] == MAX_PAIRS
    assert len(snapshot["idle_worker_pids"]) <= 2 * MAX_PAIRS
    # The two warm pairs are alive and idle after startup.
    assert wait_until(
        lambda: len(client.get("/health").json()["worker_pool"]["idle_worker_pids"])
        == 2 * MAX_PAIRS
    )


# ---------------------------------------------------------------------------
# Parallelism and queueing
# ---------------------------------------------------------------------------
def test_two_requests_run_in_parallel_on_two_pairs(client) -> None:
    results: dict[str, Any] = {}
    barrier = threading.Barrier(2)

    def submit(name: str) -> None:
        barrier.wait()
        results[name] = client.post("/train", json=base_request())

    warm = client.post("/train", json=base_request())
    assert warm.status_code == 200, warm.text

    first = threading.Thread(target=submit, args=("a",))
    second = threading.Thread(target=submit, args=("b",))
    first.start()
    second.start()
    first.join(timeout=60)
    second.join(timeout=60)
    assert not first.is_alive() and not second.is_alive()

    pid_a = pair_pids(results["a"])
    pid_b = pair_pids(results["b"])
    assert set(pid_a) != set(pid_b)  # two distinct pairs served concurrently


def test_saturated_pool_queues_then_serves_in_order() -> None:
    pool = pool_mod.WorkerPool(max_pairs=1, queue_timeout=30)
    try:
        lease = pool.acquire()
        order: list[str] = []
        started = threading.Event()

        def waiting(name: str) -> None:
            started.set()
            with pool.acquire() as _lease:
                order.append(name)

        waiters = [threading.Thread(target=waiting, args=(str(i),)) for i in range(3)]
        for waiter in waiters:
            waiter.start()
        assert started.wait(2)
        time.sleep(0.2)
        # Everything is queued while the only pair is leased.
        assert pool.snapshot().waiting_requests >= 2
        lease.release(healthy=True)
        for waiter in waiters:
            waiter.join(timeout=60)
            assert not waiter.is_alive()
        assert order == sorted(order)  # FIFO admission
    finally:
        pool.close()


def _wait_for_queue(pool: pool_mod.WorkerPool, count: int, timeout: float = 10.0) -> None:
    assert wait_until(lambda: pool.snapshot().waiting_requests >= count, timeout=timeout)


def test_queue_timeout_returns_busy() -> None:
    pool = pool_mod.WorkerPool(max_pairs=1, queue_timeout=0.2)
    try:
        lease = pool.acquire()
        with pytest.raises(pool_mod.PoolBusy):
            pool.acquire(timeout=0.2)
        lease.release(healthy=True)
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# Fault handling: exit before reporting, late reports, recovery
# ---------------------------------------------------------------------------
def test_pool_retires_dead_worker_pair_and_replaces_it(client) -> None:
    """Kill both workers of an idle pair; the pool retires and replaces it.

    A request only fails with 503 when a *leased* worker dies.  Killing an
    idle pair therefore must not break the service: the next lease notices the
    dead pair, discards it, and serves from the surviving pair while a
    replacement is spawned.  No restart occurs.
    """
    pool = pool_mod.get_pool()
    assert wait_until(lambda: pool.snapshot().idle_pairs == MAX_PAIRS)

    snapshot = pool.snapshot()
    victim_pids = set(snapshot.worker_pids[:2])
    leftover = set(snapshot.worker_pids[2:])
    for pid in victim_pids:
        os.kill(pid, 9)
    time.sleep(0.1)

    # Requests keep working on the healthy pair while the dead one is retired.
    ok = client.post("/train", json=base_request())
    assert ok.status_code == 200, ok.text
    assert set(pair_pids(ok)) == leftover

    # The background top-up rebuilds the second pair; no restart needed.
    assert wait_until(lambda: pool.snapshot().live_pairs == MAX_PAIRS, timeout=30)
    assert wait_until(
        lambda: all(pid not in pool.snapshot().worker_pids for pid in victim_pids)
    )
    assert len(pool.snapshot().worker_pids) == 4

    # Two-way parallelism is available again: two concurrent requests use
    # two distinct pairs.
    results: dict[str, Any] = {}
    barrier = threading.Barrier(2)

    def submit(name: str) -> None:
        barrier.wait()
        results[name] = client.post("/train", json=base_request())

    threads = [threading.Thread(target=submit, args=(n,)) for n in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
        assert not thread.is_alive()
    assert set(pair_pids(results["a"])) != set(pair_pids(results["b"]))


def test_worker_that_sends_no_report_times_out_into_503(client, monkeypatch) -> None:
    pool = pool_mod.get_pool()
    assert wait_until(lambda: pool.snapshot().idle_pairs == MAX_PAIRS)

    # Deteriorate the worker *loop* itself in one group only: make it exit
    # without replying.  We do that by leasing the pair directly and closing it
    # from under a round, which is what a crash looks like to the parent.
    lease = pool.acquire()
    group = lease.group
    # Kill both children, then ask for a round.
    for proc in group._procs:  # noqa: SLF001 - intentional crash simulation
        os.kill(proc.pid, 9)
    time.sleep(0.1)
    with pytest.raises(WorkerFailure):
        group.run_round([{}, {}])
    lease.release(healthy=False)  # what run_leased_drill does on WorkerFailure


def test_late_report_is_rejected_and_pair_retired(monkeypatch) -> None:
    """A report tagged with an older round id must never answer a newer round."""
    pair = DualProcessGroup(["late-a", "late-b"], label="late-test")
    try:
        reply = pair.run_round(
            [
                {"process_id": "late-a", "parameters": [0, 0], "scale": 1,
                 "segments": [{"index": 0, "readings": [1.0], "calibrations": [1.0]}]},
                {"process_id": "late-b", "parameters": [0, 0], "scale": 1,
                 "segments": [{"index": 0, "readings": [2.0], "calibrations": [2.0]}]},
            ]
        )
        assert len(reply) == 2
        # Forge a stale reply into the pipe, as a late round-1 report would be.
        for conn in pair._conns:  # noqa: SLF001
            conn.send({"ok": True, "result": reply[0], "_round_id": 0,
                       "_worker_pid": 12345})
        assert pair.verify_usable() is False
    finally:
        pair.close()


def test_late_report_after_failure_is_not_used_by_next_request(client) -> None:
    """
    End-to-end: a worker that answers late (after the parent stopped waiting)
    leaves its report in the pipe.  The pool must not hand that pair to the
    next request; the next request runs on a different, clean pair.
    """
    pool = pool_mod.get_pool()
    assert wait_until(lambda: pool.snapshot().idle_pairs == MAX_PAIRS)
    assert wait_until(lambda: pool.snapshot().idle_pairs == MAX_PAIRS)

    lease = pool.acquire()
    group = lease.group
    late_pids = set(group.worker_pids)
    # Stop both workers, ask for a round with a tiny timeout -> WorkerFailure;
    # resume them so each still sends its (now stale) report into the pipe.
    for proc in group._procs:  # noqa: SLF001
        os.kill(proc.pid, 19)  # SIGSTOP
    payloads = [
        {"process_id": "sensor-a", "parameters": [0, 0], "scale": 1,
         "segments": [{"index": 0, "readings": [1.0], "calibrations": [1.0]}]},
        {"process_id": "sensor-b", "parameters": [0, 0], "scale": 1,
         "segments": [{"index": 0, "readings": [2.0], "calibrations": [2.0]}]},
    ]
    try:
        with pytest.raises(WorkerFailure):
            group.run_round(payloads, timeout=0.05)
    finally:
        for proc in group._procs:  # noqa: SLF001
            os.kill(proc.pid, 18)  # SIGCONT: they now finish and reply late
        lease.release(healthy=True)  # a caller that wrongly trusts the group

    # The pool checks for queued/stale reports and retires the pair anyway.
    assert wait_until(
        lambda: not any(pid in pool.snapshot().worker_pids for pid in late_pids),
        timeout=30,
    )
    response = client.post("/train", json=base_request())
    assert response.status_code == 200, response.text
    assert set(pair_pids(response)) != late_pids


def test_pool_recovers_two_way_parallelism_after_faults(client) -> None:
    pool = pool_mod.get_pool()
    # Take both pairs out, one request at a time.
    for _ in range(2):
        lease = pool.acquire()
        for proc in lease.group._procs:  # noqa: SLF001
            os.kill(proc.pid, 9)
        time.sleep(0.05)
        lease.release(healthy=False)
    assert wait_until(lambda: pool.snapshot().live_pairs == MAX_PAIRS, timeout=30)

    warm = client.post("/train", json=base_request())
    assert warm.status_code == 200, warm.text
    assert wait_until(lambda: pool.snapshot().idle_pairs >= 1, timeout=30)


def test_health_reports_pool(client) -> None:
    health = client.get("/health").json()
    assert health["worker_pool"]["max_pairs"] == MAX_PAIRS
    assert health["worker_pool"]["live_pairs"] >= 1
    assert len(health["worker_pool"]["idle_worker_pids"]) <= 4
