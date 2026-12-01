"""Cross-request reuse of the two-process worker pairs.

One request leases exactly one :class:`~app.worker.DualProcessGroup` (two OS
processes) for the whole training step, including its halved retry.  The pool
keeps those pairs warm between requests instead of spawning two processes per
request:

* at most ``max_pairs`` pairs (and therefore at most ``2 * max_pairs`` worker
  processes) are alive per service instance;
* idle healthy pairs are handed out first, so a sequence of requests keeps
  using the same PIDs;
* when every pair is leased, requests wait in FIFO order for a pair to come
  back; the wait is bounded and times out with :class:`PoolBusy`;
* a pair that fails at any point is closed and never returned to the idle
  list, and the pool tops itself back up in the background so two-way
  parallelism is available again without restarting the service.  Top-up runs
  concurrently with serving, so idle healthy pairs keep taking requests.

A parking-lot queue (``threading.Condition`` + per-request waiter objects) is
used because the FastAPI endpoints are synchronous and run on the threadpool.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from .worker import DualProcessGroup

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAIRS = int(os.environ.get("CALIBRATION_POOL_MAX_PAIRS", "2"))
DEFAULT_QUEUE_TIMEOUT = float(os.environ.get("CALIBRATION_QUEUE_TIMEOUT", "60"))


class PoolBusy(RuntimeError):
    """No worker pair became available before the queue timeout."""


class PoolClosed(RuntimeError):
    """The pool was shut down."""


@dataclass
class PoolSnapshot:
    """Read-only view of the pool for ``/health`` and diagnostics."""

    max_pairs: int
    live_pairs: int
    idle_pairs: int
    leased_pairs: int
    starting_pairs: int
    waiting_requests: int
    worker_pids: list[int]


class WorkerLease:
    """A single request's exclusive claim on one worker pair."""

    def __init__(self, pool: "WorkerPool", group: DualProcessGroup) -> None:
        self._pool = pool
        self.group = group
        self._released = False
        self._lock = threading.Lock()

    def release(self, *, healthy: bool) -> None:
        """Return the pair to the pool, or retire it when it is unhealthy."""
        with self._lock:
            if self._released:
                return
            self._released = True
        self._pool.release(self.group, healthy=healthy)

    def __enter__(self) -> "WorkerLease":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.release(healthy=all(item is None for item in exc_info))


class _Waiter:
    """Queue entry: a request waiting for its turn at the head of the line."""

    __slots__ = ("cancelled",)

    def __init__(self) -> None:
        self.cancelled = False


class WorkerPool:
    """At most ``max_pairs`` reusable two-process groups, with FIFO queueing."""

    def __init__(
        self,
        max_pairs: int = DEFAULT_MAX_PAIRS,
        *,
        queue_timeout: float = DEFAULT_QUEUE_TIMEOUT,
    ) -> None:
        if max_pairs < 1:
            raise ValueError("max_pairs must be at least 1")
        self.max_pairs = max_pairs
        self.queue_timeout = queue_timeout
        self._cond = threading.Condition()
        self._idle: list[DualProcessGroup] = []
        self._queue: list[_Waiter] = []
        self._leased = 0
        self._starting = 0  # slots reserved for a spawn in progress
        self._closed = False
        self._pair_seq = 0
        self._replenishing = False

    # -- helpers (call with the condition held) -------------------------
    def _live_pairs_locked(self) -> int:
        return len(self._idle) + self._leased + self._starting

    def _drop_waiter_locked(self, waiter: _Waiter) -> None:
        """Remove a timed-out waiter without disturbing FIFO order."""
        waiter.cancelled = True
        try:
            self._queue.remove(waiter)
        except ValueError:
            pass
        self._cond.notify_all()

    def _next_label_locked(self) -> str:
        self._pair_seq += 1
        return f"pair{self._pair_seq}"

    def _spawn(self, label: str) -> DualProcessGroup:
        return DualProcessGroup(process_ids=["worker-0", "worker-1"], label=label)

    # -- acquire / release ---------------------------------------------
    def acquire(self, timeout: float | None = None) -> WorkerLease:
        """Lease one healthy pair, waiting in FIFO order when all are busy."""
        if timeout is None:
            timeout = self.queue_timeout
        deadline = time.monotonic() + timeout
        waiter = _Waiter()
        dead: list[DualProcessGroup] = []
        spawn_label: str | None = None
        try:
            with self._cond:
                if self._closed:
                    raise PoolClosed("worker pool is shutting down")
                self._queue.append(waiter)
                while spawn_label is None:
                    if self._closed:
                        self._drop_waiter_locked(waiter)
                        raise PoolClosed("worker pool is shutting down")
                    if self._queue[0] is not waiter:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            self._drop_waiter_locked(waiter)
                            raise PoolBusy(
                                "all worker pairs are busy; request timed out in "
                                "queue"
                            )
                        self._cond.wait(remaining)
                        continue

                    # Head of the queue: take a healthy idle pair if any.
                    while self._idle:
                        # Most recently used first, so a sequence of requests
                        # keeps hitting the same pair (stable PIDs).
                        group = self._idle.pop()
                        if group.verify_usable():
                            self._queue.pop(0)
                            self._leased += 1
                            self._cond.notify_all()
                            return WorkerLease(self, group)
                        dead.append(group)  # retire outside the lock

                    # Otherwise use spare capacity by spawning a fresh pair.
                    if self._live_pairs_locked() < self.max_pairs:
                        self._queue.pop(0)
                        self._starting += 1
                        self._leased += 1
                        spawn_label = self._next_label_locked()
                        self._cond.notify_all()
                        break

                    # All pairs are leased: wait for one to come back.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._drop_waiter_locked(waiter)
                        raise PoolBusy(
                            "all worker pairs are busy; request timed out in queue"
                        )
                    self._cond.wait(remaining)
        finally:
            for stale in dead:
                stale.close()

        assert spawn_label is not None
        group: DualProcessGroup | None = None
        try:
            group = self._spawn(spawn_label)
        except BaseException:
            with self._cond:
                self._starting -= 1
                self._leased -= 1
                self._cond.notify_all()
            raise
        with self._cond:
            self._starting -= 1
            closed = self._closed
            if closed:
                self._leased -= 1
            self._cond.notify_all()
        if closed:
            group.close()
            raise PoolClosed("worker pool is shutting down")
        return WorkerLease(self, group)

    def release(self, group: DualProcessGroup, *, healthy: bool) -> None:
        """Return a healthy pair to the idle list; close a broken one.

        A broken pair is torn down *before* a replacement is spawned, so the
        instance never runs more than ``2 * max_pairs`` worker processes at once.
        """
        keep = healthy and group.verify_usable()
        if not keep:
            group.close()
        with self._cond:
            self._leased = max(0, self._leased - 1)
            if self._closed:
                keep = False
            elif keep:
                self._idle.append(group)
            self._cond.notify_all()
            if not keep:
                self._maybe_start_replenish_locked()

    # -- background top-up ---------------------------------------------
    def _maybe_start_replenish_locked(self) -> None:
        """Spawn spare pairs in the background; never blocks the caller."""
        if self._closed or self._replenishing:
            return
        if self._live_pairs_locked() >= self.max_pairs:
            return
        self._replenishing = True
        try:
            threading.Thread(
                target=self._replenish,
                name="calibration-pool-replenish",
                daemon=True,
            ).start()
        except BaseException:
            self._replenishing = False
            raise

    def _replenish(self) -> None:
        """Spawn one pair per missing slot; give up after repeated spawn errors."""
        failures = 0
        while True:
            with self._cond:
                if self._closed:
                    self._replenishing = False
                    return
                if self._live_pairs_locked() >= self.max_pairs:
                    self._replenishing = False
                    return
                self._starting += 1
                label = self._next_label_locked()
            try:
                group: DualProcessGroup | None = self._spawn(label)
                failures = 0
            except BaseException as exc:
                failures += 1
                logger.warning("worker pool replenishment failed: %s", exc)
                group = None
            with self._cond:
                self._starting -= 1
                if group is not None and not self._closed:
                    self._idle.append(group)
                    close_me = None
                elif group is not None:
                    close_me = group
                else:
                    close_me = None
                self._cond.notify_all()
            if close_me is not None:
                close_me.close()
            if failures >= 3:
                with self._cond:
                    self._replenishing = False
                return

    # -- warm-up -------------------------------------------------------
    def warm(self) -> None:
        """Spawn up to ``max_pairs`` idle pairs (server startup)."""
        while True:
            with self._cond:
                if self._closed or self._live_pairs_locked() >= self.max_pairs:
                    return
                self._starting += 1
                label = self._next_label_locked()
            try:
                group: DualProcessGroup | None = self._spawn(label)
            except BaseException as exc:  # pragma: no cover - startup guard
                with self._cond:
                    self._starting -= 1
                    self._cond.notify_all()
                raise RuntimeError(f"could not start a worker pair: {exc}") from exc
            with self._cond:
                self._starting -= 1
                if self._closed:
                    close_me: DualProcessGroup | None = group
                else:
                    self._idle.append(group)
                    close_me = None
                self._cond.notify_all()
            if close_me is not None:
                close_me.close()

    # -- introspection --------------------------------------------------
    def snapshot(self) -> PoolSnapshot:
        with self._cond:
            pids = [pid for group in self._idle for pid in group.worker_pids]
            return PoolSnapshot(
                max_pairs=self.max_pairs,
                live_pairs=self._live_pairs_locked(),
                idle_pairs=len(self._idle),
                leased_pairs=self._leased,
                starting_pairs=self._starting,
                waiting_requests=len(self._queue),
                worker_pids=pids,
            )

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            idle, self._idle = self._idle, []
            self._queue.clear()
            self._cond.notify_all()
        for group in idle:
            group.close()


# ---------------------------------------------------------------------------
# Process-wide singleton used by the FastAPI app
# ---------------------------------------------------------------------------
_pool_lock = threading.Lock()
_pool: WorkerPool | None = None


def get_pool() -> WorkerPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = WorkerPool(DEFAULT_MAX_PAIRS, queue_timeout=DEFAULT_QUEUE_TIMEOUT)
    return _pool


def reset_pool() -> None:
    """Close and forget the singleton (tests, shutdown)."""
    global _pool
    with _pool_lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.close()


def pool_snapshot_or_none() -> PoolSnapshot | None:
    with _pool_lock:
        pool = _pool
    return pool.snapshot() if pool is not None else None


__all__ = [
    "PoolBusy",
    "PoolClosed",
    "PoolSnapshot",
    "WorkerLease",
    "WorkerPool",
    "get_pool",
    "pool_snapshot_or_none",
    "reset_pool",
]
