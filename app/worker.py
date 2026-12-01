"""A dual-worker process group and the worker loop behind it.

One :class:`DualProcessGroup` owns exactly two long-lived OS processes.  The
group itself has no request lifetime: :class:`app.pool.WorkerPool` keeps
healthy groups alive and hands one group at a time to a request.  Both the
first round and the optional halved retry of a request run in that same pair.

Every command carries a monotonically increasing ``_round_id`` for this group;
the reply echoes it together with the replying PID.  The parent rejects any
reply whose tag does not match, so a late report from an earlier, failed round
can never be mistaken for the answer to a newer one.  A group is *never* put
back into service after any protocol failure: it is torn down, together with
its sibling process and any reply still sitting in the pipe.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Any, Sequence

import numpy as np

from .mathcore import (
    data_to_fp32_vector,
    has_overflow,
    linear_mse_gradient,
    overflow_components,
    scale_to_fp16,
)

START_METHOD = os.environ.get("CALIBRATION_MP_START", "spawn")
ROUND_TIMEOUT_SECONDS = float(os.environ.get("CALIBRATION_ROUND_TIMEOUT", "30"))

# Closing is best-effort: ask nicely, then escalate so that a stopped or hung
# worker cannot keep a slot (and a PID) around.
_CLOSE_JOIN_SECONDS = 1.0
_CLOSE_TERMINATE_SECONDS = 1.0
_CLOSE_KILL_SECONDS = 1.0


def compute_segment(
    readings: np.ndarray,
    calibrations: np.ndarray,
    parameters: Sequence[float],
    scale: float,
) -> dict[str, Any]:
    """FP32 gradient for one segment plus its scaled FP16 cast."""
    gradient = linear_mse_gradient(
        readings, calibrations, float(parameters[0]), float(parameters[1])
    )
    scaled_fp16, _ = scale_to_fp16(gradient, scale)
    return {
        "gradient_fp32": [float(v) for v in gradient],
        "scaled_fp16": [float(v) for v in scaled_fp16],
        "overflow": has_overflow(scaled_fp16),
        "overflow_components": overflow_components(scaled_fp16),
    }


def compute_round(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute one process group's segments for one round.

    ``payload["reuse"]`` maps ``segment_index`` to a previously computed FP32
    gradient; those segments skip the linear regression and only redo the loss
    scaling and FP16 cast.
    """
    process_id = payload["process_id"]
    parameters = payload["parameters"]
    scale = float(payload["scale"])
    reuse: dict[str, list[float]] = payload.get("reuse", {})

    segments_out: list[dict[str, Any]] = []
    for segment in payload["segments"]:
        index = int(segment["index"])
        readings = data_to_fp32_vector(segment["readings"], field="readings")
        calibrations = data_to_fp32_vector(
            segment["calibrations"], field="calibrations"
        )
        if str(index) in reuse:
            gradient = np.asarray(reuse[str(index)], dtype=np.float32)
            scaled_fp16, _ = scale_to_fp16(gradient, scale)
            result = {
                "gradient_fp32": [float(v) for v in gradient],
                "scaled_fp16": [float(v) for v in scaled_fp16],
                "overflow": has_overflow(scaled_fp16),
                "overflow_components": overflow_components(scaled_fp16),
            }
            mode = "reused"
        else:
            result = compute_segment(readings, calibrations, parameters, scale)
            mode = "recomputed"
        result.update(
            {
                "process_id": process_id,
                "segment_index": index,
                "points": int(readings.size),
                "mode": mode,
            }
        )
        segments_out.append(result)

    return {
        "process_id": process_id,
        "worker_pid": os.getpid(),
        "scale": scale,
        "segments": segments_out,
        "overflow": any(segment["overflow"] for segment in segments_out),
        "overflow_components": sorted(
            {
                component
                for segment in segments_out
                for component in segment["overflow_components"]
            }
        ),
    }


def _worker_loop(conn: Any) -> None:
    """Child process: serve round commands until the parent closes the pipe."""
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            break
        if message is None:
            break
        round_id = message.get("_round_id")
        try:
            reply = {
                "ok": True,
                "result": compute_round(message),
                "_round_id": round_id,
                "_worker_pid": os.getpid(),
            }
        except BaseException as exc:  # keep the parent informed, never hang
            reply = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "_round_id": round_id,
                "_worker_pid": os.getpid(),
            }
        try:
            conn.send(reply)
        except (EOFError, OSError, ValueError):
            break
    try:
        conn.close()
    except OSError:
        pass


class WorkerFailure(RuntimeError):
    """A worker process failed, timed out, or sent an unusable report."""


class DualProcessGroup:
    """Two long-lived worker processes, one per sample group.

    Usage::

        with DualProcessGroup(["a", "b"]) as group:
            results = group.run_round([payload_a, payload_b])

    A group is single-tenant: a caller must not use it from two threads at
    once.  :class:`app.pool.WorkerPool` enforces that by leasing it.
    """

    def __init__(
        self,
        process_ids: Sequence[str] | None = None,
        *,
        label: str | None = None,
    ) -> None:
        if process_ids is None:
            process_ids = ["worker-0", "worker-1"]
        if len(process_ids) != 2:
            raise ValueError("the drill requires exactly two processes")
        self.process_ids = list(process_ids)
        self.label = label or self.process_ids[0]
        self._ctx = mp.get_context(START_METHOD)
        self._procs: list[mp.Process] = []
        self._conns: list[Any] = []
        self._dead = False
        self._closed = False
        self._conns_closed = False
        self._round_seq = 0
        try:
            for process_id in self.process_ids:
                parent_conn, child_conn = self._ctx.Pipe(duplex=True)
                proc = self._ctx.Process(
                    target=_worker_loop,
                    args=(child_conn,),
                    name=f"calibration-{self.label}-{process_id}",
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._procs.append(proc)
                self._conns.append(parent_conn)
        except BaseException:
            # Do not leak a half-started worker group.
            self.close()
            raise

    # -- health ------------------------------------------------------------
    def verify_usable(self) -> bool:
        """True only if both workers are alive and no stale reply is queued.

        A queued message at this point means a report arrived that no current
        round asked for (a late report).  Such a group is retired instead of
        handed to the next request.
        """
        if self._dead or self._closed:
            return False
        if len(self._procs) != 2 or len(self._conns) != 2:
            self._dead = True
            return False
        for proc in self._procs:
            if not proc.is_alive():
                self._dead = True
                return False
        for conn in self._conns:
            try:
                if conn.poll(0):
                    self._dead = True
                    return False
            except (OSError, ValueError):
                self._dead = True
                return False
        return True

    @property
    def worker_pids(self) -> list[int]:
        return [proc.pid for proc in self._procs if proc.pid is not None]

    # -- round execution ---------------------------------------------------
    def _send_all(
        self, payloads: Sequence[dict[str, Any]], round_id: int
    ) -> None:
        try:
            for conn, payload in zip(self._conns, payloads):
                message = dict(payload)
                message["_round_id"] = round_id
                conn.send(message)
        except (OSError, ValueError) as exc:
            self._dead = True
            raise WorkerFailure(
                f"failed to send a round to {self.label}: {exc}"
            ) from exc

    def _recv_all(self, round_id: int, timeout: float) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout
        for index, (conn, proc) in enumerate(zip(self._conns, self._procs)):
            remaining = max(0.0, deadline - time.monotonic())
            if not conn.poll(remaining):
                self._dead = True
                raise WorkerFailure(
                    f"worker {proc.name} did not answer within "
                    f"{timeout:g}s"
                )
            try:
                reply = conn.recv()
            except (EOFError, OSError) as exc:
                self._dead = True
                raise WorkerFailure(
                    f"worker {proc.name} exited before replying ({exc})"
                ) from exc
            if (
                reply.get("_round_id") != round_id
                or reply.get("_worker_pid") != proc.pid
            ):
                self._dead = True
                raise WorkerFailure(
                    f"worker {proc.name} sent a stale report "
                    f"(round tag {reply.get('_round_id')!r}, "
                    f"pid {reply.get('_worker_pid')!r})"
                )
            if not reply.get("ok"):
                self._dead = True
                raise WorkerFailure(f"worker {proc.name} failed: {reply['error']}")
            results.append(reply["result"])
        return results

    def run_round(
        self,
        payloads: Sequence[dict[str, Any]],
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        """Send one round to both workers, wait for both tagged reports."""
        if self._dead or self._closed:
            raise WorkerFailure(f"worker pair {self.label} is no longer usable")
        if len(payloads) != 2:
            raise ValueError("a round needs exactly two payloads")
        if any(not proc.is_alive() for proc in self._procs):
            self._dead = True
            raise WorkerFailure("a worker process exited unexpectedly")

        self._round_seq += 1
        round_id = self._round_seq
        self._send_all(payloads, round_id)
        return self._recv_all(
            round_id, ROUND_TIMEOUT_SECONDS if timeout is None else timeout
        )

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        """Reap both workers; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._dead = True
        conns, procs = self._conns, self._procs
        if not self._conns_closed:
            self._conns_closed = True
            for conn in conns:
                try:
                    conn.send(None)
                except (OSError, ValueError, EOFError):
                    pass
            for conn in conns:
                try:
                    conn.close()
                except (OSError, ValueError):
                    pass
        for proc in procs:
            try:
                proc.join(timeout=_CLOSE_JOIN_SECONDS)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=_CLOSE_TERMINATE_SECONDS)
                if proc.is_alive():
                    # SIGKILL also reaps a SIGSTOPped worker.
                    proc.kill()
                    proc.join(timeout=_CLOSE_KILL_SECONDS)
            except (OSError, ValueError):
                pass
        self._procs.clear()
        self._conns.clear()

    def __enter__(self) -> "DualProcessGroup":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
