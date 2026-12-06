"""Flow lifecycle guard: heartbeat + job ledger + normal-shutdown semantics (R96).

``FlowLifecycle`` is the bridge between one running job/flow and the watchdog:

* on construction it registers a job (flow_id/job_id/pid/starttime/pgid/owner);
* a daemon heartbeat thread updates the job ledger and the flow lock;
* ``finish('done'|'failed')`` performs the Flow Finalizer cleanup and releases
  the lock/job;
* ``interrupt(reason)`` marks the flow ``interrupted``, cleans this run's
  unexported products and notifies the watchdog via the finished job — used on
  normal app shutdown while a job is running.
"""
from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..core.finalize import FlowFinalizer
from ..core.storage import StorageManager
from ..core.watchdog import JobLedger, pgid_of, proc_start_ticks


def _new_flow_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class FlowLifecycle:
    def __init__(self, storage: StorageManager, flow_id: str | None = None, *,
                 kind: str = "build", job_id: str | None = None,
                 pid: int | None = None, pgid: int | None = None,
                 start_ticks: int | None = None, owner_pid: int | None = None,
                 heartbeat_interval: float = 1.0, cleanup: bool = True,
                 ledger: JobLedger | None = None, meta: dict | None = None):
        self.storage = storage
        self.flow_id = flow_id or _new_flow_id()
        self.kind = kind
        self.cleanup_enabled = bool(cleanup)
        self.ledger = ledger or JobLedger(storage.root)
        self._heartbeat_interval = max(0.05, float(heartbeat_interval))
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._finished = False
        self._status: str | None = None
        self.flow = None
        self.runtime = None
        self.job = self.ledger.register(
            self.flow_id,
            job_id=job_id,
            kind=kind,
            pid=pid,
            pgid=pgid,
            start_ticks=start_ticks,
            owner_pid=owner_pid,
            owner_start_ticks=proc_start_ticks(owner_pid or os.getpid()),
            meta=meta,
        )
        self.job_id = self.job["job_id"]
        self._write_lock()
        self._thread = threading.Thread(target=self._heartbeat_loop,
                                        name=f"asa-lifecycle-{self.flow_id}", daemon=True)
        self._thread.start()

    # -- binding ----------------------------------------------------
    def bind(self, flow) -> "FlowLifecycle":
        with self._lock:
            self.flow = flow
            if getattr(flow, "flow_id", None):
                self.flow_id = flow.flow_id
                self.ledger.update(self.job_id, flow_id=self.flow_id)
            self._write_lock()
            self.heartbeat()
        return self

    def attach_runtime(self, runtime) -> None:
        self.runtime = runtime

    def _write_lock(self) -> None:
        if not self.flow_id:
            return
        try:
            self.storage.write_lock(self.flow_id, extra={"job_id": self.job_id,
                                                         "kind": self.kind})
        except Exception:  # noqa: BLE001 - lifecycle must not crash the run
            pass

    # -- heartbeat --------------------------------------------------
    def heartbeat(self) -> None:
        if self._finished:
            return
        self.ledger.heartbeat(self.job_id)
        if self.flow_id and self.storage.flow_json(self.flow_id) is not None:
            try:
                self.storage.heartbeat(self.flow_id)
            except Exception:  # noqa: BLE001
                pass

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._heartbeat_interval):
            try:
                self.heartbeat()
            except Exception:  # noqa: BLE001
                continue

    # -- shutdown ---------------------------------------------------
    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def status(self) -> str | None:
        return self._status

    def finish(self, status: str = "done", reason: str | None = None, *,
               cleanup: bool | None = None) -> dict:
        do_cleanup = self.cleanup_enabled if cleanup is None else bool(cleanup)
        with self._lock:
            if self._finished:
                return {"flow_id": self.flow_id, "status": self._status,
                        "changed": False, "reason": "already finished"}
            self._finished = True
            self._status = status
        self._stop.set()
        try:
            self._thread.join(timeout=2)
        except RuntimeError:
            pass
        cleanup = None
        if self.flow_id:
            try:
                # R96: every terminal state goes through the same Flow Finalizer.
                cleanup = FlowFinalizer(self.storage, self.flow_id, actor="lifecycle") \
                    .finalize(status, reason=reason, cleanup=do_cleanup)
            except Exception:  # noqa: BLE001 - cleanup is best effort
                cleanup = {"error": "cleanup failed"}
        try:
            self.storage.release_lock(self.flow_id)
        except Exception:  # noqa: BLE001
            pass
        job = self.ledger.finish(self.job_id, "interrupted" if status == "cancelled" else status,
                                 reason)
        if self.flow is not None and hasattr(self.flow, "event"):
            try:
                if status == "interrupted" and self.flow.data.get("phase") not in (
                        "done", "failed", "aborted"):
                    self.flow.data["phase"] = "interrupted"
                self.flow.event("lifecycle_finished", status=status, reason=reason,
                                job_id=self.job_id)
                self.flow.save()
            except Exception:  # noqa: BLE001
                pass
        return {"flow_id": self.flow_id, "status": status, "cleanup": cleanup, "job": job}

    def interrupt(self, reason: str = "normal shutdown", *,
                  cleanup: bool | None = None) -> dict:
        # Cancel live agent sessions first, then mark/cleanup.  The watchdog may
        # have already done this if the process died; both paths are idempotent.
        try:
            if self.runtime is not None and self.flow_id:
                self.runtime.cancel_flow(self.flow_id, reason=reason)
        except Exception:  # noqa: BLE001
            pass
        return self.finish("interrupted", reason, cleanup=cleanup)

    def __enter__(self) -> "FlowLifecycle":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish("failed" if exc_type is not None else "done",
                    reason=str(exc) if exc is not None else None)
