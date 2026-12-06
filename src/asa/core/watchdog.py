"""Resident watchdog, job ledger and startup reaper (R96).

Lifecycle contract:

* the app starts one watchdog process in its **own session/process group**;
* every job (flow) registers ``flow_id/job_id/pid/starttime/process group`` and
  heartbeats into ``<data_root>/watchdog/jobs.json`` + ``jobs.jsonl``;
* normal close: cancel job -> ``interrupted`` -> cleanup -> stop watchdog;
* crash/kill: the watchdog kills the job process group (only when
  ``pid + proc_start_ticks + pgid`` still match the ledger), marks the flow
  ``interrupted`` and cleans this run's unexported products;
* if the watchdog itself died, ``startup_reap`` performs the same work
  idempotently on the next start.

The watchdog never shares the app's process group, so killing the app's group
cannot kill the watchdog.  It also refuses to kill its own pid/pgid.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .finalize import FlowFinalizer, finalize_apply_outputs
from .process import (
    IS_WINDOWS,
    kill_group_member,
    process_exists,
    process_group,
    process_start_token,
    spawn_kwargs,
)
from .storage import StorageManager

JOB_SCHEMA = "asa.job/v1"
JOB_STATUSES = ("running", "done", "failed", "interrupted", "cancelled")
WATCHDOG_DIR = "watchdog"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def proc_start_ticks(pid: int | None) -> int | None:
    """Process identity token (Linux ``/proc`` ticks, Windows creation time)."""
    return process_start_token(pid)


def pid_alive(pid: int | None, start_ticks: int | None = None) -> bool:
    if not process_exists(pid):
        return False
    if start_ticks is not None:
        actual = process_start_token(pid)
        if actual is not None and int(actual) != int(start_ticks):
            return False
    return True


def pgid_of(pid: int | None) -> int | None:
    return process_group(pid)


def process_matches(pid: int | None, start_ticks: int | None, pgid: int | None) -> bool:
    """Strict guard: pid alive, starttime identical and (POSIX) pgid unchanged."""
    if not pid_alive(pid, start_ticks):
        return False
    if not isinstance(pid, int) or pid == os.getpid():
        return False  # never kill ourselves
    if IS_WINDOWS:
        # No POSIX process groups on Windows; the pid + creation-time match is
        # the identity guard, and the kill goes to the process tree.
        return True
    if not isinstance(pgid, int) or pgid <= 0:
        return False
    if pgid_of(pid) != pgid:
        return False
    return True


def kill_process_group(pid: int | None, start_ticks: int | None, pgid: int | None,
                       sig: int | None = None) -> bool:
    if not process_matches(pid, start_ticks, pgid):
        return False
    if IS_WINDOWS:
        return kill_group_member(int(pid), None, force=True)
    # POSIX: kill the group unless it is our own group (tests run the watchdog
    # in-process); ``kill_group_member`` owns that decision.
    return kill_group_member(int(pid), int(pgid) if pgid is not None else None,
                             force=True)


class JobLedger:
    """Durable job ledger (``jobs.json`` snapshot + ``jobs.jsonl`` audit log)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.dir = self.root / WATCHDOG_DIR
        self.jobs_path = self.dir / "jobs.json"
        self.audit_path = self.dir / "jobs.jsonl"
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._load()

    # -- persistence ------------------------------------------------
    def _load(self) -> None:
        try:
            raw = json.loads(self.jobs_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("jobs"), dict):
                self._jobs = raw["jobs"]
        except (OSError, json.JSONDecodeError):
            self._jobs = {}

    def reload(self) -> None:
        """Re-read the on-disk snapshot (heartbeats/finishes from the app)."""
        with self._lock:
            self._load()

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.jobs_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"schema": "asa.job-ledger/v1", "jobs": self._jobs},
                                  ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Windows: the resident watchdog may hold jobs.json open for a read at
        # the same instant, and ``os.replace`` then fails with WinError 5/32
        # (no delete sharing).  Readers are short-lived, so retry briefly.
        for attempt in range(20):
            try:
                tmp.replace(self.jobs_path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def _audit(self, action: str, record: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        row = {"schema": "asa.job-audit/v1", "ts": _now(), "action": action,
               "job_id": record.get("job_id"), "flow_id": record.get("flow_id"),
               "status": record.get("status"), "pid": record.get("pid"),
               "pgid": record.get("pgid"), "reason": record.get("reason")}
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    # -- API ---------------------------------------------------------
    def register(self, flow_id: str, *, job_id: str | None = None, kind: str = "job",
                 pid: int | None = None, pgid: int | None = None,
                 start_ticks: int | None = None, owner_pid: int | None = None,
                 owner_start_ticks: int | None = None, meta: dict | None = None) -> dict:
        with self._lock:
            job_id = job_id or f"{flow_id}-{uuid.uuid4().hex[:8]}"
            pid = int(pid or os.getpid())
            record = {
                "schema": JOB_SCHEMA,
                "job_id": job_id,
                "flow_id": str(flow_id),
                "kind": kind,
                "pid": pid,
                "pgid": int(pgid if pgid is not None else (pgid_of(pid) or 0)) or None,
                "proc_start_ticks": int(start_ticks) if start_ticks is not None
                else proc_start_ticks(pid),
                "owner_pid": int(owner_pid or os.getpid()),
                "owner_start_ticks": int(owner_start_ticks) if owner_start_ticks is not None
                else proc_start_ticks(owner_pid or os.getpid()),
                "host": os.uname().nodename if hasattr(os, "uname") else "",
                "status": "running",
                "created_at": _now(),
                "heartbeat_at": _now(),
                "finished_at": None,
                "reason": None,
                "meta": dict(meta or {}),
            }
            self._jobs[job_id] = record
            self._save()
            self._audit("register", record)
            return dict(record)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self, *, active: bool | None = None, flow_id: str | None = None) -> list[dict]:
        with self._lock:
            rows = [dict(j) for j in self._jobs.values()]
        if active is True:
            rows = [j for j in rows if j.get("status") == "running"]
        elif active is False:
            rows = [j for j in rows if j.get("status") != "running"]
        if flow_id is not None:
            rows = [j for j in rows if j.get("flow_id") == flow_id]
        return sorted(rows, key=lambda j: str(j.get("created_at") or ""))

    def active_jobs(self) -> list[dict]:
        return self.list(active=True)

    def heartbeat(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") != "running":
                return None
            job["heartbeat_at"] = _now()
            self._save()
            return dict(job)

    def update(self, job_id: str, **fields) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            job.update(fields)
            self._save()
            return dict(job)

    def finish(self, job_id: str, status: str, reason: str | None = None) -> dict | None:
        if status not in JOB_STATUSES:
            status = "failed"
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            if job.get("status") != "running":
                return dict(job)  # idempotent
            job["status"] = status
            job["finished_at"] = _now()
            job["reason"] = reason
            self._save()
            self._audit("finish", job)
            return dict(job)

    def active_for_flow(self, flow_id: str) -> list[dict]:
        return [j for j in self.active_jobs() if j.get("flow_id") == flow_id]


class Watchdog:
    """Poll the job ledger and enforce the R96 interrupted lifecycle."""

    def __init__(self, root: str | Path, *, stale_after: float = 15.0,
                 interval: float = 0.5, cleanup: bool = True,
                 storage: StorageManager | None = None, ledger: JobLedger | None = None,
                 log_path: str | Path | None = None, kill_stale_heartbeat: bool = False):
        self.root = Path(root).expanduser()
        self.storage = storage or StorageManager(self.root)
        self.ledger = ledger or JobLedger(self.root)
        self.stale_after = float(stale_after)
        self.interval = max(0.05, float(interval))
        self.cleanup = bool(cleanup)
        self.log_path = Path(log_path) if log_path else (self.root / WATCHDOG_DIR / "watchdog.log")
        # t30: the build job shares the app process group.  By default only a
        # truly dead owner is reaped; a live owner is never killed just because
        # one heartbeat looked stale (reload + heartbeat normally prevents it).
        self.kill_stale_heartbeat = bool(kill_stale_heartbeat)
        self._stop = threading.Event()
        self._log_lock = threading.Lock()

    # -- helpers ----------------------------------------------------
    def log(self, message: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_lock, self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{_now()} {message}\n")
        except OSError:
            pass

    def _heartbeat_stale(self, job: dict, now: float) -> bool:
        ts = _parse_ts(job.get("heartbeat_at"))
        if ts is None:
            return True
        return (now - ts) > self.stale_after

    @staticmethod
    def _owner_alive(job: dict) -> bool:
        owner_pid = job.get("owner_pid", job.get("pid"))
        owner_ticks = job.get("owner_start_ticks", job.get("proc_start_ticks"))
        return pid_alive(owner_pid, owner_ticks)

    def _interrupt(self, job: dict, reason: str, *, kill: bool = True) -> dict:
        killed = False
        if kill:
            killed = kill_process_group(job.get("pid"), job.get("proc_start_ticks"),
                                        job.get("pgid"))
        flow_id = job.get("flow_id")
        if flow_id:
            # R96: unified finalizer (mark + cleanup only for ledger-tracked paths).
            try:
                FlowFinalizer(self.storage, flow_id, actor="watchdog").finalize(
                    "interrupted", reason=reason, cleanup=self.cleanup)
            except Exception as exc:  # noqa: BLE001 - marking the job must still happen
                self.log(f"finalizer error flow={flow_id}: {exc}")
        finished = self.ledger.finish(job["job_id"], "interrupted", reason)
        self.log(f"interrupted flow={flow_id} job={job['job_id']} killed={killed} reason={reason}")
        return {"flow_id": flow_id, "job_id": job["job_id"], "killed": killed,
                "reason": reason, "record": finished}

    def poll_once(self, *, now: float | None = None) -> dict:
        # The app owns a separate JobLedger instance; reload every poll so its
        # heartbeats/finishes are visible.  Without this a long build could be
        # considered stale 15s after watchdog start and the app group killed.
        self.ledger.reload()
        now = time.time() if now is None else float(now)
        summary = {"killed": [], "interrupted": [], "skipped": []}
        for job in self.ledger.active_jobs():
            owner_alive = self._owner_alive(job)
            stale = self._heartbeat_stale(job, now)
            if owner_alive and not (self.kill_stale_heartbeat and stale):
                # Live owner always wins; jobs share the app group, so killing
                # on a transient/stale heartbeat could kill the whole app.
                summary["skipped"].append(job["job_id"])
                continue
            reason = "heartbeat stale" if owner_alive else "owner process gone"
            result = self._interrupt(job, reason, kill=True)
            if result["killed"]:
                summary["killed"].append(result["flow_id"])
            summary["interrupted"].append(result["flow_id"])
        return summary

    def run_forever(self, *, stop_event: threading.Event | None = None,
                    parent_pid: int | None = None) -> None:
        event = stop_event or self._stop
        while not event.is_set():
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001 - watchdog must keep running
                self.log(f"poll error: {exc}")
            if parent_pid is not None and not pid_alive(parent_pid):
                # App is gone: one last reap, then exit.
                try:
                    self.poll_once()
                except Exception:  # noqa: BLE001
                    pass
                break
            event.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


def startup_reap(root: str | Path, *, storage: StorageManager | None = None,
                 ledger: JobLedger | None = None, cleanup: bool = True,
                 kill: bool = True) -> dict:
    """Idempotently finish jobs/flows left behind by a crash or dead watchdog."""
    storage = storage or StorageManager(root)
    ledger = ledger or JobLedger(root)
    ledger.reload()
    summary = storage.recover(delete_orphans=True)
    watchdog = Watchdog(root, storage=storage, ledger=ledger, cleanup=cleanup)
    reaped = {"killed": [], "interrupted": [], "skipped": []}
    for job in ledger.active_jobs():
        owner_alive = Watchdog._owner_alive(job)
        stale = watchdog._heartbeat_stale(job, time.time())
        if owner_alive and not (watchdog.kill_stale_heartbeat and stale):
            reaped["skipped"].append(job["job_id"])
            continue
        reason = "startup reaper: owner gone" if not owner_alive else "startup reaper: heartbeat stale"
        result = watchdog._interrupt(job, reason, kill=kill)
        if result["killed"]:
            reaped["killed"].append(result["flow_id"])
        reaped["interrupted"].append(result["flow_id"])
    # Flows marked interrupted by storage.recover but without a ledger job.
    for flow_id in storage.interrupted_flows():
        if not ledger.active_for_flow(flow_id) and cleanup:
            try:
                res = FlowFinalizer(storage, flow_id, actor="startup_reaper").finalize(
                    "interrupted", reason="startup reaper: orphan interrupted flow")
            except Exception:  # noqa: BLE001 - startup must keep going
                res = {}
            if res.get("changed") and flow_id not in reaped["interrupted"]:
                reaped["interrupted"].append(flow_id)
    # Half-written apply outputs from a crash (completed ones are kept).
    summary["apply"] = finalize_apply_outputs(storage) if cleanup else {"kept": [], "deleted": []}
    summary["reaped"] = reaped
    return summary


class WatchdogSupervisor:
    """Parent-side handle for the resident watchdog subprocess."""

    _registry: dict[tuple[str, int], "WatchdogSupervisor"] = {}
    _registry_lock = threading.RLock()

    def __init__(self, root: str | Path, *, parent_pid: int | None = None,
                 interval: float = 0.5, stale_after: float = 15.0,
                 cleanup: bool = True, env: dict | None = None):
        self.root = Path(root).expanduser()
        self.parent_pid = int(parent_pid or os.getpid())
        self.interval = interval
        self.stale_after = stale_after
        self.cleanup = cleanup
        self._env = env
        self.proc: subprocess.Popen | None = None
        self.start_ticks: int | None = None
        self.log_path = self.root / WATCHDOG_DIR / "watchdog.log"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    @property
    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)

    def start(self) -> "WatchdogSupervisor":
        key = (str(self.root.resolve()), int(self.parent_pid))
        with self._registry_lock:
            existing = self._registry.get(key)
            if existing is not None and existing.alive:
                # One watchdog per (data root, parent pid); a second AppService
                # instance must adopt it instead of spawning a duplicate.
                self.proc = existing.proc
                self.start_ticks = existing.start_ticks
                return self
        if self.alive:
            return self
        self.root.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(self._env or os.environ)
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log = self.log_path.open("a", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "asa.core.watchdog",
             "--data-root", str(self.root),
             "--parent-pid", str(self.parent_pid),
             "--interval", str(self.interval),
             "--stale-after", str(self.stale_after),
             "--log", str(self.log_path),
             *(["--cleanup"] if self.cleanup else [])],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=env, close_fds=True, **spawn_kwargs(),
        )
        log.close()
        self.start_ticks = proc_start_ticks(self.proc.pid)
        with self._registry_lock:
            self._registry[key] = self
        return self

    def stop(self, timeout: float = 5.0) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=timeout)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        with self._registry_lock:
            key = (str(self.root.resolve()), int(self.parent_pid))
            if self._registry.get(key) is self:
                self._registry.pop(key, None)
        self.proc = None
        self.start_ticks = None


def _log_tail(path: Path, n: int = 20) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8").splitlines()[-n:])
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ASA watchdog (R96)")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--parent-pid", type=int, default=None)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--stale-after", type=float, default=15.0)
    parser.add_argument("--cleanup", action="store_true", default=True)
    parser.add_argument("--no-cleanup", dest="cleanup", action="store_false")
    parser.add_argument("--kill-stale-heartbeat", action="store_true",
                        help="legacy: also reap a live-owner job whose heartbeat is stale")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--log", default=None)
    args = parser.parse_args(argv)

    root = Path(args.data_root).expanduser()
    storage = StorageManager(root)
    ledger = JobLedger(root)
    watchdog = Watchdog(root, stale_after=args.stale_after, interval=args.interval,
                        cleanup=args.cleanup, storage=storage, ledger=ledger,
                        log_path=args.log,
                        kill_stale_heartbeat=args.kill_stale_heartbeat)
    stop = threading.Event()

    def _handle(signum, frame):  # noqa: ARG001
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle)
        except (ValueError, OSError):
            pass
    watchdog.log(f"watchdog started pid={os.getpid()} parent={args.parent_pid}")
    if args.once:
        print(json.dumps(watchdog.poll_once(), ensure_ascii=False))
        return 0
    try:
        startup_reap(root, storage=storage, ledger=ledger, cleanup=args.cleanup)
        watchdog.run_forever(stop_event=stop, parent_pid=args.parent_pid)
    finally:
        watchdog.log("watchdog exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
