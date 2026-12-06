"""Watchdog/AppService race regression (t30).

The resident watchdog must reload the job ledger each poll, so an app heartbeat
is visible and a long build is never misread as stale.  A parent must not spawn
a second watchdog, and AppService must not stop/start it around jobs.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.watchdog import JobLedger, Watchdog, WatchdogSupervisor  # noqa: E402


def test_external_heartbeat_is_visible_to_watchdog():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        app_ledger = JobLedger(root)
        job = app_ledger.register("RACE", pid=os.getpid(), owner_pid=os.getpid())
        app_ledger.update(job["job_id"], heartbeat_at="2020-01-01T00:00:00+00:00")
        # Watchdog instance snapshots the stale ledger; app heartbeat afterwards.
        dog = Watchdog(root, stale_after=5, cleanup=False)
        app_ledger.heartbeat(job["job_id"])
        summary = dog.poll_once()
        assert job["job_id"] not in summary["interrupted"], summary
        assert JobLedger(root).get(job["job_id"])["status"] == "running"
        app_ledger.finish(job["job_id"], "done")
        print("external heartbeat visible to watchdog ok")


def test_one_watchdog_per_parent_and_root():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = WatchdogSupervisor(root, interval=0.2, stale_after=30).start()
        try:
            second = WatchdogSupervisor(root, interval=0.2, stale_after=30).start()
            assert second.alive and first.alive
            assert first.pid == second.pid, (first.pid, second.pid)
        finally:
            first.stop()
        print("single watchdog per (root,parent) ok")


def test_appservice_does_not_restart_watchdog_around_jobs():
    from asa.ui.service import AppService
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        svc = AppService(root / "config.json")
        svc.save_settings({"data_root": str(root), "api_key": "x"})
        started = svc.start()
        assert started.get("ok"), started
        pid = svc.lifecycle_status()["watchdog_pid"]
        assert pid
        # Idempotent start must keep the same resident process.
        again = svc.start()
        assert again.get("watchdog_pid", pid) == pid, again
        assert svc.lifecycle_status()["watchdog_pid"] == pid
        # No job-bound restart helper may remain in the service.
        assert not hasattr(svc, "_restart_watchdog")
        svc.close()
        print("AppService keeps one watchdog across jobs ok")


def main():
    test_external_heartbeat_is_visible_to_watchdog()
    test_one_watchdog_per_parent_and_root()
    test_appservice_does_not_restart_watchdog_around_jobs()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
