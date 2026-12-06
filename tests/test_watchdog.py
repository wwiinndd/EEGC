"""Watchdog + flow lifecycle acceptance tests (R96).

Covers the resident watchdog process, normal shutdown, crash/kill cleanup,
idempotent startup reaper, strict pid+starttime process-group guard, and the
AppService integration.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
# Platform semantics come from asa.core.process: POSIX process groups and
# Windows creation-time identity + process-tree termination are both exercised
# here (W2).


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.agents.lifecycle import FlowLifecycle  # noqa: E402
from asa.core import process as procmod  # noqa: E402
from asa.core.storage import StorageManager  # noqa: E402
from asa.core.watchdog import (JobLedger, Watchdog, WatchdogSupervisor,  # noqa: E402
                               pid_alive, pgid_of, proc_start_ticks, startup_reap)


def _flow(storage: StorageManager, flow_id: str, phase: str = "build") -> Path:
    d = storage.root / "runs" / "flows" / flow_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "flow.json").write_text(json.dumps({
        "schema": "asa.flow/v1", "flow_id": flow_id, "phase": phase,
        "counters": {}, "events": [],
    }), encoding="utf-8")
    (d / "sessions").mkdir(exist_ok=True)
    (d / "sessions" / "analyst.jsonl").write_text('{"role":"analyst"}\n', encoding="utf-8")
    (d / "rounds" / "r0").mkdir(parents=True, exist_ok=True)
    (d / "rounds" / "r0" / "model.joblib").write_bytes(b"model")
    (d / "report.json").write_text("{}", encoding="utf-8")
    return d


def _dead_child() -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc


def _sleep_child() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            **procmod.spawn_kwargs())


def _force_kill(proc: subprocess.Popen) -> None:
    try:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    except OSError:
        pass


def test_watchdog_process_starts_and_stops():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        sup = WatchdogSupervisor(Path(tmp)).start()
        assert sup.alive and sup.pid and pid_alive(sup.pid), sup.pid
        log = Path(tmp) / "watchdog" / "watchdog.log"
        for _ in range(100):
            if log.exists():
                break
            time.sleep(0.05)
        assert log.exists(), "watchdog should log its start"
        sup.stop()
        assert not sup.alive
        print("watchdog process start/stop ok")


def test_normal_shutdown_marks_interrupted_and_cleans():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        flow_dir = _flow(storage, "NORMAL")
        exported = root / "exports" / "asset.zip"
        exported.parent.mkdir(parents=True, exist_ok=True)
        exported.write_bytes(b"export")
        asset_dir = root / "assets" / "result"
        asset_dir.mkdir(parents=True)
        (asset_dir / "asset.json").write_text('{"asset_id":"result"}', encoding="utf-8")
        flow = json.loads((flow_dir / "flow.json").read_text(encoding="utf-8"))
        flow["result_asset"] = str(asset_dir)
        (flow_dir / "flow.json").write_text(json.dumps(flow), encoding="utf-8")

        guard = FlowLifecycle(storage, "NORMAL", kind="test", heartbeat_interval=0.1)
        assert (flow_dir / "lock.json").exists()
        guard.heartbeat()
        out = guard.interrupt("normal shutdown")

        flow = json.loads((flow_dir / "flow.json").read_text(encoding="utf-8"))
        assert flow["phase"] == "interrupted", flow
        assert (flow_dir / "interrupted.json").exists()
        assert not (flow_dir / "sessions").exists()
        assert not (flow_dir / "rounds").exists()
        assert not (flow_dir / "report.json").exists()
        assert not asset_dir.exists(), "unexported flow asset is removed"
        assert exported.exists(), "exports outside the data root stay untouched"
        assert not (flow_dir / "lock.json").exists()
        job = JobLedger(root).get(out["job"]["job_id"])
        assert job["status"] == "interrupted" and job["finished_at"]
        print("normal shutdown ok")


def test_crash_watchdog_kills_group_and_cleans():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        ledger = JobLedger(root)
        flow_dir = _flow(storage, "CRASH")
        child = _sleep_child()
        dead_owner = _dead_child()
        try:
            ledger.register(
                "CRASH", pid=child.pid, pgid=pgid_of(child.pid),
                start_ticks=proc_start_ticks(child.pid),
                owner_pid=dead_owner.pid, owner_start_ticks=proc_start_ticks(dead_owner.pid),
            )
            summary = Watchdog(root, stale_after=0.1).poll_once()
            assert "CRASH" in summary["interrupted"], summary
            for _ in range(100):
                if child.poll() is not None:
                    break
                time.sleep(0.05)
            assert child.poll() is not None, "watchdog must kill the matching process group"
            flow = json.loads((flow_dir / "flow.json").read_text(encoding="utf-8"))
            assert flow["phase"] == "interrupted"
            assert not (flow_dir / "sessions").exists()
            assert not JobLedger(root).active_jobs()
        finally:
            _force_kill(child)
        print("crash watchdog ok")


def test_startup_reaper_is_idempotent_after_watchdog_death():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        ledger = JobLedger(root)
        flow_dir = _flow(storage, "REAP")
        dead_owner = _dead_child()
        storage.write_lock("REAP", pid=dead_owner.pid)
        child = _sleep_child()
        try:
            ledger.register(
                "REAP", pid=child.pid, pgid=pgid_of(child.pid),
                start_ticks=proc_start_ticks(child.pid),
                owner_pid=dead_owner.pid, owner_start_ticks=proc_start_ticks(dead_owner.pid),
            )
            first = startup_reap(root, storage=storage)
            assert "REAP" in first["reaped"]["interrupted"], first
            for _ in range(100):
                if child.poll() is not None:
                    break
                time.sleep(0.05)
            assert child.poll() is not None
            flow = json.loads((flow_dir / "flow.json").read_text(encoding="utf-8"))
            assert flow["phase"] == "interrupted"
            assert not (flow_dir / "sessions").exists()
            assert not (flow_dir / "lock.json").exists()
            assert not JobLedger(root).active_jobs()
            # idempotent: no crash, still interrupted, no re-kill needed
            second = startup_reap(root, storage=storage)
            assert json.loads((flow_dir / "flow.json").read_text())["phase"] == "interrupted"
            assert "REAP" not in second["reaped"]["killed"]
            print("startup reaper idempotent ok")
        finally:
            _force_kill(child)


def test_only_kill_when_pid_and_starttime_match():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        ledger = JobLedger(root)
        flow_dir = _flow(storage, "MISMATCH")
        dead_owner = _dead_child()
        child = _sleep_child()
        try:
            actual = proc_start_ticks(child.pid)
            assert actual is not None
            ledger.register(
                "MISMATCH", pid=child.pid, pgid=pgid_of(child.pid),
                start_ticks=actual + 1,  # stale/reused pid signature
                owner_pid=dead_owner.pid, owner_start_ticks=proc_start_ticks(dead_owner.pid),
            )
            summary = Watchdog(root, stale_after=0.1).poll_once()
            time.sleep(0.3)
            assert child.poll() is None, "mismatched starttime must never be killed"
            assert "MISMATCH" in summary["interrupted"], summary
            assert "MISMATCH" not in summary["killed"]
            assert json.loads((flow_dir / "flow.json").read_text())["phase"] == "interrupted"
            print("pid/starttime guard ok")
        finally:
            _force_kill(child)


def test_watchdog_kills_stale_heartbeat_even_if_owner_alive():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        ledger = JobLedger(root)
        _flow(storage, "STALE")
        child = _sleep_child()
        try:
            job = ledger.register(
                "STALE", pid=child.pid, pgid=pgid_of(child.pid),
                start_ticks=proc_start_ticks(child.pid),
            )
            ledger.update(job["job_id"], heartbeat_at="2020-01-01T00:00:00+00:00")
            summary = Watchdog(root, stale_after=0.1, kill_stale_heartbeat=True).poll_once()
            for _ in range(100):
                if child.poll() is not None:
                    break
                time.sleep(0.05)
            assert child.poll() is not None, "stale heartbeat must be reaped in legacy mode"
            assert "STALE" in summary["interrupted"]
            print("stale heartbeat ok")
        finally:
            _force_kill(child)


def test_app_service_starts_and_closes_watchdog():
    from asa.ui.service import AppService
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        svc = AppService(root / "config.json")
        svc.save_settings({"data_root": str(root), "api_key": "x"})
        started = svc.start()
        assert started["ok"] and started["watchdog_pid"], started
        status = svc.lifecycle_status()
        assert status["started"] and status["watchdog"], status
        svc.close()
        status = svc.lifecycle_status()
        assert not status["watchdog"], status
        print("AppService watchdog lifecycle ok")


def test_normal_shutdown_while_build_running():
    import threading
    import numpy as np
    from asa.ui.service import AppService

    class BlockingProvider:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()

        def complete(self, *args, **kwargs):
            self.started.set()
            self.release.wait(timeout=20)
            return "{}"

        def complete_with_tools(self, *args, **kwargs):
            self.started.set()
            self.release.wait(timeout=20)
            return {"content": "{}", "tool_calls": []}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(0)
        X, y, sub = [], [], []
        for i in range(9):
            for k in range(3):
                t = np.arange(400) / 200.0
                X.append(rng.normal(0, 1, (3, 400)))
                y.append((i + k) % 2)
                sub.append(f"S{i:03d}")
        ids = np.arange(len(X))
        np.savez(root / "train.npz", X=np.stack(X[:18]), labels=np.array(y[:18]),
                 subjects=np.array(sub[:18]), sfreq=200.0, unit_ids=ids[:18])
        np.savez(root / "val.npz", X=np.stack(X[18:]), labels=np.array(y[18:]),
                 subjects=np.array(sub[18:]), sfreq=200.0, unit_ids=ids[18:])
        provider = BlockingProvider()
        svc = AppService(root / "config.json", provider_factory=lambda *a, **k: provider)
        svc.save_settings({"data_root": str(root), "api_key": "x"})
        res = svc.build({"train": str(root / "train.npz"), "val": str(root / "val.npz"),
                         "name": "shutdown", "auto_rounds": 0})
        assert res["ok"], res
        flow_id = res["flow_id"]
        assert provider.started.wait(timeout=10), "build did not start"
        flow_dir = root / "runs" / "flows" / flow_id
        for _ in range(100):
            if (flow_dir / "flow.json").exists():
                break
            time.sleep(0.05)
        out = svc.close()
        assert out["ok"]
        flow = json.loads((flow_dir / "flow.json").read_text(encoding="utf-8"))
        assert flow["phase"] == "interrupted", flow["phase"]
        assert (flow_dir / "interrupted.json").exists()
        assert not (flow_dir / "lock.json").exists()
        guard_job = out.get("lifecycle", {}).get("job") or {}
        assert guard_job.get("status") == "interrupted", guard_job
        st = svc.state()
        assert st["status"] == "interrupted", st
        provider.release.set()
        time.sleep(0.4)
        assert json.loads((flow_dir / "flow.json").read_text())["phase"] == "interrupted"
        print("normal shutdown during build ok")


def test_resident_watchdog_process_reaps_crash():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        ledger = JobLedger(root)
        flow_dir = _flow(storage, "LIVE-CRASH")
        dead_owner = _dead_child()
        child = _sleep_child()
        try:
            ledger.register(
                "LIVE-CRASH", pid=child.pid, pgid=pgid_of(child.pid),
                start_ticks=proc_start_ticks(child.pid),
                owner_pid=dead_owner.pid, owner_start_ticks=proc_start_ticks(dead_owner.pid),
            )
            sup = WatchdogSupervisor(root, interval=0.1, stale_after=0.1).start()
            try:
                for _ in range(120):
                    if child.poll() is not None:
                        break
                    time.sleep(0.05)
                assert child.poll() is not None, "resident watchdog must kill the job group"
                # The kill and the ledger/flow write are two steps; give the
                # watchdog a bounded window to finish the bookkeeping.
                for _ in range(100):
                    phase = json.loads((flow_dir / "flow.json").read_text())["phase"]
                    if phase == "interrupted" and not JobLedger(root).active_jobs():
                        break
                    time.sleep(0.05)
                assert phase == "interrupted", phase
                assert not JobLedger(root).active_jobs()
            finally:
                sup.stop()
        finally:
            _force_kill(child)
        print("resident watchdog crash reap ok")


def test_service_reset_archives_first():
    from asa.ui.service import AppService
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        svc = AppService(root / "config.json")
        svc.save_settings({"data_root": str(root), "api_key": "x"})
        storage = StorageManager(root)
        flow_dir = _flow(storage, "RESET")
        svc.reset_flow({"flow_id": "RESET", "reason": "test reset", "confirmed": True})
        assert not flow_dir.exists(), "reset deletes flow products"
        archives = list((root / "history").glob("*.zip"))
        assert archives, "reset archives the small trace first"
        row = storage.resets()[-1]
        assert row["flow_id"] == "RESET" and row["archive_sha256"], row
        print("service reset archive ok")


# ---- platform probes (W2: Windows spawn / tree / pid guard) --------------

def test_spawn_stop_and_identity_token():
    """A watchdog-style spawn is observable, has a stable token, and stops cleanly."""
    child = _sleep_child()
    try:
        assert procmod.process_exists(child.pid), child.pid
        token = proc_start_ticks(child.pid)
        assert token is not None, "platform must expose a start token"
        # The same incarnation keeps the same token (guards against pid reuse).
        assert proc_start_ticks(child.pid) == token
        assert pid_alive(child.pid, token)
        # A forged token never matches.
        assert not pid_alive(child.pid, token + 1)
        assert procmod.terminate_process(child.pid, force=True)
        child.wait(timeout=10)
        assert not procmod.process_exists(child.pid)
    finally:
        _force_kill(child)
    print("spawn/stop + identity token ok")


def test_process_tree_termination():
    """``terminate_tree`` kills the child and its descendants on both platforms."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        script_path = Path(tmp) / "tree_parent.py"
        script_path.write_text(chr(10).join([
            "import subprocess, sys, time",
            "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])",
            "print(g.pid, flush=True)",
            "time.sleep(60)",
            ""]), encoding="utf-8")
        parent = subprocess.Popen([sys.executable, str(script_path)],
                                  stdout=subprocess.PIPE, text=True,
                                  **procmod.spawn_kwargs())
        grandchild_pid = None
        try:
            line = parent.stdout.readline().strip()
            assert line.isdigit(), line
            grandchild_pid = int(line)
            assert procmod.process_exists(grandchild_pid)
            assert procmod.terminate_tree(parent.pid, force=True)
            parent.wait(timeout=15)
            for _ in range(200):
                if not procmod.process_exists(grandchild_pid):
                    break
                time.sleep(0.05)
            assert not procmod.process_exists(grandchild_pid), (
                "terminate_tree must reap descendants too")
        finally:
            _force_kill(parent)
            if grandchild_pid and procmod.process_exists(grandchild_pid):
                procmod.terminate_process(grandchild_pid, force=True)
    print("process tree termination ok")


def test_kill_group_member_never_kills_self():
    """The watchdog guard must refuse our own pid (and our own group on POSIX)."""
    from asa.core.watchdog import process_matches
    assert not process_matches(os.getpid(), proc_start_ticks(os.getpid()), pgid_of(os.getpid()))
    assert not process_matches(0, None, None)
    assert not process_matches(None, None, None)
    print("self/pid guard ok")


def test_watchdog_reaps_after_live_child_crash_window():
    """Full poll path: a matching job is interrupted and killed on both platforms."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        storage = StorageManager(root)
        ledger = JobLedger(root)
        _flow(storage, "REAP-WIN")
        owner = _sleep_child()          # simulate a live owner that will be killed
        child = _sleep_child()
        try:
            job = ledger.register(
                "REAP-WIN", pid=child.pid, pgid=pgid_of(child.pid),
                start_ticks=proc_start_ticks(child.pid),
                owner_pid=owner.pid, owner_start_ticks=proc_start_ticks(owner.pid),
            )
            # Killing the owner makes the job an orphan; the watchdog must reap it.
            assert procmod.terminate_process(owner.pid, force=True)
            owner.wait(timeout=10)
            summary = Watchdog(root, stale_after=0.1).poll_once()
            for _ in range(200):
                if child.poll() is not None:
                    break
                time.sleep(0.05)
            assert child.poll() is not None, summary
            assert "REAP-WIN" in summary["interrupted"], summary
            assert job["job_id"]
        finally:
            _force_kill(owner)
            _force_kill(child)
    print("orphan job reap (live owner killed) ok")


def main():
    test_watchdog_process_starts_and_stops()
    test_normal_shutdown_marks_interrupted_and_cleans()
    test_crash_watchdog_kills_group_and_cleans()
    test_startup_reaper_is_idempotent_after_watchdog_death()
    test_only_kill_when_pid_and_starttime_match()
    test_watchdog_kills_stale_heartbeat_even_if_owner_alive()
    test_app_service_starts_and_closes_watchdog()
    test_resident_watchdog_process_reaps_crash()
    test_normal_shutdown_while_build_running()
    test_service_reset_archives_first()
    test_spawn_stop_and_identity_token()
    test_process_tree_termination()
    test_kill_group_member_never_kills_self()
    test_watchdog_reaps_after_live_child_crash_window()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
