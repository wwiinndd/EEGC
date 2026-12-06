"""Unified Flow Finalizer acceptance tests (R96).

Covers the five terminal scenarios: normal completion, user close (normal
shutdown), crash (startup reaper), reset, and interrupted apply outputs; plus
ledger-only deletion, exported-artifact retention and idempotency.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import asa.ui.service as service_mod  # noqa: E402
from asa.agents.lifecycle import FlowLifecycle  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.finalize import FlowFinalizer, finalize_apply_outputs  # noqa: E402
from asa.core.storage import ExportLedger, StorageManager  # noqa: E402
from asa.core.watchdog import JobLedger, startup_reap  # noqa: E402
from asa.ui.service import AppService  # noqa: E402


def _dead_child() -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc


def _flow(storage: StorageManager, flow_id: str, *, phase: str = "build") -> Path:
    d = storage.root / "runs" / "flows" / flow_id
    (d / "sessions").mkdir(parents=True, exist_ok=True)
    (d / "rounds" / "r0").mkdir(parents=True, exist_ok=True)
    (d / "preprocess").mkdir(parents=True, exist_ok=True)
    (d / "flow.json").write_text(json.dumps({
        "schema": "asa.flow/v1", "flow_id": flow_id, "phase": phase,
        "counters": {}, "events": [],
    }), encoding="utf-8")
    (d / "sessions" / "analyst.jsonl").write_text('{"role":"analyst"}\n', encoding="utf-8")
    (d / "sessions" / "evidence.jsonl").write_text('{"role":"evidence"}\n', encoding="utf-8")
    (d / "report.json").write_text('{"schema":"asa.report/v1","balanced_accuracy":0.8}',
                                   encoding="utf-8")
    (d / "provenance.json").write_text('{"flow":"' + flow_id + '"}', encoding="utf-8")
    (d / "rounds" / "r0" / "model.joblib").write_bytes(b"model")
    (d / "preprocess" / "unit.npz").write_bytes(b"npz")
    (d / "preprocess" / "manifest.csv").write_text("unit_id,subject\n1,s1\n", encoding="utf-8")
    return d


def _asset(storage: StorageManager, name: str) -> Path:
    d = storage.root / "assets" / name
    d.mkdir(parents=True)
    (d / "asset.json").write_text(json.dumps({"schema_version": "asa.asset/v1", "name": name}),
                                  encoding="utf-8")
    (d / "model.joblib").write_bytes(b"weights")
    return d


def _attach_asset(storage: StorageManager, flow_dir: Path, asset: Path) -> None:
    data = json.loads((flow_dir / "flow.json").read_text(encoding="utf-8"))
    data["result_asset"] = str(asset)
    data.setdefault("events", []).append({"kind": "done", "asset": str(asset)})
    (flow_dir / "flow.json").write_text(json.dumps(data), encoding="utf-8")


def _outside(tmp: Path, name: str, data: bytes = b"export") -> Path:
    p = tmp / "exports-outside" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _unrelated_tree(storage: StorageManager) -> dict[str, Path]:
    """Files that must survive every finalizer path (ledger-only cleanup)."""
    root = storage.root
    keep = {}
    (root / "assets" / "other").mkdir(parents=True, exist_ok=True)
    keep["other_asset"] = root / "assets" / "other" / "keep.json"
    keep["other_asset"].write_text("keep", encoding="utf-8")
    (root / "runs" / "flows" / "OTHER").mkdir(parents=True, exist_ok=True)
    (root / "runs" / "flows" / "OTHER" / "flow.json").write_text(
        '{"schema":"asa.flow/v1","flow_id":"OTHER","phase":"done"}', encoding="utf-8")
    keep["other_flow"] = root / "runs" / "flows" / "OTHER" / "keep.txt"
    keep["other_flow"].write_text("keep", encoding="utf-8")
    (root / "cache").mkdir(exist_ok=True)
    keep["cache"] = root / "cache" / "shared.bin"
    keep["cache"].write_bytes(b"shared")
    (root / "knowledge").mkdir(exist_ok=True)
    keep["knowledge"] = root / "knowledge" / "pack.json"
    keep["knowledge"].write_text("{}", encoding="utf-8")
    (root / "user-source.txt").write_text("user data", encoding="utf-8")
    keep["user_source"] = root / "user-source.txt"
    return keep


def _assert_kept(keep: dict[str, Path]) -> None:
    for name, p in keep.items():
        assert p.exists(), f"finalizer deleted unrelated path: {name} ({p})"


def test_normal_completion_uses_finalizer():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        flow_dir = _flow(storage, "DONE", phase="done")
        asset = _asset(storage, "final")
        _attach_asset(storage, flow_dir, asset)
        keep = _unrelated_tree(storage)

        out = FlowFinalizer(storage, "DONE").finalize("done")
        assert out["schema"] == "asa.finalize/v1" and out["status"] == "done"
        assert out["changed"] is True
        assert (flow_dir / "flow.json").exists()
        assert (flow_dir / "report.json").exists()
        assert (flow_dir / "sessions" / "analyst.jsonl").exists()
        assert (flow_dir / "provenance.json").exists()
        assert not (flow_dir / "rounds" / "r0" / "model.joblib").exists()
        # R38/R42: keep_preprocess defaults to True (same as the UI wizard);
        # the bundle stays and the ledger records the keep decision.
        assert (flow_dir / "preprocess" / "unit.npz").exists()
        assert out["preprocess"]["kept"] == [str(flow_dir / "preprocess")], out
        assert any(r.get("action") == "keep" and r.get("kind") == "preprocess"
                   and r.get("flow_id") == "DONE" for r in storage.ledger()),             storage.ledger()
        assert asset.exists(), "the final asset is kept on success"
        marker = json.loads((flow_dir / "finalized.json").read_text())
        assert marker["status"] == "done" and marker["keep_preprocess"] is True
        _assert_kept(keep)
        again = FlowFinalizer(storage, "DONE").finalize("done")
        assert again["changed"] is False and again["idempotent"] is True
        assert again["deleted"] == []
        # no duplicate keep row on the idempotent second call
        assert len([r for r in storage.ledger()
                    if r.get("action") == "keep" and r.get("kind") == "preprocess"]) == 1
        # explicit keep_preprocess=False cleans the whole bundle (not just npz)
        clean_dir = _flow(storage, "CLEAN", phase="done")
        assert (clean_dir / "preprocess" / "unit.npz").exists()
        cleaned = FlowFinalizer(storage, "CLEAN").finalize("done", keep_preprocess=False)
        assert not (clean_dir / "preprocess").exists(), cleaned
        assert cleaned["preprocess"]["cleaned"] == [str(clean_dir / "preprocess")], cleaned
        row = [r for r in storage.ledger()
               if r.get("action") == "cleanup" and r.get("kind") == "preprocess"
               and r.get("flow_id") == "CLEAN"]
        assert row and row[0]["reason"] == "build_succeeded", row
        again_clean = FlowFinalizer(storage, "CLEAN").finalize("done", keep_preprocess=False)
        assert again_clean["changed"] is False and again_clean["idempotent"] is True
        print("normal completion finalizer ok (keep default / explicit clean)")


def test_user_close_interrupted_keeps_exports():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        flow_dir = _flow(storage, "CLOSE", phase="build")
        unexported = _asset(storage, "unexported")
        exported_asset = _asset(storage, "exported")
        _attach_asset(storage, flow_dir, unexported)
        _attach_asset(storage, flow_dir, exported_asset)
        keep = _unrelated_tree(storage)

        # User exported the asset, the report and one transcript before closing.
        dest_asset = _outside(tmp, "exported-asset.zip")
        dest_report = _outside(tmp, "report.json", (flow_dir / "report.json").read_bytes())
        dest_transcript = _outside(tmp, "analyst.jsonl", b'{"role":"analyst"}\n')
        storage.record_export(kind="asset", source_path=exported_asset,
                              export_path=dest_asset, flow_id="CLOSE", actor="user")
        storage.record_export(kind="report", source_path=flow_dir / "report.json",
                              export_path=dest_report, flow_id="CLOSE", actor="user")
        storage.record_export(kind="transcript", source_path=flow_dir / "sessions" / "analyst.jsonl",
                              export_path=dest_transcript, flow_id="CLOSE", actor="user")
        assert storage.is_exported(exported_asset, flow_id="CLOSE")
        assert storage.is_exported(flow_dir / "report.json")
        # Export ledger is idempotent and verifiable.
        dup = storage.record_export(kind="asset", source_path=exported_asset,
                                    export_path=dest_asset, flow_id="CLOSE")
        assert dup.get("deduped") is True
        assert storage.exports.check()["all_ok"]

        guard = FlowLifecycle(storage, "CLOSE", heartbeat_interval=0.1)
        out = guard.interrupt("normal shutdown")
        assert out["cleanup"]["status"] == "interrupted", out

        flow = json.loads((flow_dir / "flow.json").read_text())
        assert flow["phase"] == "interrupted"
        assert (flow_dir / "interrupted.json").exists()
        assert (flow_dir / "finalized.json").exists()
        # exported artifacts stay, unexported ones are removed
        assert exported_asset.exists() and not unexported.exists()
        assert (flow_dir / "report.json").exists()
        assert (flow_dir / "sessions" / "analyst.jsonl").exists()
        assert not (flow_dir / "sessions" / "evidence.jsonl").exists()
        assert not (flow_dir / "rounds").exists()
        assert not (flow_dir / "preprocess").exists()
        assert not (flow_dir / "lock.json").exists()
        # outside exports and user files are untouched
        for p in (dest_asset, dest_report, dest_transcript):
            assert p.exists()
        _assert_kept(keep)
        again = FlowFinalizer(storage, "CLOSE").finalize("interrupted", reason="again")
        assert again["changed"] is False and again["idempotent"] is True
        # a late "failed" must not downgrade an interrupted flow
        late = FlowFinalizer(storage, "CLOSE").finalize("failed", reason="late")
        assert late["changed"] is False
        assert json.loads((flow_dir / "flow.json").read_text())["phase"] == "interrupted"
        print("user close / interrupted exports ok")


def test_crash_startup_reaper_cleans_unexported():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        ledger = JobLedger(storage.root)
        flow_dir = _flow(storage, "CRASH", phase="build")
        asset = _asset(storage, "crash-asset")
        _attach_asset(storage, flow_dir, asset)
        exported = _asset(storage, "crash-exported")
        storage.record_export(kind="asset", source_path=exported,
                              export_path=_outside(tmp, "crash-exported.zip"),
                              flow_id="CRASH", actor="user")
        keep = _unrelated_tree(storage)

        # half-written and completed apply outputs
        partial = storage.root / "runs" / "apply" / "partial"
        partial.mkdir(parents=True)
        (partial / "predictions.csv").write_text("unit,p\n1,0.5\n", encoding="utf-8")
        storage.record_apply(partial, "start", flow_id=None, mode="batch")
        done = storage.root / "runs" / "apply" / "done"
        done.mkdir(parents=True)
        (done / "predictions.csv").write_text("unit,p\n1,0.5\n", encoding="utf-8")
        (done / "report.json").write_text('{"schema_version":"asa.apply/v1"}', encoding="utf-8")
        storage.record_apply(done, "start", flow_id=None, mode="batch")
        storage.record_apply(done, "done", flow_id=None, mode="batch")
        unregistered = storage.root / "runs" / "apply" / "unregistered"
        unregistered.mkdir(parents=True)
        (unregistered / "predictions.csv").write_text("x", encoding="utf-8")

        dead = _dead_child()
        ledger.register("CRASH", pid=dead.pid, pgid=999999,
                        start_ticks=None, owner_pid=dead.pid,
                        owner_start_ticks=None)
        summary = startup_reap(storage.root, storage=storage)
        assert "CRASH" in summary["reaped"]["interrupted"], summary
        flow = json.loads((flow_dir / "flow.json").read_text())
        assert flow["phase"] == "interrupted"
        assert not asset.exists(), "unexported asset is removed on crash"
        assert exported.exists(), "exported asset is kept"
        assert not (flow_dir / "rounds").exists()
        _assert_kept(keep)
        assert not partial.exists(), "half-written apply output is removed"
        assert done.exists(), "completed apply output is kept"
        assert unregistered.exists(), "unregistered apply dirs are never deleted"
        assert not JobLedger(storage.root).active_jobs()
        again = startup_reap(storage.root, storage=storage)
        assert "CRASH" not in again["reaped"]["interrupted"]
        print("crash startup reaper ok")


def test_reset_archives_first_then_deletes():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        flow_dir = _flow(storage, "RESET", phase="done")
        asset = _asset(storage, "reset-asset")
        _attach_asset(storage, flow_dir, asset)
        exported = _outside(tmp, "reset-asset.zip")
        storage.record_export(kind="asset", source_path=asset, export_path=exported,
                              flow_id="RESET", actor="user")
        keep = _unrelated_tree(storage)

        out = FlowFinalizer(storage, "RESET").finalize("reset", reason="test reset")
        assert out["schema"] == "asa.finalize/v1" and out["status"] == "reset"
        assert out["changed"] is True
        assert not flow_dir.exists() and not asset.exists()
        archive = Path(out["archive"]["path"])
        assert archive.exists() and archive.parent == (storage.root / "history")
        import zipfile
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            assert any(n.endswith("flow.json") for n in names), names
            assert any(n.endswith("report.json") for n in names), names
            manifest = json.loads(zf.read("MANIFEST.json"))
            assert any((e.get("path") == str(exported)) for e in manifest.get("exported", []))
        row = storage.resets()[-1]
        assert row["flow_id"] == "RESET" and row["archive_sha256"]
        assert row["reason"] == "test reset"
        _assert_kept(keep)
        # A reset while a guard is "running" marks interrupted without cleanup,
        # so the archive still contains report/logs (R96.5: archive first).
        flow2 = _flow(storage, "RESET2", phase="build")
        _asset(storage, "reset2-asset")
        guard = FlowLifecycle(storage, "RESET2", heartbeat_interval=0.1)
        guard.interrupt("reset", cleanup=False)
        assert (flow2 / "report.json").exists(), "reset archive must see the report"
        reset2 = FlowFinalizer(storage, "RESET2").finalize("reset", reason="running reset")
        assert reset2["changed"] is True and not flow2.exists()
        import zipfile
        with zipfile.ZipFile(reset2["archive"]["path"]) as zf:
            names = zf.namelist()
            assert any(n.endswith("flow.json") for n in names)
            assert any(n.endswith("report.json") for n in names)
        again = FlowFinalizer(storage, "RESET").finalize("reset", reason="again")
        assert again["changed"] is False and again["idempotent"] is True
        assert len([r for r in storage.resets()
                    if r.get("flow_id") == "RESET" and r.get("action") == "reset"]) == 1
        print("reset archive-first ok")


def test_apply_outputs_completed_kept_partial_deleted():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        root = storage.root
        done = root / "runs" / "apply" / "done"
        done.mkdir(parents=True)
        (done / "predictions.csv").write_text("u,p\n1,0.4\n", encoding="utf-8")
        (done / "report.json").write_text('{"schema_version":"asa.apply/v1"}', encoding="utf-8")
        storage.record_apply(done, "start")
        storage.record_apply(done, "done")
        partial = root / "runs" / "apply" / "partial"
        partial.mkdir(parents=True)
        (partial / "predictions.csv").write_text("u,p\n1,0.4\n", encoding="utf-8")
        storage.record_apply(partial, "start")
        exported_partial = root / "runs" / "apply" / "exported-partial"
        exported_partial.mkdir(parents=True)
        (exported_partial / "predictions.csv").write_text("u,p\n1,0.4\n", encoding="utf-8")
        storage.record_apply(exported_partial, "failed")
        storage.record_export(kind="apply", source_path=exported_partial,
                              export_path=_outside(tmp, "apply.zip"))
        unregistered = root / "runs" / "apply" / "manual"
        unregistered.mkdir(parents=True)
        (unregistered / "predictions.csv").write_text("keep", encoding="utf-8")

        res = finalize_apply_outputs(storage)
        assert done.exists(), "completed apply output kept"
        assert not partial.exists(), "half-written apply output deleted"
        assert exported_partial.exists(), "exported partial output kept"
        assert unregistered.exists(), "ledger-only: manual dir untouched"
        assert len(res["deleted"]) == 1, res
        again = finalize_apply_outputs(storage)
        assert again["changed"] is False and again["deleted"] == []
        print("apply output finalize ok")


def test_failed_flow_keeps_failure_record():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        flow_dir = _flow(storage, "FAILED", phase="failed")
        asset = _asset(storage, "failed-asset")
        _attach_asset(storage, flow_dir, asset)
        keep = _unrelated_tree(storage)

        out = FlowFinalizer(storage, "FAILED").finalize("failed", reason="build failed")
        assert out["status"] == "failed" and out["changed"] is True
        assert (flow_dir / "failure.json").exists()
        assert (flow_dir / "flow.json").exists()
        assert not (flow_dir / "rounds" / "r0" / "model.joblib").exists()
        # R38/R42: a failed flow never leaves a partial preprocessing bundle.
        assert not (flow_dir / "preprocess").exists()
        assert out["preprocess"]["cleaned"] == [str(flow_dir / "preprocess")], out
        assert any(r.get("action") == "cleanup" and r.get("kind") == "preprocess"
                   and r.get("reason") == "flow_failed" for r in storage.ledger())
        assert asset.exists(), "assets created by the flow are kept for inspection"
        marker = json.loads((flow_dir / "finalized.json").read_text())
        assert marker["status"] == "failed"
        _assert_kept(keep)
        again = FlowFinalizer(storage, "FAILED").finalize("failed")
        assert again["changed"] is False and again["idempotent"] is True
        print("failed flow finalizer ok")


def test_service_apply_failure_cleans_half_product():
    import asa.ui.service as service_mod
    from asa.core.errors import AsaError
    from asa.ui.service import AppService

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "data"
        root.mkdir()
        svc = AppService(tmp / "config.json")
        svc.save_settings({"data_root": str(root), "api_key": "x"})
        # a completed apply output from an earlier run must survive the sweep
        done = root / "runs" / "apply" / "earlier"
        done.mkdir(parents=True)
        (done / "report.json").write_text('{"schema_version":"asa.apply/v1"}', encoding="utf-8")
        (done / "predictions.csv").write_text("u,p\n1,0.2\n", encoding="utf-8")
        storage = svc._storage()
        storage.record_apply(done, "start")
        storage.record_apply(done, "done")

        original = service_mod.apply_path

        def fake_apply(asset, inp, out, **kw):
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "predictions.csv").write_text("u,p\n1,0.1\n", encoding="utf-8")
            raise AsaError("F-270", "simulated interruption")

        service_mod.apply_path = fake_apply
        try:
            out_dir = root / "runs" / "apply" / "interrupted"
            res = svc.apply({"asset": "missing", "input": "missing.npz", "out": str(out_dir)})
        finally:
            service_mod.apply_path = original
        assert res["ok"] is False and res["code"] == "F-270"
        assert not out_dir.exists(), "half-written apply output must be removed"
        assert done.exists(), "completed apply output must be kept"
        rows = storage.apply_outputs()
        states = {Path(r["path"]).name: r["state"] for r in rows}
        assert states.get("interrupted") == "failed", states
        assert states.get("earlier") == "done", states
        print("service apply interruption cleanup ok")


def test_ledger_only_guard():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        flow_dir = _flow(storage, "GUARD", phase="build")
        fin = FlowFinalizer(storage, "GUARD")
        fin.track_products()
        tracked = fin._tracked_roots()
        try:
            fin._assert_deletable(storage.root / "cache" / "x.bin", tracked)
        except Exception as exc:  # noqa: BLE001
            assert getattr(exc, "code", None) == "F-001"
        else:
            raise AssertionError("shared cache deletion must be refused")
        try:
            fin._assert_deletable(storage.root / "assets" / "other" / "keep.json", tracked)
        except Exception as exc:  # noqa: BLE001
            assert getattr(exc, "code", None) == "F-001"
        else:
            raise AssertionError("untracked path deletion must be refused")
        # tracked paths inside this flow are allowed
        fin._assert_deletable(flow_dir / "report.json", tracked)
        ledger = storage.ledger(flow_id="GUARD")
        assert any(r.get("action") == "track" and r.get("path") == str(flow_dir.resolve())
                   for r in ledger)
        print("ledger-only guard ok")


def test_apply_sweep_handles_flow_scoped_rows():
    """Regression (t12): flow-scoped apply rows must not be skipped by the sweep."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        storage = StorageManager(tmp / "data")
        root = storage.root

        def out(name, flow_id, complete):
            d = root / "runs" / "apply" / name
            d.mkdir(parents=True)
            (d / "predictions.csv").write_text("u,p\n1,0.2\n", encoding="utf-8")
            if complete:
                (d / "report.json").write_text('{"schema_version":"asa.apply/v1"}', encoding="utf-8")
            storage.record_apply(d, "done" if complete else "start", flow_id=flow_id)
            return d

        f1_half = out("f1-half", "FLOW-1", False)
        f1_done = out("f1-done", "FLOW-1", True)
        f2_half = out("f2-half", "FLOW-2", False)

        # global sweep (startup reaper): all flow-scoped half outputs are removed
        res = finalize_apply_outputs(storage)
        assert not f1_half.exists() and not f2_half.exists(), res
        assert f1_done.exists(), "completed output must be kept"
        assert len(res["deleted"]) == 2, res

        # per-flow sweep only touches that flow
        f1_half2 = out("f1-half2", "FLOW-1", False)
        f2_half2 = out("f2-half2", "FLOW-2", False)
        res2 = FlowFinalizer(storage, "FLOW-1").finalize_apply_outputs()
        assert not f1_half2.exists() and f2_half2.exists(), res2

        # service.apply failure with an active flow must clean its own half output
        svc = AppService(config_path=tmp / "cfg.json")
        svc.settings = {**svc.settings, "data_root": str(root)}
        svc._flow_id = "FLOW-3"
        out_dir = root / "runs" / "apply" / "svc-half"
        storage.record_apply(out_dir, "start", flow_id="FLOW-3")
        original = service_mod.apply_path

        def fake_apply(asset, inp, out, **kw):
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "predictions.csv").write_text("u,p\n1,0.1\n", encoding="utf-8")
            raise AsaError("F-270", "simulated interruption")

        service_mod.apply_path = fake_apply
        try:
            res3 = svc.apply({"asset": "missing", "input": "missing.npz", "out": str(out_dir)})
        finally:
            service_mod.apply_path = original
        assert res3["ok"] is False
        assert not out_dir.exists(), "flow-scoped half apply output must be removed"
        print("flow-scoped apply sweep ok")


def main():
    test_normal_completion_uses_finalizer()
    test_user_close_interrupted_keeps_exports()
    test_crash_startup_reaper_cleans_unexported()
    test_reset_archives_first_then_deletes()
    test_apply_outputs_completed_kept_partial_deleted()
    test_failed_flow_keeps_failure_record()
    test_service_apply_failure_cleans_half_product()
    test_apply_sweep_handles_flow_scoped_rows()
    test_ledger_only_guard()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
