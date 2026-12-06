"""Storage lifecycle: ledger, limit gate, cleanup, reset archive, recovery, imports (R38/R46/R49/R63)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.core.storage import GB, StorageManager  # noqa: E402


def _expect(code, fn):
    try:
        fn()
    except AsaError as exc:
        assert exc.code == code, (exc.code, exc.message)
        return exc
    raise AssertionError(f"expected {code}")


def _flow(root: Path, flow_id: str, *, phase: str = "done", asset: Path | None = None) -> Path:
    d = root / "runs" / "flows" / flow_id
    (d / "sessions").mkdir(parents=True, exist_ok=True)
    (d / "rounds" / "r00").mkdir(parents=True, exist_ok=True)
    (d / "preprocess").mkdir(parents=True, exist_ok=True)
    events = [{"ts": "2026-01-01T00:00:00+00:00", "kind": "phase", "phase": phase}]
    if asset is not None:
        events.append({"ts": "2026-01-01T00:00:01+00:00", "kind": "done", "asset": str(asset)})
    (d / "flow.json").write_text(json.dumps({
        "schema": "asa.flow/v1", "flow_id": flow_id, "phase": phase, "events": events}))
    (d / "sessions" / "analyst.jsonl").write_text('{"role":"analyst","round":1}\n')
    (d / "report.json").write_text(json.dumps({"schema": "asa.report/v1", "balanced_accuracy": 0.81}))
    (d / "rounds" / "r00" / "model.joblib").write_bytes(b"model-bytes" * 1000)
    (d / "rounds" / "r00" / "asset.json").write_text('{"name":"round"}')
    (d / "preprocess" / "unit.npz").write_bytes(b"npz" * 1000)
    (d / "preprocess" / "manifest.csv").write_text("unit_id,subject\n1,s1\n")
    (d / "preprocess" / "report.json").write_text('{"n_units":1}')
    return d


def _asset(root: Path, name: str) -> Path:
    a = root / "assets" / name
    a.mkdir(parents=True)
    (a / "asset.json").write_text(json.dumps({"schema_version": "asa.asset/v1", "name": name}))
    (a / "model.joblib").write_bytes(b"weights" * 500)
    return a


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "data"
        sm = StorageManager(root)  # default = 90% of the data-root disk's free space
        assert GB == 1024 ** 3
        assert sm.recommended_limit_gb > 0
        assert abs(sm.limit_gb - sm.recommended_limit_gb) < 1e-9
        assert sm.limit_source == "recommended_default"
        report = sm.report()
        assert report["disk_total_gb"] and report["disk_free_gb"] is not None
        assert report["recommended_limit_gb"] == round(sm.recommended_limit_gb, 3)
        assert abs(report["recommended_limit_gb"] - report["disk_free_gb"] * 0.9) < 0.01

        asset = _asset(root, "a1")
        flow_dir = _flow(root, "F1", asset=asset)
        (root / "cache").mkdir()
        (root / "cache" / "feat.bin").write_bytes(b"cache")
        (root / "knowledge" / "packs" / "p1").mkdir(parents=True)
        (root / "knowledge" / "packs" / "p1" / "pack.json").write_text("{}")

        usage = sm.usage()
        assert usage["schema"] == "asa.storage/v1"
        assert usage["categories"]["runs"]["files"] == 8
        assert usage["categories"]["assets"]["files"] == 2
        assert usage["categories"]["cache"]["bytes"] == 5
        assert usage["over_limit"] is False

        # --- ledger -----------------------------------------------------
        entry = sm.register(flow_dir, category="runs", flow_id="F1")
        assert entry["action"] == "register" and entry["files"] == 8 and entry["size"] > 0
        assert sm.ledger(flow_id="F1")[0]["path"] == str(flow_dir.resolve())
        # core.preprocess/build pass an ``asa.ledger/v1`` dict through register()
        hook = sm.register({"schema": "asa.ledger/v1", "action": "create", "kind": "preprocess",
                            "flow_id": "F1", "path": str(flow_dir / "preprocess"),
                            "status": "ok", "manifest_sha256": "abc"})
        assert hook["action"] == "create" and hook["kind"] == "preprocess"
        assert hook["category"] == "runs" and hook["manifest_sha256"] == "abc"
        assert sm.ledger(flow_id="F1")[-1]["status"] == "ok"
        outside = tmp / "outside.txt"
        outside.write_text("not in data root")
        _expect("F-001", lambda: sm.register(outside))

        # --- limit gate blocks new generation (R38.2) ------------------
        small = StorageManager(root, limit_gb=usage["used_bytes"] / GB / 2)
        exc = _expect("F-080", small.ensure_capacity)
        assert exc.detail["over_limit"] is True
        _expect("F-080", lambda: small.ensure_capacity(need_bytes=10 * GB))
        big = StorageManager(root, limit_gb=5.0)
        assert big.ensure_capacity(need_bytes=0)["used_bytes"] > 0
        _expect("F-001", lambda: sm.set_limit_gb(0))

        # --- success cleanup keeps trace, deletes intermediates --------
        deleted_model = flow_dir / "rounds" / "r00" / "model.joblib"
        res = sm.cleanup_success("F1")
        assert res["mode"] == "success" and res["deleted_files"] >= 3
        assert not deleted_model.exists()
        assert not (flow_dir / "rounds" / "r00" / "asset.json").exists()
        assert not (flow_dir / "preprocess" / "unit.npz").exists()
        assert (flow_dir / "preprocess" / "manifest.csv").exists()
        assert (flow_dir / "preprocess" / "report.json").exists()
        assert (flow_dir / "flow.json").exists()
        assert (flow_dir / "report.json").exists()
        assert (flow_dir / "sessions" / "analyst.jsonl").exists()
        flow_data = json.loads((flow_dir / "flow.json").read_text())
        assert flow_data["events"][-1]["kind"] == "cleanup"
        assert flow_data["events"][-1]["mode"] == "success"

        # --- failure cleanup keeps the minimal failure record ----------
        f2 = _flow(root, "F2", phase="failed")
        res = sm.cleanup_failure("F2", keep_logs=True)
        assert res["mode"] == "failure"
        assert (f2 / "failure.json").exists()
        assert (f2 / "sessions" / "analyst.jsonl").exists()
        assert not (f2 / "rounds" / "r00" / "model.joblib").exists()
        assert not (f2 / "preprocess" / "unit.npz").exists()
        failure = json.loads((f2 / "failure.json").read_text())
        assert failure["schema"] == "asa.failure/v1" and failure["phase"] == "failed"
        # keep_logs=False removes the transcripts but keeps the record
        f3 = _flow(root, "F3", phase="failed")
        sm.cleanup_failure("F3", keep_logs=False)
        assert (f3 / "failure.json").exists()
        assert not (f3 / "sessions" / "analyst.jsonl").exists()

        # --- imports: pointer manifest, source never touched ----------
        src = tmp / "external.npz"
        src.write_bytes(b"external-data")
        imp = sm.register_import("external", src, flow_id="F1", dims={"channels": 19})
        assert imp["copied"] is False and imp["size"] == 13 and imp["sha256"]
        assert Path(imp["source_path"]) == src.resolve()
        assert (root / "imports" / "external" / "manifest.json").exists()
        assert sm.check_imports()["all_ok"]
        src.write_bytes(b"external-data-changed")
        assert sm.check_imports()["changed"][0]["name"] == "external"
        src.write_bytes(b"external-data")
        assert sm.check_imports()["all_ok"]
        snap_manifest = sm.register_import(
            "external", src, copied=True, snapshot_path=src, compute_hash=False)
        assert snap_manifest["name"] == "external-2" and snap_manifest["copied"] is True

        # --- reset: archive small trace, delete products, keep sources --
        export = tmp / "exports" / "a1-export.zip"
        export.parent.mkdir()
        export.write_bytes(b"export")
        before_src = src.read_bytes()
        out = sm.reset("F1", reason="done with task",
                       exported=[{"path": str(export), "kind": "asset"}])
        assert out["schema"] == "asa.reset/v1"
        assert not flow_dir.exists() and not asset.exists()
        assert src.read_bytes() == before_src, "reset must never touch user source files"
        assert export.exists(), "exports outside the data root stay untouched"
        archive = Path(out["archive"]["path"])
        assert archive.exists() and archive.parent == (root / "history")
        assert out["archive"]["sha256"]
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            assert "MANIFEST.json" in names
            assert any(n.endswith("F1/flow.json") for n in names), names
            assert any(n.endswith("F1/sessions/analyst.jsonl") for n in names), names
            assert any(n.endswith("F1/report.json") for n in names), names
            assert not any(n.endswith(".npz") or n.endswith(".joblib") for n in names), names
            manifest = json.loads(zf.read("MANIFEST.json"))
            assert manifest["schema"] == "asa.reset-archive/v1"
            assert manifest["exported"][0]["path"] == str(export)
            assert manifest["exported"][0]["sha256"], "exported names+hash are archived"
        resets = sm.resets()
        assert len(resets) == 1
        row = resets[0]
        assert row["flow_id"] == "F1" and row["reason"] == "done with task"
        assert row["archive_sha256"] == out["archive"]["sha256"]
        assert row["deleted_bytes"] > 0 and row["deleted_paths"] == 2
        assert not (root / "imports" / "index.jsonl").exists(), "reset drops imports pointer manifests (R63)"
        assert not (root / "imports" / "external" / "manifest.json").exists()
        assert sm.list_imports() == []
        # cache is not part of reset (R40/R46)
        assert (root / "cache" / "feat.bin").exists()
        # bad ids cannot escape the data root
        _expect("F-001", lambda: sm.reset("../escape"))
        _expect("F-001", lambda: sm.clear_all(["nope"]))

        # --- one-click clear: delete, no archive -----------------------
        before = len(sm.resets())
        cleared = sm.clear_all(["cache"], reason="clear cache")
        assert not (root / "cache").exists()
        assert len(sm.resets()) == before + 1
        assert sm.resets()[-1]["action"] == "clear"

        # --- crash recovery / orphan reclamation (R49.3) ---------------
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        r1 = _flow(root, "CRASH", phase="build")
        sm.write_lock("CRASH", pid=dead.pid)
        (r1 / "half.npz.tmp").write_bytes(b"partial")
        alive = _flow(root, "LIVE", phase="build")
        sm.write_lock("LIVE")  # current process is alive
        orphan = root / "runs" / "flows" / "ORPHAN"
        orphan.mkdir(parents=True)
        (orphan / "junk.bin").write_bytes(b"x")
        summary = sm.recover()
        assert "CRASH" in summary["interrupted"], summary
        assert not (root / "runs" / "flows" / "CRASH" / "lock.json").exists()
        assert json.loads((r1 / "flow.json").read_text())["phase"] == "interrupted"
        assert not (r1 / "half.npz.tmp").exists()
        assert "LIVE" not in summary["interrupted"]
        assert (root / "runs" / "flows" / "LIVE" / "lock.json").exists()
        assert str(orphan) in summary["orphan_dirs"]
        assert orphan.exists(), "orphans are reported, not deleted by default"
        summary2 = sm.recover(delete_orphans=True)
        assert not orphan.exists() and str(orphan) in summary2["reclaimed"]
        sm.release_lock("LIVE")
        assert not (alive / "lock.json").exists()

        # --- heartbeat + report ---------------------------------------
        sm.write_lock("F4")
        hb = sm.heartbeat("F4")
        assert hb and hb["heartbeat_at"]
        report = sm.report()
        assert report["schema"] == "asa.storage/v1"
        assert report["history"]["resets"] >= 2
        assert report["locks"] == [] or all("F4" in p for p in report["locks"])
        print("storage ok: used", report["used_bytes"], "bytes;", report["history"], ";",
              len(sm.ledger()), "ledger rows")
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
