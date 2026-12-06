"""Desktop UI service + JS smoke acceptance tests (T5/T11/T18/T21; run as a script).

Covers R57/R70/R75/R85, the R96 lifecycle UI (T11), the blue/white modal + storage
UI (T18), and the t21 topology/dynamic-max UI: file/directory picker
bridge, first-run help flag, blocking approval API, preprocessing-only entry,
asset detail/export/delete, storage usage/limit/one-click clear, reference
labels in apply, window-close guard, interrupted cleanup summary, startup
reaper report, export ledger/cleanable outputs, and reset preview + double
confirmation, plus the headless JS smoke test for ``ui/web/app.js``.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from asa.agents.lifecycle import FlowLifecycle  # noqa: E402
from asa.core.build import BuildSpec, build_asset  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402
from asa.core.storage import StorageManager  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402
from asa.ui import server as ui_server  # noqa: E402
from asa.ui.api import API_METHODS, Api  # noqa: E402
from asa.ui.rpc import RPC_SPEC, dispatch, method_names  # noqa: E402
from asa.core.errors import AsaError
from asa.ui.service import AppService, _default_agent_details  # noqa: E402
from asa.ui.shutdown import closing_guard, job_active  # noqa: E402


def signal(rng, label, n_channels=4, n_times=600, sfreq=200.0):
    t = np.arange(n_times) / sfreq
    amp = 3.0 if int(label) else 0.5
    return amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))


def make_npz(path: Path) -> None:
    rng = np.random.default_rng(0)
    X, y, sub = [], [], []
    for i in range(6):
        for k in range(4):
            label = k % 2
            X.append(signal(rng, label))
            y.append(label)
            sub.append(f"S{i:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub),
             sfreq=200.0, unit_ids=np.array([f"S{i:03d}_r{k}" for i in range(6) for k in range(4)]))


def write_edf(path: Path, seed: int = 1, n_times: int = 1200) -> Path:
    import mne

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    raw = mne.io.RawArray(rng.normal(0, 1, (4, n_times)).astype("float64") * 1e-4,
                          mne.create_info(["Fz", "Cz", "Pz", "Oz"], 200.0, "eeg"),
                          verbose="ERROR")
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")
    return path


def build_demo_asset(root: Path, dataset) -> Path:
    train = type(dataset)(units=[u for u in dataset.units if u.subject < "S004"],
                          source_format=dataset.source_format, sfreq=dataset.sfreq,
                          channels=dataset.channels, classes=dataset.classes,
                          label_map=dataset.label_map, unit_mapping=dataset.unit_mapping)
    val = type(dataset)(units=[u for u in dataset.units if u.subject >= "S004"],
                        source_format=dataset.source_format, sfreq=dataset.sfreq,
                        channels=dataset.channels, classes=dataset.classes,
                        label_map=dataset.label_map, unit_mapping=dataset.unit_mapping)
    spec = BuildSpec(name="demo", preprocessing=PreprocessSpec(
        bandpass=None, notch=None, window_s=2.0, step_s=2.0), adaptation={"kind": "none"})
    out = root / "assets" / "demo"
    build_asset(train, val, out, spec)
    return out


def section_settings_and_pickers(svc: AppService, root: Path) -> None:
    print("[settings + first-run help + pickers]")
    s = svc.get_settings()
    assert s["help_seen"] is False, s
    assert s["language"] == "zh" and s["storage_limit_gb"] is None
    assert s["agent_max_output_tokens"] == 80_000, s
    assert s["agent_max_versions"] == 4, s
    rep = svc.storage_report()
    assert rep["limit_source"] == "recommended_default", rep
    for key in ("disk_total_gb", "disk_free_gb", "recommended_limit_gb",
                "max_limit_gb", "max_limit_bytes", "config_limit_gb",
                "effective_limit_gb", "recommended_fraction", "limit_gb",
                "limit_warning", "over_max", "adopt_available"):
        assert key in rep, key
    assert rep["recommended_fraction"] == 0.9 and rep["max_limit_gb"] > 0
    assert rep["config_limit_gb"] is None
    assert abs(rep["effective_limit_gb"] - rep["max_limit_gb"]) < 0.01
    svc.save_settings({"help_seen": True})
    assert svc.get_settings()["help_seen"] is True
    svc._job["status"] = "running"
    try:
        svc.save_settings({"agent_max_output_tokens": 90_000})
    except AsaError as exc:
        assert exc.code == "F-001" and exc.detail.get("reason") == "SETTINGS_LOCKED_WHILE_RUNNING"
    else:
        raise AssertionError("changing output budget while running must be rejected")
    finally:
        svc._job["status"] = "idle"
    svc.save_settings({"agent_max_output_tokens": 90_000})
    assert svc.get_settings()["agent_max_output_tokens"] == 90_000
    svc._job["status"] = "running"
    try:
        svc.save_settings({"agent_max_versions": 6})
    except AsaError as exc:
        assert exc.detail.get("reason") == "SETTINGS_LOCKED_WHILE_RUNNING"
    else:
        raise AssertionError("changing audit rounds while running must be rejected")
    finally:
        svc._job["status"] = "idle"
    svc.save_settings({"agent_max_versions": 6})
    assert svc.get_settings()["agent_max_versions"] == 6
    again = AppService(root / "config.json")
    assert again.get_settings()["help_seen"] is True, "help flag persists in the user config"
    print("  first-run help flag persists")

    seen = {}

    def fake_dialog(kind, **kwargs):
        seen["kind"] = kind
        seen.update(kwargs)
        return "/tmp/chosen.npz"

    picked = AppService(root / "config2.json", dialog_backend=fake_dialog)
    res = picked.choose_path({"kind": "file", "purpose": "data"})
    assert res == {"ok": True, "path": "/tmp/chosen.npz"}, res
    assert seen["kind"] == "file" and seen["file_types"], seen
    res = picked.choose_path({"kind": "dir", "purpose": "any"})
    assert res["ok"] and seen["kind"] == "dir"
    assert picked.choose_path({"kind": "save", "purpose": "asset"})["ok"]
    print("  file/dir/save pickers route through the dialog bridge")

    cancelled = AppService(root / "config3.json",
                           dialog_backend=lambda *a, **k: None)
    res = cancelled.choose_path({"kind": "file"})
    assert res["ok"] is False and res["cancelled"] is True, res

    def broken(*args, **kwargs):
        raise RuntimeError("no display")

    failed = AppService(root / "config4.json", dialog_backend=broken)
    res = failed.choose_path({"kind": "file"})
    assert res["ok"] is False and "无法打开文件选择对话框" in res["message"], res
    print("  cancel/headless failures are structured, never crash")


def section_assets(svc: AppService, root: Path, asset_dir: Path) -> None:
    print("[asset list/detail/export/delete]")
    rows = svc.list_assets()
    assert len(rows) == 1, rows
    row = rows[0]
    assert row["asset_class"] == "full" and row["requires_batch"] is False
    assert row["apply_modes"] == ["batch", "single", "segment"]
    assert row["size_bytes"] > 0 and row["n_files"] >= 2
    assert row["path"] == str(asset_dir)
    print("  list includes class/modes/size")

    res = svc.asset_detail({"path": str(asset_dir)})
    assert res["ok"], res
    d = res["detail"]
    assert d["name"] == "demo" and d["valid"] is True and d["requires_batch"] is False
    assert d["files"] and any(f["path"] == "asset.json" for f in d["files"])
    assert d["raw"]["schema_version"] == "asa.asset/v1"
    assert d["validation"]["metrics"]["balanced_accuracy"] is not None
    print(f"  detail: {d['n_files']} files, BA={d['validation']['metrics']['balanced_accuracy']:.3f}")

    res = svc.asset_detail({"name": "missing"})
    assert res["ok"] is False and res["code"] == "F-273", res
    res = svc.asset_detail({"path": str(root / "outside")})
    assert res["ok"] is False and res["code"] == "F-001", res

    exp = svc.export_asset({"path": str(asset_dir), "dest": str(root / "exports"),
                            "license": "CC-BY-4.0", "archive": True})
    assert exp["ok"], exp
    zpath = Path(exp["path"])
    assert zpath.is_file() and zpath.suffix == ".zip" and zpath.name.startswith("demo-")
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("MANIFEST.json"))
    assert "asset.json" in names and "MANIFEST.json" in names
    assert manifest["license"] == "CC-BY-4.0" and manifest["files"]
    assert manifest["asset"]["name"] == "demo"
    assert exp["result"]["n_files"] == len(manifest["files"])
    print(f"  export zip: {exp['result']['n_files']} files + MANIFEST/license")

    api = Api(svc)
    assert api.asset_detail({"path": str(asset_dir)})["ok"]
    assert api.storage_report()["ok"]
    print("  js_api bridge exposes the new read-only calls")

    dele = svc.delete_asset({"path": str(asset_dir)})
    assert dele["ok"] and not asset_dir.exists(), dele
    assert svc.list_assets() == [], "deleted asset disappears from the list"
    bad = svc.delete_asset({"path": str(root / "outside")})
    assert bad["ok"] is False and bad["code"] == "F-001", bad

    # import the exported zip back (t31 regression for the asset import UI/API)
    imp = svc.import_asset({"src": exp["path"], "name": "demo-imported",
                            "license": "Apache-2.0"})
    assert imp["ok"] and Path(imp["result"]["dir"]).exists(), imp
    assert len(svc.list_assets()) == 1
    assert imp["result"]["license"] == "Apache-2.0"
    assert imp["result"]["imported_from"]["source"].endswith(".zip")
    imported_delete = svc.delete_asset({"path": imp["result"]["dir"]})
    assert imported_delete["ok"] and svc.list_assets() == []
    print("  delete is limited to assets/; export zip imports/deletes cleanly")


def section_storage(svc: AppService, root: Path) -> None:
    print("[storage usage/limit/one-click clear]")
    (root / "cache").mkdir(parents=True, exist_ok=True)
    (root / "cache" / "x.bin").write_bytes(b"x" * 1024)
    rep = svc.storage_report()
    assert rep["ok"] and rep["used_bytes"] >= 1024, rep
    assert rep["categories"]["cache"]["bytes"] >= 1024
    assert rep["limit_source"] == "recommended_default" and rep["ledger_lines"] >= 0
    assert abs(rep["max_limit_gb"] - rep["recommended_limit_gb"]) < 0.01
    assert rep["config_limit_gb"] is None
    assert abs(rep["effective_limit_gb"] - rep["max_limit_gb"]) < 0.01
    print(f"  usage: {rep['used_gb']} GB / max {rep['max_limit_gb']:.2f} GB (90% free)")

    limit = 2 if rep["max_limit_gb"] >= 2 else round(rep["max_limit_gb"], 3)
    res = svc.set_storage_limit({"storage_limit_gb": limit})
    assert res["ok"] and res["limit_gb"] == limit
    assert svc.get_settings()["storage_limit_gb"] == limit
    print("  limit persists via settings")

    res = svc.clear_storage({"parts": ["cache"]})
    assert res["ok"] and res["result"]["deleted_bytes"] >= 1024, res
    assert not (root / "cache" / "x.bin").exists()
    assert res["usage"]["categories"]["cache"]["bytes"] == 0
    assert res["usage"]["used_bytes"] < rep["used_bytes"]
    bad = svc.clear_storage({"parts": ["nope"]})
    assert bad["ok"] is False and bad["code"] == "F-001"
    print("  one-click clear deletes selected categories and records usage")

    # over-limit blocks new preprocessing work (R38)
    svc.set_storage_limit({"storage_limit_gb": 1e-9})
    edf = write_edf(root / "native" / "s1.edf")
    res = svc.only_preprocess({"asset": "missing", "input": str(edf)})
    assert res["ok"] is False and res["code"] == "F-080", res
    restore = min(5, svc.storage_report()["max_limit_gb"])
    svc.set_storage_limit({"storage_limit_gb": restore})
    print("  over-limit blocks generation with F-080")


def section_storage_limit(svc: AppService, root: Path) -> None:
    print("[storage limit: dynamic max + validation + adopt]")
    rep = svc.storage_report()
    max_gb = float(rep["max_limit_gb"])
    assert rep["disk_total_gb"] > 0 and rep["disk_free_gb"] >= 0
    assert rep["recommended_fraction"] == 0.9
    assert abs(rep["max_limit_gb"] - rep["disk_free_gb"] * 0.9) < 0.01
    # normal values (2/3/10 as reported by the user) are handled when under max.
    accepted = [v for v in (2, 3, 10) if v <= max_gb + 1e-9]
    for value in accepted:
        res = svc.set_storage_limit({"storage_limit_gb": value})
        assert res["ok"] and res["limit_gb"] == value, (value, res)
        assert res["config_limit_gb"] == value and res["effective_limit_gb"] == value
        assert svc.get_settings()["storage_limit_gb"] == value
    print(f"  disk total={rep['disk_total_gb']}GB free={rep['disk_free_gb']}GB "
          f"max={max_gb:.2f}GB; accepted={accepted}")

    over = svc.set_storage_limit({"storage_limit_gb": max_gb + 1})
    assert over["ok"] is False and over["detail"]["reason"] == "EXCEEDS_MAX", over
    assert over["max_limit_gb"] is not None and "maximum" in over["message"]
    assert over["detail"]["max_limit_gb"] is not None
    print("  > max is F-001 EXCEEDS_MAX with dynamic max/disk fields")

    bad_values = [float("inf"), float("-inf"), float("nan"), "abc", "2GB",
                  1e308, 10 ** 400, -2, 0, True]
    for bad in bad_values:
        before = svc.get_settings()["storage_limit_gb"]
        res = svc.set_storage_limit({"storage_limit_gb": bad})
        assert isinstance(res, dict) and res["ok"] is False, (bad, res)
        assert res["code"] == "F-001" and res.get("max_limit_gb") is not None, res
        assert svc.get_settings()["storage_limit_gb"] == before, (bad, "must not persist")
        assert svc.storage_report()["ok"] is True, (bad, "report must keep working")
    print("  Infinity/NaN/non-numeric/1e308/10**400/0/negative/bool -> visible F-001, no crash")

    cleared = svc.set_storage_limit({"storage_limit_gb": None})
    assert cleared["ok"] and cleared["limit_source"] == "recommended_default"
    cleared_blank = svc.set_storage_limit({"storage_limit_gb": ""})
    assert cleared_blank["ok"] and cleared_blank["limit_source"] == "recommended_default"
    assert svc.get_settings()["storage_limit_gb"] is None
    assert abs(cleared["limit_gb"] - cleared["max_limit_gb"]) < 0.01
    print("  empty/None clears to the 90% dynamic maximum")

    # config above max: clamped effective limit, config untouched + adopt_max
    over_cfg = svc._storage().max_limit_gb + 10
    cfg = root / "overmax-config.json"
    cfg.write_text(json.dumps({"data_root": str(root), "api_key": "x",
                               "storage_limit_gb": over_cfg}), encoding="utf-8")
    over_svc = AppService(cfg)
    over_rep = over_svc.storage_report()
    assert over_rep["over_max"] is True and over_rep["adopt_available"] is True, over_rep
    assert over_rep["config_limit_gb"] == over_cfg, over_rep
    assert abs(over_rep["effective_limit_gb"] - over_rep["max_limit_gb"]) < 0.01, over_rep
    assert over_rep["limit_warning"], over_rep
    adopted = over_svc.adopt_storage_max({})
    assert adopted["ok"] and adopted["adopted"] and adopted["saved"], adopted
    assert abs(adopted["config_limit_gb"] - adopted["max_limit_gb"]) < 0.01, adopted
    assert abs(over_svc.get_settings()["storage_limit_gb"] - adopted["max_limit_gb"]) < 0.01
    assert adopted["over_max"] is False, adopted
    print("  config > max is clamped (config untouched), warning + adopt_max persists")

    # a previously persisted oversized/Infinity config must not crash reports
    for raw in (1e308, float("inf"), "abc"):
        cfg = root / f"badcfg-{str(raw).replace('/', '_')}.json"
        cfg.write_text(json.dumps({"data_root": str(root), "api_key": "x",
                                   "storage_limit_gb": raw}), encoding="utf-8")
        svc2 = AppService(cfg)
        rep2 = svc2.storage_report()
        assert rep2["ok"] is True, (raw, rep2)
        assert rep2["limit_warning"], (raw, rep2)
        assert rep2["limit_gb"] <= rep2["max_limit_gb"] + 0.01, (raw, rep2)
        assert rep2["effective_limit_gb"] <= rep2["max_limit_gb"] + 0.01, (raw, rep2)
    print("  bad persisted config is clamped with limit_warning; storage_report never crashes")


def section_preprocess(svc: AppService, root: Path, asset_dir: Path) -> None:
    print("[preprocessing-only entry]")
    edf_dir = root / "native"
    edf_dir.mkdir(parents=True, exist_ok=True)
    write_edf(edf_dir / "s1.edf", seed=2)
    write_edf(edf_dir / "s2.edf", seed=3)
    (edf_dir / "s3.edf").write_bytes(b"not an edf")

    res = svc.only_preprocess({"asset": str(asset_dir), "input": str(edf_dir),
                               "export_dir": str(root / "exported")})
    assert res["ok"], res
    r = res["report"]
    assert r["status"] == "partial" and r["n_ok"] == 2 and r["n_errors"] == 1
    assert r["n_windows"] == 6 and r["dims"] == [4, 400]
    out = Path(res["out"])
    assert (out / "manifest.csv").exists() and (out / "report.json").exists()
    assert (root / "exported").exists() and r["export"]["n_files"] >= 3
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "batch" and report["source_asset"]["id"]
    assert "model" in report["note"] and "prediction" in report["note"]
    print(f"  partial: {r['n_ok']} units / {r['n_windows']} windows + exported copy")

    res = svc.only_preprocess({"asset": str(asset_dir), "input": str(edf_dir / "s1.edf"),
                               "mode": "segment", "unit_id": "s1", "window_index": 1})
    assert res["ok"] and res["report"]["n_windows"] == 1, res

    win = svc.inspect_windows({"asset": str(asset_dir), "input": str(edf_dir / "s1.edf")})
    assert win["ok"] and win["result"]["units"][0]["n_windows"] == 3, win
    print("  single/segment + window inspection work through the service")

    bad = svc.only_preprocess({"asset": str(asset_dir), "input": str(root / "d.npz")})
    assert bad["ok"] is False and bad["code"] == "F-011", bad
    led = svc._storage().ledger()
    assert any(r.get("kind") == "preprocess_only" and r.get("action") == "create" for r in led)
    print("  array input rejected (F-011); ledger records preprocessing-only")


def section_apply_labels(svc: AppService, root: Path, dataset) -> None:
    print("[apply with reference labels]")
    labels = root / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["unit_id", "label"])
        for u in dataset.units[:16]:
            w.writerow([u.unit_id, str(u.label)])
    res = svc.apply({"asset": "demo", "input": str(root / "d.npz"),
                     "mode": "batch", "labels_path": str(labels)})
    assert res["ok"], res
    ext = res["report"]["external_evaluation"]
    assert ext["enabled"] and ext["role"] == "reference"
    assert ext["n_matched"] == 16 and ext["metrics"]["balanced_accuracy"] is not None
    assert (Path(res["out"]) / "unit_predictions.csv").exists()
    print(f"  matched={ext['n_matched']} BA={ext['metrics']['balanced_accuracy']:.3f} (reference口径)")

    # preprocessing asset list exposes batch-only/adaptive information for the UI
    prep = svc.asset_detail({"name": "demo"})
    assert prep["ok"] and prep["detail"]["apply_modes"] == ["batch", "single", "segment"]
    print("  apply_modes is available for UI mode guarding")


def write_flow(root: Path, flow_id: str, *, asset_dir: Path | None = None) -> Path:
    d = root / "runs" / "flows" / flow_id
    d.mkdir(parents=True, exist_ok=True)
    flow = {"schema": "asa.flow/v1", "flow_id": flow_id, "phase": "running",
            "created_at": "2026-12-01T00:00:00+00:00", "counters": {}, "events": []}
    if asset_dir is not None:
        flow["asset_out"] = str(asset_dir)
    (d / "flow.json").write_text(json.dumps(flow, ensure_ascii=False), encoding="utf-8")
    (d / "report.json").write_text(json.dumps({"schema": "asa.report/v1", "ba": 0.8}),
                                   encoding="utf-8")
    (d / "rounds").mkdir(exist_ok=True)
    (d / "rounds" / "round-1.bin").write_bytes(b"x" * 256)
    (d / "logs").mkdir(exist_ok=True)
    (d / "logs" / "run.log").write_text("ok\n", encoding="utf-8")
    return d


def section_lifecycle_ui(svc: AppService, root: Path, dataset) -> None:
    print("[lifecycle: close guard / interrupted cleanup / recovery / exports]")
    storage = StorageManager(root)

    # native close prompt: running -> ask; "no" keeps waiting, "yes" cancels.
    class FakeService:
        def __init__(self, state):
            self._state = state
            self.closed = 0

        def state(self):
            return self._state

        def close(self):
            self.closed += 1
            return {"ok": True}

    class FakeWindow:
        def __init__(self, answer):
            self.answer = answer
            self.asked = []

        def create_confirmation_dialog(self, title, message):
            self.asked.append((title, message))
            return self.answer

    assert job_active({"status": "running"}) and job_active({"pending_approval": {"proposal": {}}})
    assert not job_active({"status": "done"}) and not job_active(None)
    busy = FakeService({"status": "running"})
    win_no = FakeWindow(False)
    assert closing_guard(busy, win_no) is False and busy.closed == 0
    assert "取消任务并退出" in win_no.asked[0][1] and "继续等待" in win_no.asked[0][1]
    win_yes = FakeWindow(True)
    assert closing_guard(busy, win_yes) is True and busy.closed == 1
    idle = FakeService({"status": "done"})
    assert closing_guard(idle, FakeWindow(True)) is True and idle.closed == 0
    denied = FakeService({"status": "running"})

    def raises(*_a):
        raise RuntimeError("no dialog backend")

    assert closing_guard(denied, ask=raises) is False and denied.closed == 0, \
        "a failed close prompt must not close silently"
    print("  close prompt: cancel-and-exit vs keep-waiting; nested prompt failure keeps window")

    # normal shutdown of a running job -> interrupted + cleanup summary in state/recovery.
    asset_dir = build_demo_asset(root, dataset)
    flow_id = "UI-CLOSE"
    flow_dir = write_flow(root, flow_id, asset_dir=asset_dir)
    storage.record_export(kind="report", source_path=flow_dir / "report.json",
                          export_path=root / "exports" / "UI-CLOSE-report.json",
                          flow_id=flow_id)
    guard = FlowLifecycle(storage, flow_id=flow_id, heartbeat_interval=0.05)
    svc._job.update(status="running", phase="build", flow_id=flow_id, cleanup=None)
    svc._flow_id = flow_id
    svc._lifecycle = guard
    closed = svc.close()
    assert closed["lifecycle"]["status"] == "interrupted", closed
    st = svc.state()
    assert st["status"] == "interrupted" and st["flow_id"] == flow_id, st
    cleanup = st["cleanup"]
    assert cleanup and cleanup["deleted_files"] >= 1, cleanup
    assert (flow_dir / "report.json").exists(), "exported report is kept"
    assert not (flow_dir / "rounds" / "round-1.bin").exists(), "unexported round is deleted"
    assert (flow_dir / "interrupted.json").exists() and (flow_dir / "finalized.json").exists()
    assert any(str(flow_dir / "report.json") == p for p in cleanup["kept_exports"]), cleanup
    print(f"  interrupted state exposes cleanup: deleted={cleanup['deleted_files']} "
          f"files/{cleanup['deleted_bytes']}B kept_exports={len(cleanup['kept_exports'])}")

    rec = svc.recovery_report()
    assert rec["ok"]
    ids = [r["flow_id"] for r in rec["finalized"]]
    assert flow_id in ids, ids
    row = next(r for r in rec["finalized"] if r["flow_id"] == flow_id)
    assert row["finalized_status"] == "interrupted" and row["deleted_files"] >= 1
    assert row["kept_exports"] is not None
    assert rec["last_finalize"] and rec["last_finalize"].get("status") == "interrupted"
    print(f"  recovery report lists {flow_id}: status={row['finalized_status']} "
          f"deleted={row['deleted_files']} kept_exports={row['kept_exports']}")

    # storage report: export ledger + flows + cleanable apply outputs.
    rep = svc.storage_report()
    assert rep["ok"] and rep["exports"]["count"] >= 1
    assert any(r.get("flow_id") == flow_id for r in rep["exports"]["rows"])
    assert any(f["flow_id"] == flow_id for f in rep["flows"])
    assert "check" in rep["exports"] and "all_ok" in rep["exports"]["check"]
    half = root / "runs" / "apply" / "half"
    half.mkdir(parents=True)
    (half / "predictions.csv").write_text("unit_id,predicted\n", encoding="utf-8")
    storage.record_apply(half, "start", flow_id=flow_id)
    done = root / "runs" / "apply" / "done"
    done.mkdir(parents=True)
    (done / "report.json").write_text(json.dumps({"schema": "asa.apply/v1"}), encoding="utf-8")
    (done / "predictions.csv").write_text("unit_id,predicted\n", encoding="utf-8")
    storage.record_apply(done, "done", flow_id=flow_id)
    rep = svc.storage_report()
    states = {a["path"]: a["state"] for a in rep["apply_outputs"]}
    assert states[str(half)] == "start" and states[str(done)] == "done", states
    res = svc.cleanup_apply_outputs({"flow_id": flow_id})
    assert res["ok"] and not half.exists() and done.exists(), res
    print("  storage report exposes exports/check/flows/apply outputs; "
          "cleanup removes only half-written outputs")

    # reset preview: archive-first + delete/keep manifest; then reset.
    reset_asset = build_demo_asset(root, dataset)
    reset_flow_id = "UI-RESET"
    reset_dir = write_flow(root, reset_flow_id, asset_dir=reset_asset)
    exp = svc.export_asset({"path": str(reset_asset), "dest": str(root / "exports-reset"),
                            "flow_id": reset_flow_id})
    assert exp["ok"], exp
    preview = svc.reset_preview({"flow_id": reset_flow_id})
    assert preview["ok"], preview
    assert preview["archive"]["files"] >= 1 and "history" in preview["archive"]["path_hint"]
    delete_paths = {r["path"] for r in preview["delete"]}
    assert str(reset_dir) in delete_paths and str(reset_asset) in delete_paths, delete_paths
    assert any(r["export_path"] == exp["path"] for r in preview["exports"]), preview["exports"]
    assert any(r["path"] == exp["path"] for r in preview["keep"]), preview["keep"]
    assert "不可撤销" in preview["warning"]
    assert reset_dir.exists(), "preview must not delete anything"
    denied = svc.reset_flow({"flow_id": reset_flow_id})
    assert denied["ok"] is False and denied["code"] == "F-001", denied
    assert denied["detail"]["reason"] == "RESET_NOT_CONFIRMED", denied
    assert reset_dir.exists(), "unconfirmed reset must not delete anything"
    print(f"  reset preview: archive {preview['archive']['files']} files, "
          f"delete {preview['delete_files']} files/{preview['delete_bytes']}B, "
          f"keep {len(preview['keep'])} exports")

    reset = svc.reset_flow({"flow_id": reset_flow_id, "reason": "ui test", "confirmed": True})
    assert reset["ok"], reset
    result = reset["result"]
    assert not reset_dir.exists() and not reset_asset.exists()
    assert Path(exp["path"]).exists(), "reset keeps the exported copy outside the data root"
    archives = list((root / "history").glob(f"{reset_flow_id}-*.zip"))
    assert archives, "reset archives first"
    assert result["archive"]["path"] and Path(result["archive"]["path"]).exists()
    assert any(r.get("flow_id") == reset_flow_id for r in svc._storage().resets())
    print("  reset archives then deletes flow products/assets; exported copy survives")
    missing = svc.reset_preview({"flow_id": reset_flow_id})
    assert missing["ok"] is False and missing["code"] == "F-001", missing

    # a startup reaper summary with real deletions drives the recovery prompt
    svc._startup_recovery = {
        "reaped": {"interrupted": ["UI-CLOSE"], "killed": []},
        "apply": {"deleted": ["/tmp/half"], "kept": []},
        "recover": {"removed_tmp": ["/tmp/x.tmp"], "released_locks": []},
    }
    rec = svc.recovery_report()
    assert rec["has_changes"] is True and rec["apply"]["deleted"]
    svc._startup_recovery = None
    print("  reaper deletions mark recovery_report.has_changes")

    # pywebview close guard is wired in the desktop entry
    app_src = (ROOT / "src" / "asa" / "ui" / "app.py").read_text(encoding="utf-8")
    assert "closing_guard" in app_src and "closing" in app_src

    api = Api(svc)
    assert api.recovery_report()["ok"] is True
    assert isinstance(api.list_flows(), list)
    assert api.reset_preview({"flow_id": "missing"})["ok"] is False
    assert api.cleanup_apply_outputs({})["ok"] is True
    assert "last_finalize" in api.lifecycle_status()


def section_topology(svc: AppService, root: Path) -> None:
    print("[topology: per-node states, analysis/verification lanes, result]")
    topo = AppService(root / "topo-config.json")
    topo.save_settings({"data_root": str(root), "api_key": "x"})
    topo._job.update(status="running", phase="supervisor", round=0, rounds_total=2,
                     rounds_remaining=1, agents={}, votes={})
    topo._apply_agent_progress({
        "phase": "supervisor", "agent": "supervisor", "message": "Supervisor proposal",
        "round": 0, "rounds_total": 2,
        "agents": {"supervisor": "working", "coordinator": "idle", "analyst": "idle",
                   "evidence": "idle", "method": "idle"},
    })
    st = topo.state()["agent_details"]
    assert st["supervisor"]["state"] == "working"
    assert st["supervisor"]["activity"] == "Supervisor proposal"
    assert st["coordinator"]["state"] == "idle"
    assert st["build"]["state"] == "waiting"
    print("  supervisor working; downstream nodes idle/waiting")

    topo._apply_agent_progress({
        "phase": "analysis", "agent": "coordinator", "message": "Coordinator analysis",
        "round": 0, "rounds_total": 2,
        "agents": {"supervisor": "closed", "coordinator": "working", "analyst": "idle",
                   "evidence": "idle", "method": "idle"},
    })
    st = topo.state()["agent_details"]
    assert st["supervisor"]["state"] == "closed"
    assert st["coordinator"]["state"] == "working"
    assert st["analyst"]["state"] == "waiting"
    assert st["evidence"]["state"] == "waiting" and st["method"]["state"] == "waiting"
    print("  coordinator working; supervisor closed; analysis/verification wait")

    topo._apply_agent_progress({
        "phase": "analysis", "agent": "analyst", "message": "Analyst space",
        "round": 0, "rounds_total": 2,
        "agents": {"supervisor": "closed", "coordinator": "idle", "analyst": "working",
                   "evidence": "idle", "method": "idle"},
    })
    st = topo.state()["agent_details"]
    assert st["analyst"]["state"] == "working" and st["coordinator"]["state"] == "waiting"
    print("  analyst lane active independently")

    topo._apply_agent_progress({
        "phase": "analysis", "agent": "evidence", "message": "Evidence/Method audit",
        "round": 0, "rounds_total": 2,
        "agents": {"supervisor": "closed", "coordinator": "idle", "analyst": "idle",
                   "evidence": "working", "method": "idle"},
    })
    st = topo.state()["agent_details"]
    assert st["analyst"]["state"] == "waiting"
    assert st["evidence"]["state"] == "working"
    assert st["method"]["state"] == "waiting"
    print("  verification lane active; evidence/method independent")

    topo._apply_agent_progress({
        "phase": "build", "agent": "coordinator", "message": "build round 1/2",
        "round": 0, "rounds_total": 2,
        "agents": {"supervisor": "closed", "coordinator": "working", "analyst": "idle",
                   "evidence": "idle", "method": "idle"},
    })
    st = topo.state()["agent_details"]
    assert st["build"]["state"] == "working" and st["build"]["round"] == 0
    assert st["coordinator"]["state"] == "working"
    assert st["evidence"]["state"] == "waiting"
    print("  Build node active after verification; lanes wait")

    topo._apply_agent_progress({
        "phase": "done", "agent": None, "message": "done", "round": 1,
        "rounds_total": 2, "ba": 0.81,
        "agents": {"coordinator": "done", "supervisor": "closed", "analyst": "closed",
                   "evidence": "closed", "method": "closed"},
    })
    topo._job.update(status="done", phase="done", asset=str(root / "assets" / "tuab-hgb"),
                     ba=0.81)
    state = topo.state()
    st = state["agent_details"]
    for role in ("coordinator", "analyst", "evidence", "method"):
        assert st[role]["state"] == "done", (role, st[role])
    assert st["supervisor"]["state"] == "closed"
    assert st["build"]["state"] == "done"
    assert st["result"]["state"] == "done"
    assert st["result"]["asset_name"] == "tuab-hgb" and st["result"]["ba"] == 0.81
    assert state["result"]["asset_name"] == "tuab-hgb"
    print("  done: audit nodes are done (not closed); result node has asset+BA")

    topo._agent_details = _default_agent_details()
    topo._job.update(status="running", phase="analysis", error=None, asset=None, ba=None)
    topo._apply_agent_progress({
        "phase": "analysis", "agent": "coordinator", "message": "Coordinator analysis",
        "round": 0, "rounds_total": 1, "agents": {"coordinator": "working"},
    })
    topo._mark_agents_failed("F-320 provider failed")
    topo._job.update(status="error", phase="error", error="F-320 provider failed")
    st = topo.state()["agent_details"]
    assert st["coordinator"]["state"] == "failed"
    assert st["result"]["state"] == "failed"
    print("  failure marks the active node and result as failed")


def _fake_provider():
    """Minimal FakeProvider for the real HTTP approval regression (F1)."""
    proposal = {"task_card": {"task_id": "t1", "dataset": "d", "task_family": "f",
                "classes": ["0", "1"], "unit": "trial", "data_facts": {},
                "hypotheses": [
                    {"id": "H1", "kind": "preprocessing", "statement": "filters clean signal",
                     "falsification": "no attenuation"},
                    {"id": "H2", "kind": "feature", "statement": "bandpower separates",
                     "direction": "higher alpha", "falsification": "BA baseline"}]},
                "preprocessing": {"bandpass": [0.1, 40.0], "notch": 50.0,
                                  "resample_hz": None, "window_s": None, "step_s": None,
                                  "unit_mapping": {"unit": "trial", "array": "single"}}}
    space = {"schema": "asa.candidate_space/v1",
             "selection_rule": {"fitted_on": "train only", "procedure": "inner CV",
                                "primary_metric": "balanced_accuracy", "tie_break": "worst fold"},
             "plans": [{"id": "p1", "features": "bandpower_meanstd", "feature_params": {},
                        "classifier": "hgb", "classifier_params": {}, "hypothesis_id": "H2",
                        "rationale": "x", "expected_direction": "higher alpha",
                        "falsification": "BA baseline"}]}
    ok = {"verdict": "pass", "findings": []}

    def tool(name, **args):
        return {"content": None, "tool_calls": [{"id": None, "name": name,
                                                 "arguments": args}]}

    coord = [tool("run_analyst", instruction="design"), tool("audit_space"),
             tool("run_build"), tool("finish"), json.dumps({"status": "done"})]
    return FakeProvider({"supervisor": [json.dumps(proposal)] * 2,
                         "analyst": [json.dumps(space)],
                         "evidence": [json.dumps(ok)],
                         "method": [json.dumps(ok)],
                         "coordinator": coord})


def _split_npz(root: Path) -> tuple[Path, Path]:
    d = np.load(root / "d.npz")
    X, y, sub, sf = d["X"], d["labels"], d["subjects"], d["sfreq"]
    ids = np.arange(len(X))
    tr = sub < "S003"
    va = sub >= "S003"
    train = root / "http-train.npz"
    val = root / "http-val.npz"
    np.savez(train, X=X[tr], labels=y[tr], subjects=sub[tr], sfreq=sf, unit_ids=ids[tr])
    np.savez(val, X=X[va], labels=y[va], subjects=sub[va], sfreq=sf, unit_ids=ids[va])
    return train, val


def _wait_http(get, predicate, timeout=120.0, interval=0.05):
    import time

    deadline = time.time() + timeout
    state = get("state")
    while time.time() < deadline:
        state = get("state")
        if predicate(state):
            return state
        time.sleep(interval)
    return state


def section_server_api(svc: AppService, root: Path) -> None:
    """The dev HTTP fallback shares RPC_SPEC with pywebview (T7 F1/F2/F3)."""
    print("[dev HTTP fallback API]")
    ui_server.SERVICE = svc
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui_server.Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        def get(name):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/{name}") as r:
                return json.loads(r.read().decode())

        def post(name, payload):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/{name}",
                data=json.dumps(payload).encode(), method="POST",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode())

        pre_existing = get("state")["status"]
        assert pre_existing in ("idle", "done", "error", "interrupted")
        assert get("storage_report")["ok"] is True
        assert get("list_assets") == [] or isinstance(get("list_assets"), list)
        assert get("recovery_report")["ok"] is True
        assert isinstance(get("list_flows"), list)
        assert post("reset_preview", {"flow_id": "missing"})["ok"] is False
        assert post("cleanup_apply_outputs", {})["ok"] is True
        adopted = post("adopt_storage_max", {})
        assert adopted["ok"] and adopted["adopted"] is True, adopted
        res = post("set_storage_limit", {"storage_limit_gb": 3})
        assert res["ok"] and res["limit_gb"] == 3, res
        bad = post("set_storage_limit", {"storage_limit_gb": "abc"})
        assert bad["ok"] is False and bad["code"] == "F-001", bad
        cleared = post("set_storage_limit", {"storage_limit_gb": None})
        assert cleared["ok"] and cleared["limit_source"] == "recommended_default", cleared
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            static_headers = dict(r.headers)
        assert "no-store" in static_headers.get("Cache-Control", ""), static_headers
        res = post("asset_detail", {"name": "missing"})
        assert res["ok"] is False and res["code"] == "F-273", res
        denied = post("reset_flow", {"flow_id": "missing"})
        assert denied["ok"] is False, denied

        # ---- T7 F2: inspect(path: str) must be unpacked, not dict-positional ----
        inspected = post("inspect", {"path": str(root / "d.npz")})
        assert inspected["ok"] is True and inspected["units"] == 24, inspected
        assert inspected.get("import") and inspected["units"] > 0, inspected
        empty = post("inspect", {})
        assert isinstance(empty, dict) and empty.get("ok") is False and empty.get("code"), empty
        print("  F2 ok: POST /api/inspect {path} -> ok (24 units), no dict-positional F-010")

        # ---- T7 F1: real pending_approval over HTTP; reject with question ----
        train, val = _split_npz(root)
        original_factory = svc.provider_factory
        svc.provider_factory = lambda *a, **k: _fake_provider()
        try:
            built = post("build", {"train": str(train), "val": str(val),
                                   "name": "http-approval-asset", "auto_rounds": 0,
                                   "improvement": 0.01, "auto_approve": False})
            assert built["ok"], built
            flow_id = built["flow_id"]
            pending = _wait_http(get, lambda st: bool(st.get("pending_approval")))
            assert pending.get("pending_approval"), pending
            rejected = post("decide_approval",
                            {"approved": False, "question": "why 40 Hz, and notch?"})
            assert rejected["ok"], rejected
            decision = rejected["decision"]
            assert decision["approved"] is False, decision  # the old F1 bug said True
            assert decision["question"] == "why 40 Hz, and notch?", decision
            assert decision["abandon"] is False, decision
            again = _wait_http(get, lambda st: bool(st.get("pending_approval")))
            assert again.get("pending_approval"), again  # Supervisor re-proposed
            assert again["phase"] == "awaiting_approval", again
            approvals = again.get("approvals") or []
            assert approvals and approvals[-1]["approved"] is False, approvals
            assert approvals[-1]["question"] == "why 40 Hz, and notch?", approvals
            approved = post("decide_approval", {"approved": True})
            assert approved["ok"] and approved["decision"]["approved"] is True, approved
            done = _wait_http(get, lambda st: st["status"] in ("done", "error"))
            assert done["status"] == "done", done
            assert (root / "assets" / "http-approval-asset" / "asset.json").exists()
            flow_json = root / "runs" / "flows" / flow_id / "flow.json"
            events = json.loads(flow_json.read_text(encoding="utf-8"))["events"]
            rejections = [e for e in events if e.get("kind") == "user_rejection"]
            assert rejections and rejections[0]["question"] == "why 40 Hz, and notch?", events
            assert any(e.get("kind") == "proposal" and e.get("attempt") == 2 for e in events), events
            print("  F1 ok: HTTP reject(question) -> rejected, attempt=2; approve path done")
        finally:
            svc.provider_factory = original_factory

        # abandon through the same HTTP path (transport mapping, injected gate)
        event = threading.Event()
        svc._job["pending_approval"] = {"proposal": {}, "artifacts": []}
        svc._job["phase"] = "awaiting_approval"
        svc._approval_event = event
        svc._approval_decision = None
        abandoned = post("decide_approval", {"approved": False, "abandon": True})
        assert abandoned["ok"], abandoned
        assert abandoned["decision"] == {"approved": False, "question": None,
                                         "abandon": True}, abandoned
        assert svc._approval_decision["abandon"] is True
        event.set()
        svc._approval_event = None
        svc._job["pending_approval"] = None
        svc._job["phase"] = "idle"
        print("  F1 ok: HTTP abandon -> decision.abandon=True (never approved)")

        # ---- T7 F3: export_preprocess_and_reset on both transports ----
        flow_dir = root / "runs" / "flows" / "FLOW-HTTP"
        (flow_dir / "preprocess").mkdir(parents=True, exist_ok=True)
        (flow_dir / "preprocess" / "unit.npz").write_bytes(b"npz-bytes")
        (flow_dir / "preprocess" / "manifest.csv").write_text("unit_id,npz\n1,unit.npz\n")
        (flow_dir / "preprocess" / "report.json").write_text('{"n_units":1}')
        (flow_dir / "sessions").mkdir(exist_ok=True)
        (flow_dir / "sessions" / "analyst.jsonl").write_text("{}\n")
        (flow_dir / "flow.json").write_text(json.dumps({
            "schema": "asa.flow/v1", "flow_id": "FLOW-HTTP",
            "phase": "interrupted", "events": []}))
        dest = root / "user-export-http"
        no_confirm = post("export_preprocess_and_reset",
                          {"flow_id": "FLOW-HTTP", "dest": str(dest)})
        assert no_confirm["ok"] is False and no_confirm["code"] == "F-001", no_confirm
        exported = post("export_preprocess_and_reset",
                        {"flow_id": "FLOW-HTTP", "dest": str(dest), "confirmed": True})
        assert exported["ok"], exported
        export_path = Path(exported["export"]["path"])
        assert export_path.is_dir() and (export_path / "manifest.csv").exists(), exported
        assert not (flow_dir / "preprocess").exists(), "reset deletes the source bundle"
        ledger_rows = StorageManager(root).exports.rows()
        assert any(r.get("flow_id") == "FLOW-HTTP" for r in ledger_rows), ledger_rows
        # running flow -> F-323 (both the write gate and the explicit guard)
        svc._flow_id = "FLOW-HTTP-RUN"
        svc._job.update(status="running", phase="build")
        busy = post("export_preprocess_and_reset",
                    {"flow_id": "FLOW-HTTP-RUN", "dest": str(dest), "confirmed": True})
        assert busy["ok"] is False and busy["code"] == "F-323", busy
        svc._job.update(status="idle", phase="idle")
        svc._flow_id = None
        print("  F3 ok: HTTP export_preprocess_and_reset confirmed/denied/busy paths")

        # ---- T7 anti-drift: one RPC_SPEC shared by both transports ----
        js = (ROOT / "src" / "asa" / "ui" / "web" / "app.js").read_text(encoding="utf-8")
        frontend_calls = set(re.findall(r'call\("([a-z_]+)"', js))
        assert frontend_calls, "no call(...) sites found in app.js"
        assert frontend_calls <= set(RPC_SPEC), \
            f"frontend calls missing from RPC_SPEC: {sorted(frontend_calls - set(RPC_SPEC))}"
        assert set(API_METHODS) == set(method_names()) == set(RPC_SPEC)
        assert ui_server.PAYLOAD_METHODS == {
            name for name, spec in RPC_SPEC.items() if spec.payload}
        assert hasattr(Api, "export_preprocess_and_reset")
        public = {name for name in dir(Api)
                  if not name.startswith("_") and callable(getattr(Api, name))}
        assert public == set(RPC_SPEC), (public ^ set(RPC_SPEC))
        assert "dispatch" in (ROOT / "src" / "asa" / "ui" / "server.py").read_text(encoding="utf-8")
        assert "dispatch" in (ROOT / "src" / "asa" / "ui" / "api.py").read_text(encoding="utf-8")

        class RecordingService:
            def __init__(self):
                self.calls = []

            def __getattr__(self, name):
                def fn(*args, **kwargs):
                    self.calls.append((name, args, kwargs))
                    return {"ok": True}
                return fn

        sample = {"path": "/tmp/data.npz", "approved": False,
                  "question": "why 40 Hz?", "abandon": True}
        recorder = RecordingService()
        for name in RPC_SPEC:
            dispatch(recorder, name, dict(sample))
        by_name = {name: (args, kwargs) for name, args, kwargs in recorder.calls}
        assert set(by_name) == set(RPC_SPEC)
        args, kwargs = by_name["inspect"]
        assert args == ("/tmp/data.npz",) and kwargs == {}, (args, kwargs)
        args, kwargs = by_name["decide_approval"]
        assert args == (False,) and kwargs == {"question": "why 40 Hz?", "abandon": True}, \
            (args, kwargs)
        for name, spec in RPC_SPEC.items():
            args, kwargs = by_name[name]
            if not spec.payload:
                assert args == () and kwargs == {}, (name, args, kwargs)
            elif name not in ("inspect", "decide_approval"):
                assert len(args) == 1 and isinstance(args[0], dict), (name, args)
        # the pywebview bridge goes through the same adapters
        recorder2 = RecordingService()
        Api(recorder2).inspect({"path": "/tmp/data.npz"})
        Api(recorder2).decide_approval({"approved": False, "question": "q", "abandon": False})
        assert recorder2.calls[0][1] == ("/tmp/data.npz",)
        assert recorder2.calls[1][1] == (False,)
        assert recorder2.calls[1][2] == {"question": "q", "abandon": False}
        print(f"  anti-drift ok: {len(RPC_SPEC)} RPCs shared by HTTP + Api, "
              f"{len(frontend_calls)} frontend calls covered")
        print("  GET/POST routes for state/storage/assets/detail/approval/export respond")
    finally:
        httpd.shutdown()
        httpd.server_close()
        ui_server.SERVICE = None


def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    a, b = _rel_luminance(fg), _rel_luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def _css_color(css: str, name: str) -> str:
    m = re.search(rf"{re.escape(name)}\s*:\s*(#[0-9a-fA-F]{{6}})", css)
    assert m, f"missing CSS color {name}"
    return m.group(1)


def section_static_ui() -> None:
    print("[static UI wiring]")
    html = (ROOT / "src" / "asa" / "ui" / "web" / "index.html").read_text(encoding="utf-8")
    required = [
        "apply-op", "apply-export-dir", "apply-labels", "btn-inspect-windows",
        "btn-browse-train", "btn-browse-val", "btn-browse-input-file",
        "btn-browse-input-dir", "btn-browse-out", "btn-browse-labels",
        "storage-summary", "storage-limit-input", "btn-save-storage",
        "btn-clear-storage", "btn-refresh-storage", "storage-categories",
        "modal-asset-detail", "detail-json", "detail-files",
        "modal-asset-export", "export-dest", "export-format", "btn-do-export",
        "modal-approval", "approval-task-card", "approval-preprocessing",
        "btn-approve", "btn-reject", "modal-help", "help-start", "help-assets",
        "set-language", "topo-votes", "round-label",
        "split-mode", "split-k", "split-seed", "data-path",
        "train-path-row", "val-path-row", "data-path-row",
        "split-k-row", "split-seed-row", "split-hint", "btn-reset-current-flow",
        "storage-used", "storage-limit", "disk-total", "disk-free",
        "storage-recommended", "storage-effective", "storage-pct", "disk-pct", "disk-fill",
        "storage-limit-warning", "storage-limit-hint",
        "btn-use-recommended-storage", "btn-use-recommended-settings",
        "btn-adopt-max-storage", "btn-adopt-max-settings",
        "set-storage-recommended",
        "flow-list", "export-status", "export-status-summary", "cleanable",
        "last-finalize", "btn-refresh-flows", "btn-cleanup-apply",
        "modal-recovery", "recovery-summary", "recovery-finalized",
        "recovery-detail", "btn-recovery-ok",
        "modal-export-all", "export-all-dest", "btn-browse-export-all",
        "export-all-fill", "export-all-status", "export-all-list",
        "btn-do-export-all", "export-all-summary", "export-all-msg",
        "modal-reset", "reset-flow-label", "reset-archive", "reset-delete",
        "reset-keep", "reset-confirm", "btn-confirm-reset", "reset-msg",
        "reset-result",
        "knowledge-body", "btn-import-knowledge", "btn-refresh-knowledge",
        "knowledge-action-hint", "knowledge-msg",
        "modal-knowledge-export", "knowledge-export-dest",
        "knowledge-export-license", "btn-do-knowledge-export", "knowledge-export-msg",
        "modal-knowledge-import", "knowledge-import-src", "knowledge-import-conflict",
        "knowledge-import-license", "btn-do-knowledge-import", "knowledge-import-msg",
    ]
    missing = [item for item in required if f'id="{item}"' not in html]
    assert not missing, f"index.html missing ids: {missing}"
    css = (ROOT / "src" / "asa" / "ui" / "web" / "styles.css").read_text(encoding="utf-8")
    assert ".actions{display:flex" in css and "flex-wrap:wrap" in css,         "action rows must wrap instead of squeezing button labels"
    assert ".actions button{white-space:nowrap" in css,         "action buttons must not wrap their labels"
    assert ".grid > .actions{grid-column:1/-1}" in css,         "action rows inside a form grid span all columns"
    assert "#btn-open-import-wizard{min-width:140px" in css,         "wizard opener keeps a wide no-JS fallback"
    assert "min-width:max-content" in css and ".list-row .actions-inline{flex:0 0 auto}" in css,         "action buttons never squeeze/clip their labels"
    assert "#apply-progress-fill" in css and "height:100%" in css,         "apply progress fill must have a visible height/background"
    assert ('id="btn-browse-import-src"' in html and
            'data-pick-purpose="asset"' in html),         "asset import picker must default to the zip/asset filter"
    js = (ROOT / "src" / "asa" / "ui" / "web" / "app.js").read_text(encoding="utf-8")
    for method in ("choose_path", "asset_detail", "export_asset", "delete_asset",
                   "storage_report", "set_storage_limit", "clear_storage",
                   "only_preprocess", "inspect_windows", "apply",
                   "reset_preview", "reset_flow", "recovery_report",
                   "cleanup_apply_outputs", "adopt_storage_max",
                   "list_knowledge_packs", "export_knowledge_pack",
                   "import_knowledge_pack"):
        assert f'"{method}"' in js, f"app.js does not call {method}"
    for token in ("Escape", "modal-open", "parseStorageLimit", "storage-used",
                  "set-storage-recommended", "btn-use-recommended",
                  "disk-free", "storage-recommended", "agent_details",
                  "storageMax", "adoptStorageMax", "node-result-asset",
                  "btn-adopt-max", "updateSplitForm", "validateBuildRequest", "split_mode",
                  "openExportAll", "doExportAll", "renderBuildResult",
                  "refreshKnowledge", "doKnowledgeExport", "doKnowledgeImport",
                  "btn-result-view-asset", "btn-result-export-asset",
                  "btn-result-reset-flow"):
        assert token in js, f"app.js missing t18/t21 token: {token}"
    assert "window.prompt" not in js, "export-all must not use window.prompt"
    assert "__ASA__" in js, "app.js exposes the smoke-test surface"

    # t26: protocol selector is at the top of the build page, before the form.
    assert html.index('id="split-mode"') < html.index('class="card topology-card"')
    assert html.index('id="split-mode"') < html.index('id="train-path-row"')
    assert 'manual（train + val）' in html and 'kfold' in html and 'LOSO' in html

    # t21: topology order Supervisor→Coordinator→Analyst→Evidence/Method→Build→Result
    order = [html.index('data-agent="supervisor"'), html.index('data-agent="coordinator"'),
             html.index('data-agent="analyst"'), html.index('data-agent="evidence"'),
             html.index('data-agent="method"'), html.index('data-node="build"'),
             html.index('data-node="result"')]
    assert order == sorted(order), "topology node order is wrong"
    assert 'class="lane lane-analysis"' in html and 'class="lane lane-verify"' in html
    assert html.index("分析 lane") < html.index("核验 lane")
    for label in ("node-state", "node-activity", "node-result-asset", "node-result-ba"):
        assert label in html, f"topology missing {label}"

    # t18: help/settings are real modal dialogs outside <main>, with Esc/backdrop.
    main_end = html.index("</main>")
    for modal_id in ("modal-help", "modal-settings"):
        pos = html.index(f'id="{modal_id}"')
        assert pos > main_end, f"{modal_id} must live outside the tab panels"
        snippet = html[pos:pos + 220]
        assert 'class="modal hidden"' in snippet and 'role="dialog"' in snippet
        assert 'aria-modal="true"' in snippet
    assert html.count('role="dialog"') >= 7, "all dialogs carry role=dialog"
    assert "styles.css?v=" in html and "app.js?v=" in html, "cache-busting query missing"

    css = (ROOT / "src" / "asa" / "ui" / "web" / "styles.css").read_text(encoding="utf-8")
    for token in ("--bg:#f3f7ff", "--panel:#ffffff", "--text:#18263a",
                  "--accent:#2563eb", "body.modal-open", ".modal{", ".table{",
                  ".topbar{", ".primary{", ".bar{", ".node{", ".code-block{",
                  ".help-block", "#storage-fill", "#disk-fill",
                  ".topo-flow", ".lane-analysis", ".lane-verify",
                  ".node.waiting", ".node.failed", ".node-result"):
        assert token in css, f"styles.css missing blue/white token: {token}"
    assert "#0f1115" not in css and "#171a21" not in css, "dark theme leaked"
    # t19: WCAG AA contrast for the blue/white theme (normal text >= 4.5:1).
    pairs = [
        ("--text", "--bg"), ("--text", "--panel"), ("--muted", "--panel"),
        ("--muted", "--bg"), ("--accent-strong", "--panel"),
        ("--accent-strong", "--accent-soft"), ("--warn", "--warn-soft"),
        ("--err", "--err-soft"), ("--ok", "--ok-soft"), ("--ok", "--panel"),
    ]
    ratios = {}
    for fg, bg in pairs:
        ratio = _contrast_ratio(_css_color(css, fg), _css_color(css, bg))
        ratios[f"{fg}/{bg}"] = round(ratio, 2)
        assert ratio >= 4.5, (fg, bg, ratio)
    # button label + subtab label use white text on accent backgrounds
    for bg in ("--accent", "--accent-strong"):
        ratio = _contrast_ratio("#ffffff", _css_color(css, bg))
        ratios[f"#fff/{bg}"] = round(ratio, 2)
        assert ratio >= 4.5, (bg, ratio)
    assert "linear-gradient(180deg,var(--accent),var(--accent-strong))" in css, \
        "primary gradient must start at the accessible accent color"
    print(f"  contrast AA ok: {ratios}")
    print(f"  {len(required)} HTML hook ids, real modal markup, blue/white CSS, cache-busting")


def section_js_smoke() -> None:
    print("[JS smoke test]")
    script = ROOT / "tests" / "ui_smoke.js"
    try:
        proc = subprocess.run(["node", str(script)], cwd=ROOT, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=120)
    except FileNotFoundError:
        print("  node not installed: JS smoke skipped (syntax still covered by packaging)")
        return
    if proc.returncode != 0:
        raise AssertionError(f"ui_smoke.js failed:\n{proc.stdout}\n{proc.stderr}")
    assert "UI SMOKE ALL OK" in proc.stdout
    print("  " + proc.stdout.strip().splitlines()[-1])


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = root / "config.json"
        svc = AppService(cfg)
        try:
            svc.save_settings({"data_root": str(root), "api_key": "x"})
            make_npz(root / "d.npz")
            dataset = read_dataset(root / "d.npz")
            asset_dir = build_demo_asset(root, dataset)

            section_settings_and_pickers(svc, root)
            section_assets(svc, root, asset_dir)
            section_storage(svc, root)
            section_storage_limit(svc, root)

            # rebuild an asset for preprocessing/apply sections
            asset_dir = build_demo_asset(root, dataset)
            section_preprocess(svc, root, asset_dir)

            # apply needs loadable asset + dataset; reuse same asset under root/assets/demo
            section_apply_labels(svc, root, dataset)
            section_lifecycle_ui(svc, root, dataset)
            section_topology(svc, root)

            section_server_api(svc, root)
            section_static_ui()
            section_js_smoke()
        finally:
            # Windows: stop the resident watchdog before the temp root is removed
            # (an open watchdog.log blocks rmtree).
            svc.close()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
