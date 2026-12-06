import sys, tempfile, json, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asa.ui.service import AppService  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402

# Windows: an open watchdog.log blocks TemporaryDirectory cleanup, so every
# service created here is closed before the temp root is removed.
_SERVICES: list = []


def _svc(cfg, **kwargs):
    svc = AppService(cfg, **kwargs)
    _SERVICES.append(svc)
    return svc

PROPOSAL = {"task_card":{"task_id":"t1","dataset":"d","task_family":"f","classes":["0","1"],
            "unit":"trial","data_facts":{},"hypotheses":[
                {"id":"H1","kind":"preprocessing","statement":"filters clean signal",
                 "falsification":"no attenuation"},
                {"id":"H2","kind":"feature","statement":"bandpower separates",
                 "direction":"higher alpha","falsification":"BA at baseline"}]},
            "preprocessing":{"bandpass":[0.1,40.0],"notch":50.0,"resample_hz":None,
                             "window_s":None,"step_s":None,
                             "unit_mapping":{"unit":"trial","array":"single"}}}
SPACE = {"schema":"asa.candidate_space/v1",
    "selection_rule":{"fitted_on":"train only","procedure":"inner CV",
                      "primary_metric":"balanced_accuracy","tie_break":"worst fold"},
    "plans":[{"id":"p1","features":"bandpower_meanstd","feature_params":{},"classifier":"hgb",
     "classifier_params":{},"hypothesis_id":"H2","rationale":"x",
     "expected_direction":"higher alpha","falsification":"BA at baseline"}]}
OK = {"verdict":"pass","findings":[]}


def call(name, **args):
    return {"content":None,"tool_calls":[{"id":None,"name":name,"arguments":args}]}


def make_fake(*, supervisor_proposals=1, builds=1):
    coord = [call("run_analyst", instruction="design"), call("audit_space"),
             call("run_build"), call("finish"), json.dumps({"status": "done"})] * builds
    return FakeProvider({
        "supervisor": [json.dumps(PROPOSAL)] * supervisor_proposals,
        "analyst": [json.dumps(SPACE)] * builds,
        "evidence": [json.dumps(OK)] * builds,
        "method": [json.dumps(OK)] * builds,
        "coordinator": coord,
    })


def make_npz(path):
    rng=np.random.default_rng(0); X=[]; y=[]; s=[]
    for i in range(9):
        for k in range(3):
            lab=(i+k)%2; t=np.arange(400)/200.0
            X.append((2 if lab else .5)*np.sin(2*np.pi*10*t)[None,:]+rng.normal(0,1,(4,400)))
            y.append(lab); s.append(f"S{i:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(s), sfreq=200.0)


def make_split_npz(root: Path):
    """Train/val split with disjoint subjects and stable unit ids."""
    d = np.load(root/"d.npz"); X=d["X"]; y=d["labels"]; sub=d["subjects"]; sf=d["sfreq"]
    ids = np.arange(len(X))
    tr = sub < "S006"; va = sub >= "S006"
    np.savez(root/"train2.npz", X=X[tr], labels=y[tr], subjects=sub[tr], sfreq=sf, unit_ids=ids[tr])
    np.savez(root/"val2.npz", X=X[va], labels=y[va], subjects=sub[va], sfreq=sf, unit_ids=ids[va])
    return root/"train2.npz", root/"val2.npz"


def wait(svc, statuses, timeout=200, interval=0.05):
    import time
    st = svc.state()
    for _ in range(int(timeout / interval)):
        st = svc.state()
        if st["status"] in statuses:
            return st
        time.sleep(interval)
    return st


def wait_pending(svc, timeout=100):
    import time
    for _ in range(int(timeout / 0.05)):
        st = svc.state()
        if st.get("pending_approval"):
            return st
        time.sleep(0.05)
    return svc.state()


def read_flow_events(root: Path, flow_id: str):
    path = root / "runs" / "flows" / flow_id / "flow.json"
    if not path.exists():
        return []
    return (json.loads(path.read_text(encoding="utf-8")) or {}).get("events") or []


def section_base(svc, root, train, val, fake):
    """Original service contract: inspect/imports/apply/build/approval."""
    info=svc.inspect(str(root/"d.npz"))
    assert info["ok"] and info["units"]==27, info
    # R63: the read entry point registers a pointer manifest that is
    # visible through list_imports and passes check_imports.
    assert info.get("import") and not info["import"].get("error"), info
    imps=svc.list_imports()
    assert imps["ok"] and imps["imports"], imps
    assert any(Path(i["source_path"])==(root/"d.npz").resolve() for i in imps["imports"]), imps
    check=svc.check_imports()
    assert check["ok"] and check["all_ok"], check
    # idempotent: inspecting again does not duplicate the pointer
    before=len(imps["imports"])
    info2=svc.inspect(str(root/"d.npz"))
    assert info2["import"].get("already_registered") is True, info2
    assert len(svc.list_imports()["imports"])==before
    # R63: an explicit import-data entry point is visible immediately too.
    note=root/"note.md"
    note.write_text("external evidence note\n")
    imp=svc.import_data({"src":str(note),"kind":"evidence"})
    assert imp["ok"] and imp["import"]["source_path"]==str(note.resolve()), imp
    assert any(i["source_path"]==str(note.resolve()) for i in svc.list_imports()["imports"])
    # R27: the Search/Fetch usage ledger reader is wired even before any call.
    usage=svc.web_usage()
    assert usage["ok"] and usage["calls"]==0 and usage["path"].endswith("web_usage.jsonl"), usage
    st = svc.state()
    assert st["status"]=="idle"
    assert st["ui"]["busy"] is None and st["ui"]["can_cancel"] is False, st["ui"]
    # apply without asset should fail cleanly
    res=svc.apply({"asset":"nope","input":str(root/"d.npz"),"mode":"batch"})
    assert res["ok"] is False and res.get("code"), res
    # build through service with fake provider
    r=svc.build({"train":str(train),"val":str(val),
                 "name":"ui-asset","auto_rounds":0,"improvement":0.01})
    assert r["ok"], r
    st = wait(svc, ("done", "error"))
    assert st["status"]=="done", st
    # D6/t8: a terminal state must be published only after the write token is
    # released; otherwise a poller that starts the next write sees F-323 BUSY.
    assert svc.busy() is None, svc.busy()
    assert svc.save_settings({}).get("ok") is not False, "next write must not hit F-323"
    assert (root/"assets"/"ui-asset"/"asset.json").exists()
    assert st["agents"].get("coordinator") == "done", st["agents"]
    assert st["agents"].get("supervisor") == "closed", st["agents"]
    details = st["agent_details"]
    assert details["supervisor"]["state"] == "closed", details
    for role in ("coordinator", "analyst", "evidence", "method"):
        assert details[role]["state"] == "done", (role, details[role])
    assert details["build"]["state"] == "done", details["build"]
    assert details["result"]["state"] == "done", details["result"]
    assert st["result"]["asset_name"] == "ui-asset", st["result"]
    assert st["result"]["ba"] == st["ba"], st["result"]
    assert st["rounds_remaining"] == 0
    # R88: internal validation/split fields never reach the detail view.
    detail = svc.asset_detail({"name": "ui-asset"})
    assert detail["ok"], detail
    val_view = detail["detail"]["validation"] or {}
    assert "protocol" not in val_view and "selection" not in val_view, val_view
    assert "metrics" in val_view, val_view
    raw_view = detail["detail"]["raw"]
    assert "protocol" not in (raw_view.get("validation") or {}), raw_view.get("validation")
    assert "selection" not in (raw_view.get("validation") or {}), raw_view.get("validation")
    # user approval path
    r=svc.build({"train":str(train),"val":str(val),
                 "name":"ui-asset-2","auto_rounds":0,"improvement":0.01,
                 "auto_approve":False})
    assert r["ok"], r
    st = wait_pending(svc)
    assert st.get("pending_approval"), st
    assert svc.decide_approval(True)["ok"]
    st = wait(svc, ("done", "error"))
    assert st["status"]=="done", st
    assert (root/"assets"/"ui-asset-2"/"asset.json").exists(), st
    print("ui service ok:", info["units"], "units; build", st["ba"],
          "remaining", st["rounds_remaining"], "agents", st["agents"], "approval ok")


def section_reject_question(root, cfg):
    """R7: rejection carries a question; a new Supervisor session re-checks it."""
    fake = make_fake(supervisor_proposals=2, builds=1)
    svc = _svc(cfg, provider_factory=lambda *a, **k: fake)
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    r = svc.build({"train": str(root/"train2.npz"), "val": str(root/"val2.npz"),
                   "name": "ui-reject", "auto_rounds": 0, "improvement": 0.01,
                   "auto_approve": False})
    assert r["ok"], r
    st = wait_pending(svc)
    assert st.get("pending_approval"), st
    question = "请增加 50Hz 陷波，并说明窗长与重叠比例"
    dec = svc.decide_approval(False, question=question)
    assert dec["ok"] and dec["decision"]["question"] == question, dec
    # The Supervisor opens a new session with the question; the run then
    # finishes with the second (approved) proposal.
    st = wait_pending(svc)
    assert st.get("pending_approval"), st
    approvals = svc.state()["approvals"]
    assert approvals and approvals[0]["question"] == question, approvals
    assert approvals[0]["approved"] is False, approvals
    assert svc.decide_approval(True)["ok"]
    st = wait(svc, ("done", "error"))
    assert st["status"] == "done", st
    flow_events = read_flow_events(root, st["flow_id"])
    rejections = [e for e in flow_events if e.get("kind") == "user_rejection"]
    assert rejections and rejections[0]["question"] == question, flow_events
    assert any(e.get("kind") == "proposal" and e.get("attempt") == 2 for e in flow_events), flow_events
    # The second Supervisor session really receives the user question: the
    # append-only transcript logs the full re-check payload (R7 input, not just
    # a UI popup).
    transcript = root / "runs" / "flows" / st["flow_id"] / "sessions" / "supervisor.jsonl"
    assert transcript.exists(), transcript
    rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    input_rows = [r for r in rows if r.get("kind") == "input"]
    assert len(input_rows) >= 2, rows
    second = input_rows[-1]
    assert second["session_id"].endswith("supervisor:2"), second["session_id"]
    payload_text = json.dumps(second.get("payload"), ensure_ascii=False)
    assert "user_question" in payload_text, payload_text[:400]
    assert question in payload_text, payload_text[:400]
    assert (root/"assets"/"ui-reject"/"asset.json").exists()
    print("R7 reject-question ok: flow events carry question, supervisor re-checked")


def section_r1_labels_profile(root, cfg):
    """R1: user label table + Profile form reach the readers/Supervisor."""
    fake = make_fake(builds=1)
    svc = _svc(cfg, provider_factory=lambda *a, **k: fake)
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    # label table maps npz row ids (unit ids) to labels; keep them consistent.
    d = np.load(root/"d.npz"); sub = d["subjects"]; y = d["labels"]; ids = np.arange(len(y))
    labels_csv = root/"labels.csv"
    expected = {}
    with labels_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["unit_id", "label", "subject"])
        for uid, lab, sj in zip(ids, y, sub):
            flipped = 1 - int(lab)  # the user table wins over the in-file labels
            expected[str(int(uid))] = str(flipped)
            w.writerow([int(uid), flipped, str(sj)])
    # _prepare_build_inputs applies the user table (no core semantics change).
    train, val, choice, mode, summary = svc._prepare_build_inputs({
        "split_mode": "manual", "train": str(root/"train2.npz"),
        "val": str(root/"val2.npz"), "labels": str(labels_csv),
        "unit_mapping": {"unit": "trial", "array": "passthrough"},
    })
    assert mode == "manual" and summary["evaluation_kind"] == "holdout", summary
    assert train.units and all(u.label is not None for u in train.units), train.units[:3]
    assert val.units and all(u.label is not None for u in val.units), val.units[:3]
    assert all(u.label == expected[u.unit_id] for u in train.units), train.units[:3]
    assert all(u.label == expected[u.unit_id] for u in val.units), val.units[:3]
    assert train.unit_mapping.get("unit") == "trial", train.unit_mapping
    # Profile is forwarded into the Supervisor payload (R1/R2).
    profile = {"dataset": "PROFILE-D1", "task_family": "tuab-abnormal",
               "unit": "trial", "array": "passthrough", "notes": "R1 profile check"}
    r = svc.build({"train": str(root/"train2.npz"), "val": str(root/"val2.npz"),
                   "name": "ui-profile", "auto_rounds": 0, "improvement": 0.01,
                   "labels": str(labels_csv), "profile": profile})
    assert r["ok"], r
    st = wait(svc, ("done", "error"))
    assert st["status"] == "done", st
    supervisor_prompts = [user for role, user in fake.calls if role == "supervisor"]
    assert supervisor_prompts and any("PROFILE-D1" in p for p in supervisor_prompts), \
        supervisor_prompts
    print("R1 labels/profile ok: labels applied at read, profile reached Supervisor")


def section_preprocessed_import(root, cfg):
    """R59/R60: wizard scan -> generate three-piece -> validate -> build."""
    svc = _svc(cfg, provider_factory=lambda *a, **k: make_fake())
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    src = root/"d.npz"
    # step 1: inspect + register the imports pointer (R63 interface).
    info = svc.inspect(str(src))
    assert info["ok"] and info["units"] == 27, info
    imp = svc.import_data({"src": str(src), "kind": "dataset",
                           "dims": {"units": info["units"]}})
    assert imp["ok"] and imp["import"]["source_path"] == str(src.resolve()), imp
    # _validate_import_hidden(): nothing to do; just make sure pointer visible.
    assert any(i["source_path"] == str(src.resolve()) for i in svc.list_imports()["imports"])
    # step 3: generate the three-piece bundle under the data root.
    out_dir = root / "runs" / "import-preprocess" / "wiz1"
    gen = svc.preprocess_import({
        "src": str(src), "out_dir": str(out_dir),
        "spec": {"bandpass": [0.1, 40.0], "notch": 50.0,
                 "window_s": 0.5, "step_s": 0.5},
    })
    assert gen["ok"], gen
    bundle = gen["summary"]
    assert Path(bundle["out_dir"]).name == "wiz1", bundle
    assert (out_dir/"manifest.csv").exists() and (out_dir/"report.json").exists(), gen
    assert (out_dir/"preprocessed").exists(), gen
    assert bundle["n_units"] == 27, bundle
    assert gen["import"]["source_path"] == str(src.resolve()), gen["import"]
    assert bundle.get("labels_path") == str(out_dir/"labels.csv"), bundle
    assert (out_dir/"labels.csv").exists(), gen
    # the generated bundle is registered in the storage ledger
    ledger = (root/"ledger.jsonl").read_text(encoding="utf-8")
    assert "import-preprocess" in ledger, ledger[-400:]
    # the source stays a pointer: it is registered, never copied into runs/
    assert not (out_dir/"d.npz").exists()
    assert any(i["source_path"] == str(src.resolve()) for i in svc.list_imports()["imports"])
    # step 3b: validate shape/units/labels.
    val = svc.validate_preprocessed({"path": str(out_dir)})
    assert val["ok"] and val["valid"], val
    assert val["checks"] == {"shape": True, "units": True, "labels": True}, val["checks"]
    assert val["summary"]["n_units"] == 27 and val["summary"]["n_windows"] == 27, val["summary"]
    # a labels table may override manifest labels; still valid.
    labels = root/"wiz-labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["unit_id", "label"])
        for uid, lab in zip(np.arange(27), np.load(root/"d.npz")["labels"]):
            w.writerow([int(uid), int(lab)])
    val2 = svc.validate_preprocessed({"path": str(out_dir), "labels": str(labels)})
    assert val2["ok"] and val2["valid"], val2
    # invalid bundle -> structured F-070 (never raises).
    bad = svc.validate_preprocessed({"path": str(root/"nope")})
    assert bad["ok"] is False and bad["code"] == "F-070", bad
    # step 4: deterministic build from the three-piece bundle (kfold).
    started = svc.build_preprocessed({
        "name": "wiz-asset", "split_mode": "kfold", "k": 2, "seed": 0,
        "train": str(out_dir), "labels": str(labels),
        "keep_preprocess": True, "preprocess_dir": str(out_dir),
    })
    assert started["ok"], started
    st = wait(svc, ("done", "error"), timeout=300)
    assert st["status"] == "done", st
    assert (root/"assets"/"wiz-asset"/"asset.json").exists(), st
    assert (out_dir/"manifest.csv").exists(), "keep_preprocess=True must keep the bundle"
    detail = svc.asset_detail({"name": "wiz-asset"})
    assert detail["ok"] and detail["detail"]["validation"].get("metrics"), detail
    assert "protocol" not in (detail["detail"]["validation"] or {}), detail["detail"]["validation"]
    # mixed raw/preprocessed manual build -> F-070 (bundle validation at the UI boundary).
    mixed = svc.build_preprocessed({
        "name": "wiz-mixed", "split_mode": "manual",
        "train": str(out_dir), "val": str(root/"val2.npz"),
    })
    assert mixed["ok"] is False and mixed["code"] == "F-070", mixed
    assert mixed["detail"]["reason"] == "PREPROCESSED_INPUT_INVALID", mixed
    # R60: keep_preprocess=False cleans only wizard-generated bundles.
    gen2 = svc.preprocess_import({"src": str(src), "out_dir": str(root/"runs"/"import-preprocess"/"wiz2"),
                                  "spec": {"window_s": 0.5, "step_s": 0.5}})
    assert gen2["ok"], gen2
    started = svc.build_preprocessed({
        "name": "wiz-asset-2", "split_mode": "kfold", "k": 2, "seed": 0,
        "train": gen2["summary"]["out_dir"], "preprocess_dir": gen2["summary"]["out_dir"],
        "keep_preprocess": False,
    })
    assert started["ok"], started
    st = wait(svc, ("done", "error"), timeout=300)
    assert st["status"] == "done", st
    assert not (Path(gen2["summary"]["out_dir"])/"manifest.csv").exists(), \
        "keep_preprocess=False must clean the generated bundle"
    print("R59/R60 import wizard ok: generate/validate/build + keep/cleanup")


def section_cancel_and_mutex(root, cfg):
    """D3/D6: cancel_build + F-323 write mutex while a build is running."""
    fake = make_fake(builds=1)
    svc = _svc(cfg, provider_factory=lambda *a, **k: fake)
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    r = svc.build({"train": str(root/"train2.npz"), "val": str(root/"val2.npz"),
                   "name": "ui-cancel", "auto_rounds": 0, "improvement": 0.01,
                   "auto_approve": False})
    assert r["ok"], r
    st = wait_pending(svc)
    assert st.get("pending_approval"), st
    assert st["ui"]["busy"] == "build" and st["ui"]["can_cancel"] is True, st["ui"]
    # Every write RPC must fail fast with F-323 instead of racing the build.
    blocked = [
        ("apply", {"asset": "nope", "input": str(root/"d.npz"), "mode": "batch"}),
        ("only_preprocess", {"asset": "nope", "input": str(root/"d.npz"), "mode": "batch"}),
        ("import_data", {"src": str(root/"note.md"), "kind": "evidence"}),
        ("import_asset", {"src": str(root/"nope.zip")}),
        ("export_asset", {"name": "nope"}),
        ("delete_asset", {"name": "nope"}),
        ("clear_storage", {"parts": ["runs"]}),
        ("set_storage_limit", {"storage_limit_gb": 3}),
        ("adopt_storage_max", {}),
        ("cleanup_apply_outputs", {}),
        ("reset_flow", {"flow_id": st["flow_id"], "confirmed": True}),
        ("export_preprocess_and_reset", {"flow_id": st["flow_id"],
                                         "dest": str(root/"export"), "confirmed": True}),
        ("save_settings", {"api_key": "y"}),
        ("preprocess_import", {"src": str(root/"d.npz")}),
    ]
    for name, payload in blocked:
        res = getattr(svc, name)(payload)
        assert res.get("ok") is False and res.get("code") == "F-323", (name, res)
        assert res["detail"]["reason"] == "BUSY", (name, res)
    # A second pipeline build keeps the existing F-001 "already running" contract.
    dup = svc.build({"train": str(root/"train2.npz"), "val": str(root/"val2.npz"),
                     "name": "dup"})
    assert dup["ok"] is False and dup["code"] == "F-001", dup
    dup2 = svc.build_preprocessed({"name": "dup2", "split_mode": "kfold",
                                   "train": str(root/"train2.npz")})
    assert dup2["ok"] is False and dup2["code"] == "F-001", dup2
    # D3: cancel the blocked build -> interrupted + cleanup, exported kept.
    cancel = svc.cancel_build({})
    assert cancel["ok"] and cancel["interrupted"], cancel
    assert cancel["flow_id"] == st["flow_id"], cancel
    assert isinstance(cancel["cleanup"], dict), cancel
    st2 = wait(svc, ("interrupted", "error", "done"))
    assert st2["status"] == "interrupted", st2
    assert st2["message"] in ("cancelled by user", "interrupted", "job interrupted"), st2
    assert st2["ui"]["can_cancel"] is False, st2["ui"]
    assert not (root/"assets"/"ui-cancel").exists()
    # After the worker exits the write token is free again.
    import time as _time
    for _ in range(200):
        if svc.busy() is None:
            break
        _time.sleep(0.05)
    assert svc.busy() is None, svc.busy()
    imp = svc.import_data({"src": str(root/"note.md"), "kind": "evidence"})
    assert imp["ok"] and svc.busy() is None, imp
    # A second cancel without a running build is a no-op error.
    assert svc.cancel_build({})["ok"] is False
    # write gate is reentrant-safe after release
    assert svc.save_settings({"api_key": "x"})["api_key_hint"].startswith("***")
    print("D3/D6 ok: cancel_build interrupted+cleanup; 14 write RPCs return F-323")


def section_approval_timeout(root, cfg):
    """D5: the 900s approval timeout is injectable and abandons with F-092."""
    fake = make_fake(builds=1)
    svc = _svc(cfg, provider_factory=lambda *a, **k: fake, approval_timeout_s=0.2)
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    assert svc.state()["ui"]["approval_timeout_s"] == 0.2
    r = svc.build({"train": str(root/"train2.npz"), "val": str(root/"val2.npz"),
                   "name": "ui-timeout", "auto_rounds": 0, "improvement": 0.01,
                   "auto_approve": False})
    assert r["ok"], r
    st = wait(svc, ("error", "interrupted", "done"), timeout=120)
    assert st["status"] == "error", st
    assert "F-092" in str(st.get("error")), st
    assert st.get("pending_approval") is None, st
    assert st["approvals"] and st["approvals"][-1].get("timeout") is True, st["approvals"]
    assert not (root/"assets"/"ui-timeout").exists()
    print("D5 ok: approval timeout -> pending cleared, F-092 abandon")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg=root/"config.json"
        svc=_svc(cfg, provider_factory=lambda *a, **k: make_fake())
        try:
            svc.save_settings({"data_root": str(root), "api_key": "x"})
            make_npz(root/"d.npz")
            train, val = make_split_npz(root)
            section_base(svc, root, train, val, svc.provider_factory())
            section_reject_question(root, cfg)
            section_r1_labels_profile(root, cfg)
            section_preprocessed_import(root, cfg)
            section_cancel_and_mutex(root, cfg)
            section_approval_timeout(root, cfg)
        finally:
            for s in _SERVICES:
                try:
                    s.close()
                except Exception:  # noqa: BLE001 - best-effort teardown
                    pass
    print("ALL OK")


if __name__=="__main__":
    raise SystemExit(main())
