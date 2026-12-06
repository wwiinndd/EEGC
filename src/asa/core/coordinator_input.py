"""Coordinator input bundle (R13), S0 validation, S1 freeze and handoff (R17).

The Coordinator never rescans raw signals: it receives artifact paths + hashes
(task card, read-stage inventory/records, preprocessing spec/manifest/report),
the user-selected ``split_choice`` and a budget. The handoff it emits for the
analyst contains only counts, hashes and the frozen split summary -- never
per-record test labels or raw data paths (R17/R22).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic
from .records import load_records
from .split_plan import materialize_and_freeze, normalize_choice, validate_split_choice, verify_split_plan

SCHEMA_INPUT = "asa.coordinator_input/v1"
SCHEMA_HANDOFF = "asa.handoff/v1"
DEFAULT_BUDGET = {"token": 200_000, "wall_time_s": 3600, "concurrency": 1}

_FORBIDDEN_KEYS = {
    "record_ids",
    "records",
    "labels",
    "label_map",
    "raw_paths",
    "source_paths",
    "unit_paths",
    "subjects_by_record",
}
_RAW_SUFFIXES = (".edf", ".bdf", ".set", ".npz", ".npy", ".mat", ".fif")


def _entry(path: str | Path, *, sha: str | None = None, role: str = "artifact") -> dict:
    path = Path(path)
    if not path.exists():
        raise AsaError("F-010", f"{role} not found: {path}", {"reason": "INPUT_INVALID", "role": role})
    digest = sha or sha256_file(path)
    return {"path": str(path), "sha256": digest}


def _check_hash(entry: dict, *, role: str) -> None:
    if not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256"):
        raise AsaError("F-001", f"coordinator input: {role} entry is incomplete",
                       {"reason": "INPUT_INVALID", "role": role})
    path = Path(entry["path"])
    if not path.exists():
        raise AsaError("F-002", f"coordinator input: {role} file missing: {path}",
                       {"reason": "HASH_MISMATCH", "role": role})
    actual = sha256_file(path)
    if actual != entry["sha256"]:
        raise AsaError("F-002", f"coordinator input: {role} hash mismatch",
                       {"reason": "HASH_MISMATCH", "role": role, "expected": entry["sha256"], "got": actual})


def _normalize_budget(budget: dict | None) -> dict:
    merged = dict(DEFAULT_BUDGET)
    merged.update(budget or {})
    if "tokens" in merged and "token" not in (budget or {}):
        merged["token"] = merged["tokens"]
    try:
        merged["token"] = int(merged["token"])
        merged["wall_time_s"] = float(merged["wall_time_s"])
        merged["concurrency"] = int(merged["concurrency"])
    except (TypeError, ValueError) as exc:
        raise AsaError("F-001", f"invalid budget: {exc}", {"reason": "BUDGET_INVALID"}) from exc
    return merged


def _validate_budget(budget: dict) -> None:
    if budget["token"] <= 0 or budget["wall_time_s"] <= 0 or budget["concurrency"] < 1:
        raise AsaError("F-001", "budget values must be positive",
                       {"reason": "BUDGET_INVALID", "budget": budget})


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _inventory_summary(inventory: dict) -> dict:
    keys = ("source_format", "unit_kind", "n_records", "n_units", "n_subjects",
            "classes", "class_counts", "detected_split", "sfreq", "channels", "has_labels")
    return {k: inventory.get(k) for k in keys}


def _preprocess_summary(preprocess_dir: Path, spec_path: str | Path | None) -> dict:
    report_path = preprocess_dir / "report.json"
    manifest_path = preprocess_dir / "manifest.csv"
    if not report_path.exists() or not manifest_path.exists():
        raise AsaError("F-020", f"preprocessing bundle is incomplete: {preprocess_dir}",
                       {"reason": "PREPROCESS_INCOMPLETE"})
    report = _read_json(report_path)
    spec = None
    if spec_path is not None:
        spec = _entry(spec_path, role="preprocessing spec")
    return {
        "report": _entry(report_path, role="preprocessing report"),
        "manifest": _entry(manifest_path, role="preprocessing manifest"),
        "spec": spec,
        "n_ok": int(report.get("n_units", 0)),
        "n_errors": int(report.get("n_errors", 0)),
        "dims": report.get("dims"),
        "sfreq": report.get("sfreq"),
        "window_s": (report.get("spec") or {}).get("window_s"),
    }


def assemble_coordinator_input(
    *,
    flow_id: str,
    task_card_path: str | Path,
    inventory_path: str | Path,
    records_path: str | Path,
    preprocess_dir: str | Path,
    split_choice,
    budget: dict | None = None,
    preprocessing_spec_path: str | Path | None = None,
    approval_path: str | Path | None = None,
    proposal_path: str | Path | None = None,
    dataset_summary: dict | None = None,
    knowledge_pack_id: str | None = None,
) -> dict:
    """Assemble the R13 input bundle (paths + hashes + summaries + budget)."""
    choice = normalize_choice(split_choice)
    preprocess_dir = Path(preprocess_dir)
    inventory = _read_json(inventory_path)
    preprocessing = _preprocess_summary(preprocess_dir, preprocessing_spec_path)
    bundle = {
        "schema": SCHEMA_INPUT,
        "flow_id": str(flow_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_card": _entry(task_card_path, role="task card"),
        "inventory": {
            **_entry(inventory_path, role="inventory"),
            "summary": _inventory_summary(inventory),
        },
        "records": {
            **_entry(records_path, role="records"),
            "n_records": int(inventory.get("n_records", 0) or 0),
        },
        "preprocessing": preprocessing,
        "split_choice": choice.to_dict(),
        "budget": _normalize_budget(budget),
        "dataset_summary": dataset_summary or _inventory_summary(inventory),
        "knowledge_pack_id": knowledge_pack_id,
        "approval": None,
        "proposal": None,
    }
    if approval_path is not None:
        approval = _read_json(approval_path)
        bundle["approval"] = {**_entry(approval_path, role="approval"),
                              "approval_id": approval.get("approval_id"),
                              "proposal_sha256": approval.get("proposal_sha256")}
    if proposal_path is not None:
        bundle["proposal"] = _entry(proposal_path, role="proposal")
    return bundle


def save_coordinator_input(bundle: dict, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    path = write_json_atomic(out_dir / "coordinator_input.json", bundle)
    return {"path": str(path), "sha256": sha256_file(path)}


def _verify_approval(bundle: dict) -> None:
    approval_meta = bundle.get("approval")
    if not approval_meta:
        raise AsaError("F-003", "task card / preprocessing approval is missing",
                       {"reason": "NOT_APPROVED"})
    _check_hash(approval_meta, role="approval")
    approval = _read_json(approval_meta["path"])
    if approval.get("schema") != "asa.approval/v1":
        raise AsaError("F-003", "invalid approval schema", {"reason": "NOT_APPROVED"})
    if not approval.get("proposal_sha256"):
        raise AsaError("F-003", "approval is missing the proposal hash", {"reason": "NOT_APPROVED"})
    artifacts = {a.get("kind"): a for a in approval.get("artifacts", [])}
    card = artifacts.get("task_card")
    if not card or card.get("sha256") != bundle["task_card"]["sha256"]:
        raise AsaError("F-003", "task card was not approved (or changed after approval)",
                       {"reason": "NOT_APPROVED"})
    pp = artifacts.get("preprocessing")
    spec = bundle.get("preprocessing", {}).get("spec")
    if not pp or (spec is not None and pp.get("sha256") != spec["sha256"]):
        raise AsaError("F-003", "preprocessing spec was not approved (or changed after approval)",
                       {"reason": "NOT_APPROVED"})
    proposal_meta = bundle.get("proposal")
    if proposal_meta:
        _check_hash(proposal_meta, role="proposal")
        from .proposal import verify_approval

        verify_approval(approval, _read_json(proposal_meta["path"]))


def validate_coordinator_input(bundle: dict, *, require_approval: bool = True) -> dict:
    """S0: field/hash/approval/preprocessing/split/budget validation."""
    if not isinstance(bundle, dict) or bundle.get("schema") != SCHEMA_INPUT:
        raise AsaError("F-001", "invalid coordinator input bundle schema",
                       {"reason": "INPUT_INVALID"})
    for key in ("flow_id", "task_card", "inventory", "records", "preprocessing", "split_choice"):
        if not bundle.get(key):
            raise AsaError("F-001", f"coordinator input is missing {key}",
                           {"reason": "INPUT_INVALID", "field": key})
    _check_hash(bundle["task_card"], role="task card")
    _check_hash(bundle["inventory"], role="inventory")
    _check_hash(bundle["records"], role="records")
    for role, entry in (("preprocessing report", bundle["preprocessing"].get("report")),
                        ("preprocessing manifest", bundle["preprocessing"].get("manifest")),
                        ("preprocessing spec", bundle["preprocessing"].get("spec"))):
        if entry is not None:
            _check_hash(entry, role=role)
    if require_approval:
        _verify_approval(bundle)
    pre = bundle["preprocessing"]
    if int(pre.get("n_errors", 0)) != 0:
        raise AsaError("F-020", f"preprocessing finished with {pre.get('n_errors')} errors",
                       {"reason": "PREPROCESS_INCOMPLETE", "n_errors": pre.get("n_errors")})
    if int(pre.get("n_ok", 0)) <= 0:
        raise AsaError("F-020", "preprocessing produced no units",
                       {"reason": "PREPROCESS_INCOMPLETE"})
    budget = _normalize_budget(bundle.get("budget"))
    _validate_budget(budget)
    records = load_records(bundle["records"]["path"])
    split_summary = validate_split_choice(bundle["split_choice"], records)
    inventory = _read_json(bundle["inventory"]["path"])
    return {
        "ok": True,
        "flow_id": bundle.get("flow_id"),
        "records": records,
        "records_sha256": bundle["records"]["sha256"],
        "dataset_summary": bundle.get("dataset_summary") or _inventory_summary(inventory),
        "split_summary": split_summary,
        "budget": budget,
    }


def freeze_coordinator_split(
    bundle: dict,
    out_dir: str | Path,
    *,
    require_approval: bool = True,
) -> dict:
    """S1: validate then materialize and freeze ``split_plan.json``."""
    checked = validate_coordinator_input(bundle, require_approval=require_approval)
    frozen = materialize_and_freeze(
        checked["records"],
        bundle["split_choice"],
        out_dir,
        records_sha256=checked["records_sha256"],
    )
    frozen["split_summary"] = checked["split_summary"]
    return frozen


def record_split_frozen(flow, frozen: dict, bundle: dict | None = None) -> None:
    """Update the flow state after S1 (phase + input/output hashes), durable."""
    payload = {
        "split_plan": frozen["path"],
        "split_sha256": frozen["sha256"],
        "plan_sha256": frozen.get("plan_sha256"),
    }
    if bundle:
        payload["input_hashes"] = {
            "task_card": bundle.get("task_card", {}).get("sha256"),
            "inventory": bundle.get("inventory", {}).get("sha256"),
            "records": bundle.get("records", {}).get("sha256"),
            "preprocessing_report": (bundle.get("preprocessing") or {}).get("report", {}).get("sha256"),
            "preprocessing_manifest": (bundle.get("preprocessing") or {}).get("manifest", {}).get("sha256"),
            "preprocessing_spec": ((bundle.get("preprocessing") or {}).get("spec") or {}).get("sha256"),
        }
    if hasattr(flow, "event"):
        flow.event("split_frozen", **payload)
    flow.set_phase("split_frozen")


def _strip_fold(fold: dict) -> dict:
    out = {"fold": fold.get("fold")}
    for side in ("train", "eval"):
        src = fold.get(side, {})
        out[side] = {
            "n_records": src.get("n_records"),
            "n_subjects": src.get("n_subjects"),
            "class_counts": src.get("class_counts", {}),
        }
    return out


def split_handoff_summary(frozen: dict) -> dict:
    plan = frozen.get("plan") or verify_split_plan(frozen["path"])
    return {
        "mode": plan["mode"],
        "evaluation_kind": plan["evaluation_kind"],
        "params": plan.get("params", {}),
        "sha256": plan["sha256"],
        "n_folds": plan["n_folds"],
        "n_records": plan["n_records"],
        "n_subjects": plan["n_subjects"],
        "classes": plan["classes"],
        "class_counts": plan.get("class_counts", {}),
        "folds": [_strip_fold(f) for f in plan.get("folds", [])],
    }


def primitive_registry() -> dict:
    """Registry snapshot exposed to the analyst (implemented primitives only)."""
    from ..tools.classifiers import CLASSIFIERS
    from ..tools.features import FEATURES

    return {"features": sorted(FEATURES), "classifiers": sorted(CLASSIFIERS)}


def build_handoff(
    bundle: dict,
    frozen: dict,
    *,
    knowledge_pack_id: str | None = None,
    registry: dict | None = None,
) -> dict:
    """Build the analyst handoff bundle; never includes test labels/raw data."""
    checked = validate_coordinator_input(bundle)
    pre = bundle["preprocessing"]
    split = split_handoff_summary(frozen)
    if split["sha256"] != frozen["sha256"]:
        raise AsaError("F-002", "split plan hash does not match the frozen artifact",
                       {"reason": "HASH_MISMATCH"})
    handoff = {
        "schema": SCHEMA_HANDOFF,
        "flow_id": bundle["flow_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_card": {"path": bundle["task_card"]["path"], "sha256": bundle["task_card"]["sha256"]},
        "dataset_summary": {
            "source_format": checked["dataset_summary"].get("source_format"),
            "unit_kind": checked["dataset_summary"].get("unit_kind"),
            "n_records": checked["dataset_summary"].get("n_records"),
            "n_subjects": checked["dataset_summary"].get("n_subjects"),
            "classes": checked["dataset_summary"].get("classes"),
            "class_counts": checked["dataset_summary"].get("class_counts", {}),
            "sfreq": checked["dataset_summary"].get("sfreq"),
            "channels": checked["dataset_summary"].get("channels"),
        },
        "preprocessing": {
            "manifest_sha256": pre["manifest"]["sha256"],
            "report_sha256": pre["report"]["sha256"],
            "spec_sha256": (pre.get("spec") or {}).get("sha256"),
            "n_ok": pre.get("n_ok"),
            "n_errors": pre.get("n_errors"),
            "dims": pre.get("dims"),
            "sfreq": pre.get("sfreq"),
            "window_s": pre.get("window_s"),
        },
        "split": split,
        "registry": registry or primitive_registry(),
        "knowledge_pack_id": knowledge_pack_id or bundle.get("knowledge_pack_id"),
        "budget": checked["budget"],
    }
    check_handoff_safe(handoff)
    return handoff


def _walk(node, path="") -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _FORBIDDEN_KEYS:
                raise AsaError("F-001", f"handoff leaks forbidden field {key!r} at {path or '<root>'}",
                               {"reason": "INPUT_INVALID", "field": key})
            _walk(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _walk(value, f"{path}[{i}]")
    elif isinstance(node, str):
        if node.lower().endswith(_RAW_SUFFIXES):
            raise AsaError("F-001", f"handoff leaks raw data path at {path or '<root>'}",
                           {"reason": "INPUT_INVALID", "path": node})


def check_handoff_safe(handoff: dict) -> None:
    """Assert the handoff has no test labels, per-record ids or raw data paths."""
    _walk(handoff)


def save_handoff(handoff: dict, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    path = write_json_atomic(out_dir / "handoff.json", handoff)
    return {"path": str(path), "sha256": sha256_file(path), "canonical_sha256": sha256_canonical(handoff)}


def assemble_from_supervisor_handoff(
    *,
    flow,
    handoff: dict,
    train,
    val,
    split_choice,
    budget: dict | None = None,
    read_out: str | Path | None = None,
    approval_path: str | Path | None = None,
    preprocessing_spec_path: str | Path | None = None,
    proposal_path: str | Path | None = None,
    dataset_summary: dict | None = None,
    knowledge_pack_id: str | None = None,
) -> dict:
    """Adapter: Supervisor handoff (T1) -> R13 Coordinator input bundle.

    The Supervisor hands off task card/preprocessing artifacts + approval + the
    preprocessing result directory; this adapter adds the read-stage artifacts
    (inventory/records) and normalizes paths/hashes for S0/S1.
    """
    from .records import write_manual_read_artifacts

    flow_id = handoff.get("flow_id") or getattr(flow, "flow_id", "")
    task_card = handoff.get("task_card") or {}
    if not task_card.get("path"):
        raise AsaError("F-001", "supervisor handoff is missing the task card path",
                       {"reason": "INPUT_INVALID"})
    read_dir = Path(read_out or (Path(flow.dir) / "read"))
    read = write_manual_read_artifacts(train, val, read_dir)
    pre = handoff.get("preprocessing") or {}
    result = pre.get("result") or {}
    preprocess_dir = result.get("out_dir")
    if not preprocess_dir:
        candidate = Path(flow.dir) / "preprocess"
        if candidate.exists():
            preprocess_dir = str(candidate)
    if not preprocess_dir:
        raise AsaError("F-020", "supervisor handoff has no preprocessing output directory",
                       {"reason": "PREPROCESS_INCOMPLETE"})
    spec_path = preprocessing_spec_path or pre.get("path")
    if approval_path is None:
        approval = handoff.get("approval")
        if approval:
            approval_path = Path(flow.dir) / "approval.json"
            approval_path.write_text(json.dumps(approval, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    proposal = handoff.get("proposal")
    if proposal_path is None and proposal:
        proposal_path = proposal.get("path") if isinstance(proposal, dict) else proposal
    if proposal_path is None:
        candidate = Path(str(task_card["path"])).parent / "proposal.json"
        proposal_path = candidate if candidate.exists() else None
    return assemble_coordinator_input(
        flow_id=flow_id,
        task_card_path=task_card["path"],
        inventory_path=read["inventory_path"],
        records_path=read["records_path"],
        preprocess_dir=preprocess_dir,
        split_choice=split_choice,
        budget=budget,
        preprocessing_spec_path=spec_path,
        approval_path=approval_path,
        proposal_path=proposal_path,
        dataset_summary=dataset_summary,
        knowledge_pack_id=knowledge_pack_id,
    )
