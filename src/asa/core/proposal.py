"""Proposal envelope (task card + preprocessing) and approval bundle."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .errors import AsaError


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def make_proposal(task_card: dict, preprocessing: dict) -> dict:
    return {"schema": "asa.proposal/v1", "task_card": task_card, "preprocessing": preprocessing}


def save_proposal(proposal: dict, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tc = out_dir / "task_card.json"
    pp = out_dir / "preprocessing.json"
    tc.write_text(json.dumps(proposal["task_card"], ensure_ascii=False, indent=2), encoding="utf-8")
    pp.write_text(json.dumps(proposal["preprocessing"], ensure_ascii=False, indent=2), encoding="utf-8")
    envelope = out_dir / "proposal.json"
    envelope.write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "proposal": str(envelope),
        "proposal_sha256": _sha256_file(envelope),
        "artifacts": [
            {"kind": "task_card", "path": str(tc), "sha256": _sha256_file(tc)},
            {"kind": "preprocessing", "path": str(pp), "sha256": _sha256_file(pp)},
        ],
    }


def approve(proposal: dict, artifacts: list[dict], mode: str = "user") -> dict:
    if not artifacts:
        raise AsaError("F-003", "no artifacts to approve")
    return {
        "schema": "asa.approval/v1",
        "approval_id": uuid.uuid4().hex[:12],
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "approved_by": "user" if mode == "user" else "auto",
        "mode": mode,
        "proposal_sha256": hashlib.sha256(_canonical(proposal)).hexdigest(),
        "artifacts": artifacts,
    }


def verify_approval(approval: dict, proposal: dict) -> None:
    if approval.get("schema") != "asa.approval/v1":
        raise AsaError("F-003", "invalid approval schema")
    if approval.get("proposal_sha256") != hashlib.sha256(_canonical(proposal)).hexdigest():
        raise AsaError("F-003", "approval does not match proposal")
    for art in approval.get("artifacts", []):
        p = Path(art["path"])
        if not p.exists():
            raise AsaError("F-003", f"approved artifact missing: {p}")
        if _sha256_file(p) != art["sha256"]:
            raise AsaError("F-003", f"approved artifact changed: {p}")
