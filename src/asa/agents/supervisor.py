"""Supervisor stage: the upstream, runtime-owned data-preparation session.

The Supervisor is *not* a tool of the Coordinator.  It is started by the outer
runtime, produces one proposal bundle (task card + preprocessing spec), waits for
the user approval gate, executes the approved preprocessing through its tool pack
and then closes.  A re-proposal after a rejection opens a **new** Supervisor
session (new context, high effort) with the user's question.

Failure semantics (R7/R12/R83):

* at most ``max_proposals`` bundles (3); every rejection escalates effort;
* ``F-091`` proposal exhausted, ``F-092`` user abandoned,
  ``F-003`` approval hash mismatch, ``F-060`` preprocessing failed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..core.errors import AsaError
from ..core.requirements import validate_preprocessing_requirements
from ..core.proposal import approve, make_proposal, save_proposal, verify_approval
from .roles import validate_proposal


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SupervisorStage:
    def __init__(self, runtime, *, approver=None, auto_approve: bool = True,
                 max_proposals: int = 3, emit=None, requirements: dict | None = None):
        self.runtime = runtime
        self.flow = runtime.flow
        self.tools = runtime.tools
        self.approver = approver
        self.auto_approve = auto_approve
        self.max_proposals = max(1, int(max_proposals))
        self.emit = emit
        self.requirements = requirements or {}

    # -- entry -----------------------------------------------------
    def run(self, *, data_facts: dict, knowledge_digest: str = "", profile: dict | None = None) -> dict:
        flow = self.flow
        previous = None
        question = None
        for attempt in range(1, self.max_proposals + 1):
            escalation = attempt - 1  # rejected -> high (R8.2)
            session = self.runtime.open_session(
                "supervisor", escalation=escalation,
                metadata={"attempt": attempt, "proposals": self.max_proposals},
            )
            payload = {
                "flow_id": flow.flow_id,
                "stage": "proposal",
                "attempt": attempt,
                "profile": profile or {},
                "data_facts": data_facts,
                "knowledge_digest": knowledge_digest,
            }
            if previous is not None:
                payload["previous_proposal"] = previous
                payload["user_question"] = question or "Please re-check the proposal."
                payload["instruction"] = ("The user rejected the previous bundle. Re-check it "
                                         "against the user's question and return a corrected "
                                         "full bundle (both artifacts must be consistent).")
            else:
                payload["instruction"] = "Produce the task card and preprocessing proposal."
            def _proposal_contract(obj):
                validate_proposal(obj)
                validate_preprocessing_requirements(
                    obj.get("preprocessing") or {}, self.requirements)

            proposal = self.runtime.submit(session, payload, validator=_proposal_contract)

            bundle = make_proposal(proposal["task_card"], proposal["preprocessing"])
            meta = save_proposal(bundle, flow.dir / "proposal" / f"v{attempt}")
            flow.inc("supervisor_proposals")
            flow.event("proposal", attempt=attempt, proposal_sha256=meta["proposal_sha256"])

            approved, approval, question, abandon = self._approval_gate(bundle, meta, attempt)
            if approved:
                try:
                    verify_approval(approval, bundle)
                except AsaError:
                    self.runtime.close_session(session, "failed")
                    raise
                flow.event("approved", approval_id=approval.get("approval_id"),
                           mode=approval.get("mode"), attempt=attempt,
                           proposal_sha256=meta["proposal_sha256"])
                pre = self._execute_preprocessing(session, bundle["preprocessing"])
                handoff = self._handoff(attempt, bundle, meta, approval, pre, data_facts,
                                        knowledge_digest, profile)
                session.log("handoff", handoff)
                self.runtime.close_session(session, "closed")
                return handoff

            # rejected
            self.flow.inc("user_rejections")
            flow.event("user_rejection", attempt=attempt, question=question, abandon=abandon)
            self.runtime.close_session(session, "closed")
            if abandon:
                raise AsaError("F-092", "user abandoned the task at approval")
            previous = bundle
            if attempt >= self.max_proposals:
                break
        flow.event("proposal_exhausted", attempts=self.max_proposals)
        raise AsaError("F-091", f"no proposal approved after {self.max_proposals} attempts")

    # -- approval --------------------------------------------------
    def _approval_gate(self, proposal: dict, meta: dict, attempt: int):
        """Return ``(approved, approval, question, abandon)``.

        Supports the legacy approver contract (approval dict/None) and the richer
        one: ``{"approved": bool, "question": str, "abandon": bool}``.
        """
        if self.auto_approve:
            approval = approve(proposal, meta["artifacts"], mode="auto")
            verify_approval(approval, proposal)
            return True, approval, None, False
        if self.approver is None:
            raise AsaError("F-003", "user approval required but no approver")
        decision = self.approver(proposal, meta)
        if isinstance(decision, dict) and decision.get("schema") == "asa.approval/v1":
            return True, decision, None, False
        if isinstance(decision, dict) and "approved" in decision:
            if decision.get("approved"):
                approval = approve(proposal, meta["artifacts"], mode="user")
                verify_approval(approval, proposal)
                return True, approval, decision.get("question"), False
            return False, None, decision.get("question"), bool(decision.get("abandon"))
        if decision:
            # Truthy legacy value ({"approval_id": ...} or True).
            approval = decision if isinstance(decision, dict) and decision.get("approval_id") \
                else approve(proposal, meta["artifacts"], mode="user")
            verify_approval(approval, proposal)
            return True, approval, None, False
        # None/False: legacy timeout/deny -> abandon (never silently loop).
        return False, None, None, True

    # -- preprocessing --------------------------------------------
    def _execute_preprocessing(self, session, spec: dict) -> dict:
        if self.tools is None:
            raise AsaError("F-060", "supervisor has no tool pack")
        args = {"spec": spec, "out_dir": str(self.flow.dir / "preprocess")}
        result = self.tools.execute("supervisor", "run_preprocessing", args)
        session.log("tool_result", {"name": "run_preprocessing", "result": result})
        if result.get("error"):
            # Missing tool -> author it through the new-tool flow and retry once.
            if "unknown tool" in str(result.get("message", "")) or result.get("error") in ("F-140", "TOOL_MISSING"):
                created = self.tools.execute("supervisor", "request_new_tool", {
                    "name": "preprocess_default",
                    "reason": "required preprocessing tool missing",
                    "spec": spec,
                })
                session.log("tool_result", {"name": "request_new_tool", "result": created})
                result = self.tools.execute("supervisor", "run_preprocessing", args)
                session.log("tool_result", {"name": "run_preprocessing", "result": result})
            if result.get("error"):
                raise AsaError("F-060", f"supervisor preprocessing failed: {result}")
        if result.get("status") == "failed" or result.get("n_errors"):
            raise AsaError("F-060", f"supervisor preprocessing failed: {result}")
        self.flow.event("preprocess_done", n_units=result.get("n_units"),
                        n_errors=result.get("n_errors", 0))
        return result

    # -- handoff ---------------------------------------------------
    def _handoff(self, attempt: int, bundle: dict, meta: dict, approval: dict,
                 pre: dict, data_facts: dict, knowledge_digest: str,
                 profile: dict | None) -> dict:
        artifacts = meta["artifacts"]
        handoff = {
            "schema": "asa.handoff/v1",
            "flow_id": self.flow.flow_id,
            "from": "supervisor",
            "to": "coordinator",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "proposal_attempt": attempt,
            "task_card": {
                "path": artifacts[0]["path"],
                "sha256": artifacts[0]["sha256"],
                "body": bundle["task_card"],
            },
            "preprocessing": {
                "path": artifacts[1]["path"],
                "sha256": artifacts[1]["sha256"],
                "spec": bundle["preprocessing"],
                "result": {k: pre.get(k) for k in
                           ("out_dir", "manifest", "manifest_sha256", "n_units", "n_errors", "n_windows")},
            },
            "approval": approval,
            "data_facts": data_facts,
            "knowledge_digest": knowledge_digest,
            "profile": profile or {},
            "policy": {"temperature": 0.0, "efforts": {"supervisor": "standard->high on reject"}},
            "supervisor_session_closed": True,
        }
        out_dir = self.flow.dir / "handoff"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "supervisor_to_coordinator.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(handoff, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        self.flow.event("handoff", to="coordinator", path=str(path),
                        task_card_sha256=artifacts[0]["sha256"],
                        preprocessing_sha256=artifacts[1]["sha256"])
        return handoff
