"""Coordinator stage: one independent LLM session for the whole analysis phase.

The Coordinator owns *no* deterministic pipeline code beyond the tools it may
call.  Its tool surface is fixed to:

``run_analyst`` / ``audit_space`` / ``run_build`` / ``finish``

so it can schedule Analyst, Evidence/Method auditors and the deterministic build
executor, but it can never invoke the Supervisor (which closed after handoff).
Analyst/auditors are reused sessions for the analysis phase (R20), each with its
own transcript.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..core.build import BuildSpec, Plan, build_asset, build_asset_from_split_plan
from ..core.errors import AsaError
from .dedup import (findings_summary, forbidden_payload, history_entry, is_duplicate,
                    plan_sigs, space_hash)
from .roles import validate_coordinator, validate_space, validate_verdict


def audit_exhaustion_policy(findings: list, repair_used: bool) -> str:
    """Decide what to do when max audit rounds are reached.

    ``reject``  — high/blocker findings remain;
    ``repair``  — only low/medium findings and no repair-only round used yet;
    ``waive``   — repair-only round already used and findings are still non-blocking.
    """
    blocking = [f for f in (findings or [])
                if str(f.get("severity") or "").lower() in ("high", "blocker")]
    if blocking:
        return "reject"
    return "waive" if repair_used else "repair"


def _plans(space: dict) -> list[Plan]:
    return [
        Plan(
            id=p["id"], features=p["features"], feature_params=p.get("feature_params") or {},
            classifier=p["classifier"], classifier_params=p.get("classifier_params") or {},
        )
        for p in space["plans"]
    ]


@dataclass
class AnalysisState:
    space: dict | None = None
    space_version: int = 0
    audit_versions: int = 0
    revisions: int = 0
    pending_findings: list = field(default_factory=list)
    repair_only: bool = False
    repair_used: bool = False
    waived_findings: list = field(default_factory=list)
    verdict: str | None = None
    builds: list = field(default_factory=list)
    best: Path | None = None
    best_ba: float = -1.0
    failures: int = 0
    no_improve: int = 0
    stopped: bool = False
    finish: dict | None = None
    last_metrics: dict | None = None
    # R99 attempt history / duplicate gate
    history: list = field(default_factory=list)
    space_hash: str | None = None
    plan_sigs: list = field(default_factory=list)
    duplicate: bool = False
    duplicate_reason: str | None = None
    consecutive_duplicates: int = 0
    last_audited_hash: str | None = None
    last_audit_findings: list = field(default_factory=list)
    current_history_index: int | None = None


class CoordinatorStage:
    def __init__(self, runtime, config, train, val, preprocessing_spec, context: dict, emit=None,
                 *, split_plan=None, dataset=None, analyst_handoff: dict | None = None):
        self.runtime = runtime
        self.flow = runtime.flow
        self.config = config
        self.train = train
        self.val = val
        self.preprocessing_spec = preprocessing_spec
        self.context = dict(context)
        self.emit = emit
        self.split_plan = split_plan
        self.dataset = dataset
        self.analyst_handoff = analyst_handoff
        self.state = AnalysisState()
        self.max_builds = max(1, int(config.auto_rounds) + 1)
        self.max_versions = max(1, int(config.max_versions))
        self._sessions = {}
        self._last_findings = {"evidence": [], "method": []}
        self._handoff = None
        self._wire_tools()

    # -- wiring ----------------------------------------------------
    def _wire_tools(self) -> None:
        tools = self.runtime.tools
        if tools is None:
            raise AsaError("F-040", "coordinator requires a tool pack")
        tools.flow = self.flow
        tools.subagents.update({
            "run_analyst": self._run_analyst,
            "audit_space": self._audit_space,
            "run_build": self._run_build,
            "finish": self._finish,
        })

    def _session(self, role: str):
        session = self._sessions.get(role)
        if session is None:
            session = self.runtime.open_session(role)
            self._sessions[role] = session
        return session

    # -- run -------------------------------------------------------
    def run(self, handoff: dict) -> dict:
        self._handoff = handoff
        coordinator = self.runtime.open_session("coordinator")
        payload = {
            "flow_id": self.flow.flow_id,
            "handoff": handoff,
            "coordinator_input": self.context.get("coordinator_input"),
            "split": self.context.get("split"),
            "budget": {"auto_rounds": self.config.auto_rounds,
                       "max_versions": self.max_versions,
                       "max_builds": self.max_builds},
            "instruction": ("Coordinate the analysis phase. The user-selected split is "
                            "frozen (split_plan.json) and no user approval is needed here."),
        }
        self._emit_agents("Coordinator analysis", active="coordinator")
        result = self.runtime.submit(
            coordinator, payload, validator=validate_coordinator,
            max_steps=int(getattr(self.config, "coordinator_max_steps", 32)),
        )
        self.runtime.close_session(coordinator, "closed")

        if self.state.verdict == "reject":
            raise AsaError("F-051", "candidate space rejected by audit")
        if self.state.best is None:
            raise AsaError("F-060", "no build succeeded")
        if isinstance(result, dict) and result.get("status") == "failed":
            raise AsaError("F-051", f"coordinator reported failure: {result}")

        final = self._finalize()
        final["coordinator"] = result
        return final

    # -- coordinator tools ----------------------------------------
    def _run_analyst(self, args: dict) -> dict:
        st = self.state
        if st.stopped:
            return {"status": "stop", "message": "analysis already stopped"}
        session = self._session("analyst")
        context = dict(self.context)
        context["handoff"] = self.analyst_handoff or self._handoff
        if st.space is None:
            effort = self.runtime.policy.resolve("analyst")
            payload = {"context": context, "instruction": "design the initial candidate space"}
        elif st.pending_findings:
            if st.audit_versions >= self.max_versions and not st.repair_only:
                st.stopped = True
                return {"status": "stop", "code": "F-051",
                        "message": "space versions exhausted"}
            st.revisions += 1
            effort = self.runtime.policy.resolve("analyst", escalation=1)
            payload = {"context": context, "previous_space": st.space,
                       "findings": st.pending_findings,
                       "instruction": (args.get("instruction") or
                                       ("REPAIR-ONLY: address only these findings. "
                                        "Do not add new plans, hypotheses or requirements; "
                                        "keep the existing design otherwise unchanged."
                                        if st.repair_only else
                                        "revise the space to resolve the audit findings"))}
            st.pending_findings = []
            st.repair_only = False
        else:
            effort = self.runtime.policy.resolve("analyst")
            payload = {"context": context, "previous_space": st.space,
                       "metrics": st.last_metrics or {},
                       "instruction": (args.get("instruction") or
                                       "propose an improved space (keep or beat the metric)")}
        payload.update(forbidden_payload(st.history))
        session.effort = effort
        task_card = self.context.get("task_card") or {}
        allowed = {str(h.get("id")) for h in (task_card.get("hypotheses") or [])
                   if isinstance(h, dict) and h.get("id")}

        def _space_contract(obj):
            validate_space(obj, allowed or None)

        space = self.runtime.submit(session, payload, validator=_space_contract)

        duplicate, reason = is_duplicate(space, st.history)
        if duplicate:
            st.duplicate = True
            st.duplicate_reason = reason
            st.consecutive_duplicates += 1
            self.flow.inc("duplicate_spaces")
            self.flow.event("duplicate_space", reason=reason,
                            consecutive=st.consecutive_duplicates,
                            space_hash=space_hash(space))
            if st.consecutive_duplicates >= 3:
                st.stopped = True
                return {"status": "stop", "duplicate": True, "code": "F-051",
                        "reason": reason, "message": "3 consecutive duplicate spaces"}
            return {"status": "duplicate", "duplicate": True, "reason": reason,
                    "consecutive": st.consecutive_duplicates,
                    "instruction": "propose a materially different plan set"}

        st.duplicate = False
        st.duplicate_reason = None
        st.consecutive_duplicates = 0
        st.space = space
        st.space_hash = space_hash(space)
        st.plan_sigs = plan_sigs(space)
        st.space_version += 1
        self.flow.inc("space_versions")
        # R32: every space version gets a fresh per-role retrieval budget.
        retrieval = getattr(self.runtime.tools, "retrieval", None)
        if retrieval is not None and hasattr(retrieval, "begin_space"):
            retrieval.begin_space(st.space_version)
            try:
                self.flow.event("search_budget_reset", space_version=st.space_version)
            except Exception:  # noqa: BLE001 - telemetry must not break analysis
                pass
        st.verdict = None
        st.history.append(history_entry(st.space_version, space))
        st.current_history_index = len(st.history) - 1
        self._emit_agents("Analyst space", active="analyst")
        return {"status": "ok", "space_version": st.space_version,
                "space_hash": st.space_hash, "plan_sigs": st.plan_sigs,
                "plans": len(space.get("plans") or []),
                "effort": effort}

    def _audit_space(self, args: dict) -> dict:
        st = self.state
        if st.stopped:
            return {"status": "stop", "message": "analysis already stopped"}
        if st.space is None:
            return {"error": "no_space", "message": "run_analyst first"}
        if st.duplicate:
            return {"status": "duplicate", "duplicate": True,
                    "reason": st.duplicate_reason or "duplicate space"}
        if st.space_hash and st.space_hash == st.last_audited_hash:
            st.duplicate = True
            st.duplicate_reason = "same space hash and findings"
            self.flow.event("duplicate_audit", space_hash=st.space_hash)
            return {"status": "duplicate", "duplicate": True,
                    "reason": "same space hash and findings; audit skipped"}
        st.audit_versions += 1
        self.flow.inc("audit_rounds")
        results = {}
        for role in ("evidence", "method"):
            self._emit_agents(f"{role.title()} audit", active=role)
            session = self._session(role)
            session.effort = self.runtime.policy.resolve(role)  # fixed high
            payload = {
                "context": self.context,
                "handoff": self.analyst_handoff or self._handoff,
                "space": st.space,
                "version": st.space_version,
                "audit_round": st.audit_versions,
                "previous_findings": self._last_findings.get(role, []),
                "instruction": (f"Audit space v{st.space_version} (current hash/version). "
                                "Re-evaluate even if you audited an earlier version."),
            }
            try:
                results[role] = self.runtime.submit(session, payload, validator=validate_verdict)
            except AsaError as exc:
                # R97.4: an auditor failure must never be treated as a pass.
                raise AsaError("F-320", f"audit {role} failed: {exc}",
                               {"reason": "AUDIT_FAILED", "auditor": role}) from exc
            self._last_findings[role] = list(results[role].get("findings") or [])
        votes = {role: r["verdict"] for role, r in results.items()}
        findings = [f for r in results.values() for f in (r.get("findings") or [])]
        st.last_audited_hash = st.space_hash
        st.last_audit_findings = list(findings)
        if st.current_history_index is not None:
            row = st.history[st.current_history_index]
            row["verdict"] = ("reject" if "reject" in votes.values() else
                              "needs_revision" if "needs_revision" in votes.values() else "pass")
            row["findings_summary"] = findings_summary(findings)
        self.flow.event("audit", version=st.space_version, round=st.audit_versions, votes=votes)
        self._emit_agents("Evidence/Method audit", active="evidence", votes=votes)
        if "reject" in votes.values():
            st.verdict = "reject"
            st.stopped = True
            return {"status": "reject", "verdict": "reject", "votes": votes,
                    "findings": findings, "code": "F-051"}
        if "needs_revision" in votes.values():
            if st.audit_versions >= self.max_versions:
                action = audit_exhaustion_policy(findings, st.repair_used)
                if action == "repair":
                    st.repair_used = True
                    st.repair_only = True
                    st.verdict = "needs_revision"
                    st.pending_findings = findings
                    self.flow.event("audit_repair_only", version=st.space_version,
                                    round=st.audit_versions,
                                    findings=findings_summary(findings))
                    return {"status": "repair_only", "verdict": "needs_revision",
                            "votes": votes, "findings": findings,
                            "message": "final audit found only non-blocking issues; "
                                       "one repair-only revision is allowed"}
                if action == "waive":
                    st.verdict = "pass_with_findings"
                    st.waived_findings = list(findings)
                    self.flow.event("audit_waived", version=st.space_version,
                                    round=st.audit_versions,
                                    findings=findings_summary(findings))
                    return {"status": "pass_with_findings", "verdict": "pass_with_findings",
                            "votes": votes, "findings": findings,
                            "message": "repair-only round used; non-blocking findings waived"}
                st.verdict = "reject"
                st.stopped = True
                return {"status": "reject", "verdict": "reject", "votes": votes,
                        "findings": findings, "code": "F-051",
                        "message": "space versions exhausted with blocking findings"}
            st.verdict = "needs_revision"
            st.pending_findings = findings
            return {"status": "needs_revision", "verdict": "needs_revision", "votes": votes,
                    "findings": findings, "audit_versions": st.audit_versions,
                    "remaining_versions": self.max_versions - st.audit_versions}
        st.verdict = "pass"
        return {"status": "pass", "verdict": "pass", "votes": votes, "findings": []}

    def _run_build(self, args: dict) -> dict:
        st = self.state
        if st.stopped:
            return {"status": "stop", "message": "analysis already stopped"}
        if st.space is None:
            return {"error": "no_space", "message": "run_analyst first"}
        if st.duplicate:
            return {"status": "duplicate", "duplicate": True,
                    "reason": st.duplicate_reason or "duplicate space",
                    "message": "build skipped for a duplicate space"}
        if st.verdict not in ("pass", "pass_with_findings"):
            return {"error": "not_audited",
                    "message": "the current space must pass audit before build"}
        if len(st.builds) >= self.max_builds:
            st.stopped = True
            return {"status": "stop", "message": "build rounds exhausted"}
        rnd = len(st.builds)
        out = self.flow.dir / "rounds" / f"r{rnd:02d}"
        self._emit_agents(f"build round {rnd + 1}/{self.max_builds}", active="coordinator")
        build_spec = BuildSpec(name=self.config.name,
                               preprocessing=self.preprocessing_spec,
                               plans=_plans(st.space))
        try:
            if self.split_plan is not None and self.dataset is not None:
                res = build_asset_from_split_plan(
                    self.dataset, self.split_plan, out, build_spec)
            else:
                res = build_asset(self.train, self.val, out, build_spec)
        except Exception as exc:  # noqa: BLE001 — build is a tool boundary
            st.failures += 1
            code = getattr(exc, "code", "F-210")
            self.flow.inc("build_failures")
            self.flow.event("build_failure", round=rnd, code=code)
            if st.failures >= 3:
                st.stopped = True
                return {"status": "stop", "code": "F-060",
                        "message": "build failures exhausted", "failures": st.failures}
            return {"status": "failed", "code": code, "message": str(exc)}
        ba = float(res["metrics"]["balanced_accuracy"])
        st.builds.append({"round": rnd, "space": st.space, "asset": str(out),
                          "metrics": res["metrics"], "ba": ba})
        st.last_metrics = res["metrics"]
        if st.current_history_index is not None:
            row = st.history[st.current_history_index]
            row["val_ba"] = ba
            row["verdict"] = "pass"
        self.flow.inc("builds")
        self.flow.event("build", round=rnd, ba=ba)
        prev_best = st.best_ba
        if ba > st.best_ba + 1e-12:
            st.best, st.best_ba = out, ba
        if ba >= prev_best + float(self.config.improvement):
            st.no_improve = 0
        else:
            st.no_improve += 1
        st.verdict = None
        self._emit_agents(f"round {rnd + 1}/{self.max_builds} BA={ba:.3f}", active="coordinator",
                          ba=ba)
        stop = False
        reason = None
        if st.no_improve >= 3:
            stop, reason = True, "no improvement in 3 rounds"
            st.stopped = True
        elif len(st.builds) >= self.max_builds:
            stop, reason = True, "build rounds complete"
        return {"status": "ok", "round": rnd, "ba": ba, "best_ba": st.best_ba,
                "metrics": res["metrics"], "stop": stop, "reason": reason,
                "rounds_remaining": self.max_builds - len(st.builds)}

    def _finish(self, args: dict) -> dict:
        st = self.state
        st.finish = dict(args or {})
        if st.best is None:
            return {"status": "failed", "message": "no successful build"}
        return {"status": "done", "best_ba": st.best_ba,
                "rounds": len(st.builds), "asset_dir": str(st.best)}

    # -- finalize --------------------------------------------------
    def _finalize(self) -> dict:
        st = self.state
        config = self.config
        config.asset_out.parent.mkdir(parents=True, exist_ok=True)
        if config.asset_out.exists():
            shutil.rmtree(config.asset_out)
        shutil.copytree(st.best, config.asset_out)
        for r in st.builds:
            p = Path(r["asset"])
            if p.exists() and p != st.best:
                shutil.rmtree(p, ignore_errors=True)
        self.flow.event("done", asset=str(config.asset_out), ba=st.best_ba)
        self.flow.data["counters"]["builds"] = len(st.builds)
        for role in ("analyst", "evidence", "method"):
            session = self._sessions.get(role)
            if session is not None:
                self.runtime.close_session(session, "closed")
        self._emit_agents("done", active=None, ba=st.best_ba, done=True)
        return {"asset": str(config.asset_out), "ba": st.best_ba, "rounds": st.builds,
                "verdict": st.verdict, "audit_versions": st.audit_versions,
                "waived_findings": list(st.waived_findings)}

    # -- progress --------------------------------------------------
    def _emit_agents(self, message: str, *, active: str | None = None,
                     votes: dict | None = None, ba: float | None = None,
                     done: bool = False) -> None:
        if not self.emit:
            return
        agents = self.runtime.agents()
        if done:
            agents = {**agents, "coordinator": "done", "supervisor": "closed"}
        self.emit(phase="build" if active == "coordinator" else "analysis",
                  agent=active, agents=agents, message=message,
                  votes=votes or {}, ba=ba,
                  round=len(self.state.builds),
                  rounds_total=self.max_builds,
                  rounds_remaining=max(0, self.max_builds - len(self.state.builds)))
