"""End-to-end orchestration with independent role sessions (R2/R3/R9/R19/R83).

Topology:

```
application runtime
  └─ FlowRuntime(flow_id)                # one registry entry per flow
       ├─ Supervisor session (upstream)  # proposal -> approval -> preprocessing
       │      └─ handoff JSON -> disk
       └─ Coordinator session (analysis) # one LLM session, four tools
              ├─ Analyst session
              ├─ Evidence auditor session
              ├─ Method auditor session
              └─ build executor (deterministic, no LLM)
```

The Supervisor is *not* started by the Coordinator.  The Coordinator can only
call Analyst/Evidence/Method/build; all role sessions share the same ``flow_id``
and close together when the flow stops/cancels.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.finalize import FlowFinalizer
from ..core.coordinator_input import (assemble_from_supervisor_handoff,
                                      build_handoff, freeze_coordinator_split,
                                      record_split_frozen, save_coordinator_input,
                                      save_handoff)
from ..core.errors import AsaError
from ..core.flow import Flow
from ..core.hashing import sha256_file
from ..core.preprocess import preprocess_dataset
from ..core.readers import Dataset
from ..core.retrieval import RetrievalService
from ..tools.preprocess import PreprocessSpec
from .coordinator import CoordinatorStage
from .effort import EffortPolicy
from .knowledge_audit import OverlayAuditor
from .runtime import AgentRuntime
from .supervisor import SupervisorStage
from .toolpack import ToolPack
from .tools import AgentTools


@dataclass
class RunConfig:
    name: str
    workdir: Path
    asset_out: Path
    auto_rounds: int = 0
    improvement: float = 0.01
    max_versions: int = 4
    approve_mode: str = "auto"
    max_proposals: int = 3
    effort_mode: str = "auto"
    role_efforts: dict = field(default_factory=dict)
    max_flow_tokens: int | None = 2_000_000
    max_flow_cost_usd: float | None = 50.0
    #: Per-call completion budget (reasoning + JSON); setting-backed.
    max_output_tokens: int = 80_000
    coordinator_max_steps: int = 32
    #: User-selected split (R10/R14). ``None`` preserves the legacy manual split.
    split_choice: dict | None = None
    #: R38/R42/R60: keep the flow preprocessing bundle after a successful build
    #: (same default as the UI wizard checkbox). ``False`` cleans it via
    #: ``FlowFinalizer`` -> ``cleanup_preprocess``.
    keep_preprocess: bool = True

    @property
    def auto_approve(self) -> bool:
        return self.approve_mode != "user"


AGENT_NAMES = ("supervisor", "coordinator", "analyst", "evidence", "method")


def _agents(active: str | None = None, **overrides) -> dict:
    d = {a: "idle" for a in AGENT_NAMES}
    if active:
        d[active] = "working"
    d.update(overrides)
    return d


def _data_facts(ds) -> dict:
    """Summary handed to the Supervisor; unit semantics/dims are authoritative.

    Arrays are already-windowed trial blocks: one row is one unit, so the
    proposal must use ``unit_kind=trial`` and must not re-window them.
    """
    from ..core.records import default_unit_kind

    facts = {
        "units": len(ds.units),
        "subjects": len({u.subject for u in ds.units}),
        "classes": sorted({str(u.label) for u in ds.units if u.label is not None}),
        "sfreq": ds.sfreq,
        "source_format": ds.source_format,
        "unit_kind": default_unit_kind(ds),
        "unit_mapping": ds.unit_mapping,
        "n_channels": len(ds.channels) if ds.channels else None,
        "dims": None,
        "n_windows_per_unit": None,
        "unit_duration_s": None,
    }
    if ds.units:
        unit = ds.units[0]
        kind = unit.meta.get("unit_kind")
        if kind:
            facts["unit_kind"] = kind
        try:
            path = Path(unit.path)
            if path.suffix.lower() == ".npz":
                data = np.load(path, allow_pickle=False)
                if "X" in data:
                    X = np.asarray(data["X"])
                else:
                    X = None
                if X is not None:
                    row = unit.meta.get("row")
                    if row is not None:
                        X = X[int(row)]
                    if X.ndim == 2:
                        facts["dims"] = [int(X.shape[0]), int(X.shape[1])]
                        facts["n_windows_per_unit"] = 1
                    elif X.ndim == 3:
                        facts["dims"] = [int(X.shape[1]), int(X.shape[2])]
                        facts["n_windows_per_unit"] = int(X.shape[0])
                    if facts["dims"] and ds.sfreq:
                        facts["unit_duration_s"] = round(facts["dims"][1] / ds.sfreq, 3)
        except Exception:  # noqa: BLE001 - summary must never break the flow
            pass
        if facts["n_channels"] is None and facts["dims"]:
            facts["n_channels"] = facts["dims"][0]
    return facts


def run_pipeline(train, val, config: RunConfig, provider, approver=None, knowledge=None,
                 progress=None, tools=None, flow_id: str | None = None,
                 runtime: AgentRuntime | None = None, lifecycle=None,
                 storage=None, web=None, retrieval=None, profile=None) -> dict:
    """Run one flow: Supervisor upstream + one Coordinator analysis session.

    ``approver`` may return an ``asa.approval/v1`` dict (legacy) or the richer
    ``{"approved": bool, "question": str, "abandon": bool}`` decision.

    ``web``/``retrieval`` wire the R24/R32 budgeted retrieval service; when only
    ``knowledge`` (loaded by ``KnowledgeBase.from_dir``) and ``web`` are given the
    orchestrator builds the service itself.  Either way every new external result
    becomes an overlay draft and is audited by an Evidence Auditor session before
    it can be cited (R26).
    """
    def emit(**kw):
        if progress:
            progress(kw)

    tools = tools or AgentTools(knowledge=knowledge, web=web, retrieval=retrieval)
    if retrieval is not None and tools.retrieval is None:
        tools.retrieval = retrieval
    if tools.retrieval is None and knowledge is not None:
        # R24/R32: local search always gets a budget; web tools are only exposed
        # when a WebClient was supplied (RetrievalService.provides()).
        tools.retrieval = RetrievalService(
            knowledge=knowledge, web=web,
            overlay=getattr(knowledge, "overlay", None),
            overlay_pack="runtime", actor="analyst",
        )
    policy = EffortPolicy(config.effort_mode, config.role_efforts)
    owns_runtime = runtime is None
    agent_runtime = runtime or AgentRuntime(
        config.workdir, provider, tools, policy=policy,
        max_tokens=config.max_flow_tokens, max_cost_usd=config.max_flow_cost_usd,
        max_output_tokens=config.max_output_tokens,
        lifecycle=lifecycle,
    )
    fr = agent_runtime.start_flow(flow_id=flow_id)
    if lifecycle is not None:
        lifecycle.bind(fr.flow)
        lifecycle.attach_runtime(agent_runtime)
    flow: Flow = fr.flow
    # R38/R42: every finalizer branch (orchestrator/lifecycle/watchdog) reads
    # this flag from flow.json, so persist it before preprocessing starts.
    flow.data["keep_preprocess"] = bool(config.keep_preprocess)
    flow.save()
    tools.flow = flow
    tools.toolpack = ToolPack(flow.dir / "tools")
    # R26/R74: drafts written by the retrieval service are verified by a real
    # Evidence Auditor session; approved entries become citable immediately.
    retrieval_service = tools.retrieval
    if retrieval_service is not None and getattr(retrieval_service, "overlay", None) is not None:
        # ``OverlayAuditor`` calls ``refresh(entry)``; ``KnowledgeBase.reload``
        # takes no positional entry, so wrap it (a bare method would raise
        # TypeError and the runtime would silently keep the stale view).
        refresh = (lambda _entry: knowledge.reload()) if knowledge is not None else None
        references = getattr(knowledge, "ensure_usable", None) if knowledge is not None else None
        auditor = OverlayAuditor(
            fr, retrieval_service.overlay,
            pack_id=getattr(retrieval_service, "overlay_pack", "runtime"),
            refresh=refresh, references=references,
        )
        retrieval_service.set_verifier(auditor.verify)

    # Supervisor executes the approved preprocessing through its tool pack.
    def preprocessor(args: dict) -> dict:
        if getattr(train, "source_format", "") == "preprocessed":
            # R82: PREP is skipped for already-preprocessed input.  Reuse the
            # existing bundle if it can be located, otherwise materialise one.
            roots = set()
            for unit in list(train.units) + list(val.units):
                roots.add(Path(unit.path).parent)
                roots.add(Path(unit.path).parent.parent)
            for root in roots:
                if (root / "manifest.csv").exists() and (root / "report.json").exists():
                    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
                    return {"status": "skipped", "reason": "input already preprocessed",
                            "out_dir": str(root),
                            "manifest": str(root / "manifest.csv"),
                            "manifest_sha256": sha256_file(root / "manifest.csv"),
                            "n_units": int(report.get("n_units", len(train.units) + len(val.units))),
                            "n_errors": int(report.get("n_errors", 0)),
                            "n_windows": int(report.get("n_windows", 0))}
        spec = PreprocessSpec.from_dict(args.get("spec") or {})
        dataset = Dataset(list(train.units) + list(val.units), train.source_format, train.sfreq,
                          train.channels, train.classes, train.label_map)
        out_dir = Path(args.get("out_dir") or (flow.dir / "preprocess"))
        try:
            # R38/R42: register start/create/cleanup rows in the storage ledger;
            # without a ledger object (plain library use) records stay in flow.
            rep = preprocess_dataset(dataset, spec, out_dir, flow=flow, ledger=storage)
        except AsaError as exc:
            return {"status": "failed", "error": exc.code, "message": exc.message}
        report = rep["report"]
        if report.get("n_errors"):
            return {"status": "failed", "error": "F-060",
                    "message": "preprocessing incomplete", "n_errors": report["n_errors"],
                    "errors": report.get("errors")}
        return {
            "status": "ok",
            "out_dir": rep["out_dir"],
            "manifest": rep["manifest"],
            "manifest_sha256": rep["manifest_sha256"],
            "n_units": report["n_units"],
            "n_errors": report["n_errors"],
            "n_windows": report["n_windows"],
        }

    tools.preprocessor = preprocessor

    try:
        flow.set_phase("supervisor")
        emit(phase="supervisor", round=0, rounds_total=max(1, config.auto_rounds + 1),
             rounds_remaining=config.auto_rounds, agent="supervisor",
             agents=_agents("supervisor"), message="Supervisor proposal")
        facts = {"train": _data_facts(train), "val": _data_facts(val)}
        digest = ""
        if knowledge is not None:
            digest = knowledge.digest(" ".join(facts["train"]["classes"]) + " EEG")
        supervisor = SupervisorStage(
            fr, approver=approver, auto_approve=config.auto_approve,
            max_proposals=config.max_proposals, emit=emit,
            requirements=(profile or {}).get("requirements") or {},
        )
        handoff = supervisor.run(data_facts=facts, knowledge_digest=digest,
                                 profile=profile)

        # S0/S1 (R13/R14/R17): assemble the Coordinator input and freeze the
        # user-selected split before the analysis session starts.  The split is
        # never chosen by an agent.
        split_choice = config.split_choice or {"mode": "manual"}
        bundle = assemble_from_supervisor_handoff(
            flow=flow, handoff=handoff, train=train, val=val,
            split_choice=split_choice,
            budget={"token": config.max_flow_tokens,
                    "wall_time_s": 3600, "concurrency": 1},
            knowledge_pack_id=None,
        )
        input_meta = save_coordinator_input(bundle, flow.dir / "coordinator_input")
        frozen = freeze_coordinator_split(bundle, flow.dir / "split")
        record_split_frozen(flow, frozen, bundle)
        flow.event("coordinator_input", path=input_meta["path"], sha256=input_meta["sha256"])
        analyst_handoff = build_handoff(bundle, frozen)
        save_handoff(analyst_handoff, flow.dir / "handoff")
        flow.set_phase("analysis")
        emit(phase="analysis", round=0, rounds_total=max(1, config.auto_rounds + 1),
             rounds_remaining=config.auto_rounds, agent="coordinator",
             agents=_agents("coordinator", supervisor="closed"),
             message="Coordinator analysis")
        context = {
            "task_card": handoff["task_card"]["body"],
            "data_facts": facts,
            "preprocessing": handoff["preprocessing"],
            "knowledge_digest": digest,
            "flow_id": flow.flow_id,
            "coordinator_input": bundle,
            "split": analyst_handoff.get("split"),
            "analyst_handoff": analyst_handoff,
        }
        pp = PreprocessSpec.from_dict(handoff["preprocessing"]["spec"])
        combined = Dataset(list(train.units) + list(val.units), train.source_format,
                           train.sfreq, train.channels, train.classes, train.label_map,
                           getattr(train, "unit_mapping", None))
        coordinator = CoordinatorStage(
            fr, config, train, val, pp, context, emit=emit,
            split_plan=frozen["path"], dataset=combined, analyst_handoff=analyst_handoff,
        )
        result = coordinator.run(handoff)
        flow.set_phase("done")
        fr.stop()  # close any still-open sessions; flow stays done
        if lifecycle is not None:
            lifecycle.heartbeat()
        if storage is not None:
            # R96: the Flow Finalizer is the single terminal cleanup path.
            try:
                FlowFinalizer(storage, flow.flow_id, actor="orchestrator").finalize(
                    "done", keep_preprocess=config.keep_preprocess)
            except AsaError:
                pass
        emit(phase="done", round=max(0, len(result["rounds"]) - 1),
             rounds_total=max(1, config.auto_rounds + 1), rounds_remaining=0,
             ba=result["ba"], agent=None,
             agents={"coordinator": "done", "supervisor": "closed",
                     "analyst": "closed", "evidence": "closed", "method": "closed"},
             message="done")
        return {
            "asset": result["asset"],
            "ba": result["ba"],
            "rounds": result["rounds"],
            "flow": flow.flow_id,
            "usage": fr.usage.snapshot(),
            "sessions": {sid: rec.to_dict() for sid, rec in fr.sessions.items()},
            "handoff": handoff,
            "retrieval": (retrieval_service.status()
                          if retrieval_service is not None else None),
        }
    except AsaError as exc:
        if flow.data.get("phase") not in ("done", "failed", "aborted", "interrupted"):
            flow.data["phase"] = "failed"
            flow.event("failed", code=exc.code, message=exc.message)
            try:
                flow.save()
            except OSError:
                pass
        fr.stop()
        if storage is not None and flow.data.get("phase") != "interrupted":
            try:
                FlowFinalizer(storage, flow.flow_id, actor="orchestrator").finalize(
                    "failed", reason=exc.message, keep_preprocess=False)
            except AsaError:
                pass
        raise
    except Exception:
        if flow.data.get("phase") not in ("done", "failed", "aborted", "interrupted"):
            flow.data["phase"] = "failed"
            try:
                flow.save()
            except OSError:
                pass
        fr.stop()
        if storage is not None and flow.data.get("phase") != "interrupted":
            try:
                FlowFinalizer(storage, flow.flow_id, actor="orchestrator").finalize(
                    "failed", reason="unhandled exception", keep_preprocess=False)
            except AsaError:
                pass
        raise
    finally:
        if owns_runtime:
            agent_runtime.stop_all()
