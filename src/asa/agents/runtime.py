"""Per-flow agent runtime: session registry + flow-scoped lifecycle (R9/R19/R29/R30).

Design:

* an :class:`AgentRuntime` is the process-level registry keyed by ``flow_id``;
* a :class:`FlowRuntime` owns every session created for one flow.  Sessions are
  never shared between flows; handing a session to another flow raises
  ``F-322``;
* each session has its own context/transcript and its own ``AgentLoop``;
* ``stop``/``cancel``/``reset`` close *all* sessions of the flow and stop the
  loop threads; ``flow.json`` records the session states (``sessions``) and the
  usage/effort ledger (``usage``).
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..core.errors import AsaError
from ..core.flow import Flow
from .effort import EffortPolicy, UsageLedger
from .loop import AgentLoop
from .roles import prompt_for
from .session import AgentSession

ROLE_ORDER = ("supervisor", "coordinator", "analyst", "evidence", "method")
_ACTIVE_STATES = {"starting", "working", "idle", "ready"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionRecord:
    session_id: str
    flow_id: str
    role: str
    attempt: int
    transcript: str
    effort: str
    state: str = "starting"
    created_at: str = field(default_factory=_now)
    closed_at: str | None = None
    error: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "flow_id": self.flow_id,
            "role": self.role,
            "attempt": self.attempt,
            "transcript": self.transcript,
            "effort": self.effort,
            "state": self.state,
            "created_at": self.created_at,
            "closed_at": self.closed_at,
            "error": self.error,
            "metadata": self.metadata,
        }


class FlowRuntime:
    """All agent sessions of exactly one flow."""

    def __init__(self, flow: Flow, provider, tools=None, *,
                 policy: EffortPolicy | None = None,
                 max_tokens: int | None = None,
                 max_cost_usd: float | None = None,
                 max_output_tokens: int | None = None,
                 on_event=None, lifecycle=None):
        self.flow = flow
        self.flow_id = flow.flow_id
        self.provider = provider
        self.tools = tools
        self.policy = policy or EffortPolicy()
        self.max_output_tokens = max_output_tokens
        self.usage = UsageLedger(max_tokens=max_tokens, max_cost_usd=max_cost_usd)
        self.usage.on_record = lambda _ledger: self.persist()
        self.on_event = on_event
        self.lifecycle = lifecycle
        self.state = "running"
        self.cancelled = threading.Event()
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionRecord] = {}
        self._loops: dict[str, AgentLoop] = {}
        self._role_counts: dict[str, int] = {}
        self.persist()

    # -- session registry -----------------------------------------
    @property
    def sessions(self) -> dict[str, SessionRecord]:
        return dict(self._sessions)

    @property
    def loops(self) -> dict[str, AgentLoop]:
        return dict(self._loops)

    def sessions_for(self, role: str) -> list[SessionRecord]:
        return [r for r in self._sessions.values() if r.role == role]

    def open_session(self, role: str, *, escalation: int = 0, effort: str | None = None,
                     transcript: Path | None = None, metadata: dict | None = None) -> AgentSession:
        with self._lock:
            if self.state != "running" or self.cancelled.is_set():
                raise AsaError("F-321", f"flow {self.flow_id} is not running (state={self.state})")
            attempt = self._role_counts.get(role, 0) + 1
            self._role_counts[role] = attempt
            session_id = f"{self.flow_id}:{role}:{attempt}"
            path = transcript or (self.flow.dir / "sessions" / f"{role}.jsonl")
            eff = effort or self.policy.resolve(role, escalation)
            session = AgentSession(
                role, self.provider, prompt_for(role), path,
                flow_id=self.flow_id, session_id=session_id, effort=eff, usage=self.usage,
                flow=self.flow, max_output_tokens=self.max_output_tokens,
            )
            record = SessionRecord(
                session_id=session_id, flow_id=self.flow_id, role=role, attempt=attempt,
                transcript=str(path), effort=eff, state="idle", metadata=dict(metadata or {}),
            )
            self._sessions[session_id] = record
            self._loops[session_id] = AgentLoop(session, self.tools, self.tools)
            self.persist()
            return session

    def loop_for(self, session: AgentSession) -> AgentLoop:
        self._assert_owns(session)
        loop = self._loops.get(session.session_id or "")
        if loop is None:
            raise AsaError("F-322", f"session {session.session_id} is not registered in {self.flow_id}")
        return loop

    def submit(self, session: AgentSession, payload: dict, validator=None, **kwargs) -> dict:
        self._assert_owns(session)
        if self.state != "running" or self.cancelled.is_set():
            raise AsaError("F-321", f"flow {self.flow_id} is not running")
        self._set_state(session, "working")
        try:
            result = self.loop_for(session).submit(payload, validator, **kwargs)
            self._set_state(session, "idle")
            return result
        except AsaError as exc:
            if exc.code in ("F-321", "F-322"):
                self._set_state(session, "cancelled", error=exc.message)
            else:
                self._set_state(session, "failed", error=exc.message)
            try:
                self.flow.event("session_failed", session_id=session.session_id,
                                role=session.role, code=exc.code, message=exc.message)
                self.flow.save()
            except Exception:  # noqa: BLE001
                pass
            raise
        except Exception as exc:  # noqa: BLE001
            self._set_state(session, "failed", error=str(exc))
            try:
                self.flow.event("session_failed", session_id=session.session_id,
                                role=session.role, code="F-320", message=str(exc))
                self.flow.save()
            except Exception:  # noqa: BLE001
                pass
            raise

    def _assert_owns(self, session: AgentSession) -> None:
        if getattr(session, "flow_id", None) != self.flow_id:
            raise AsaError(
                "F-322",
                f"session {getattr(session, 'session_id', '?')} belongs to flow "
                f"{getattr(session, 'flow_id', None)}, not {self.flow_id}",
            )
        if session.session_id not in self._sessions:
            raise AsaError("F-322", f"unknown session for flow {self.flow_id}")

    # -- lifecycle -------------------------------------------------
    def close_session(self, session: AgentSession, state: str = "closed") -> None:
        with self._lock:
            record = self._sessions.get(session.session_id or "")
            if record is None:
                return
            loop = self._loops.pop(session.session_id or "", None)
            if loop is not None:
                loop.stop()
            record.state = state
            record.closed_at = _now()
            self.persist()

    def stop(self) -> None:
        """Stop accepting work and close every live session (flow survives)."""
        with self._lock:
            if self.state in ("stopped", "cancelled", "reset"):
                return
            self.state = "stopped"
            self._close_all("closed")
            self.flow.event("sessions_stopped", flow_id=self.flow_id)
            self.persist()

    def cancel(self, reason: str = "cancelled") -> None:
        """Flow-level cancel: stop every session/loop and mark the flow aborted."""
        with self._lock:
            self.state = "cancelled"
            self.cancelled.set()
            self._close_all("cancelled", error=reason)
            self.flow.event("flow_cancelled", reason=reason)
            # With a lifecycle guard the shutdown owner (FlowLifecycle/watchdog)
            # owns the final phase (interrupted); otherwise a direct cancel is
            # an explicit abort.
            if self.flow.data.get("phase") not in ("done", "failed", "aborted"):
                # With a lifecycle guard the final phase is ``interrupted``
                # (normal shutdown / watchdog); a direct cancel is aborted.
                self.flow.data["phase"] = ("interrupted" if self.lifecycle is not None
                                            else "aborted")
            self.persist()
            if self.on_event:
                self.on_event({"phase": "cancelled", "agents": self.agents(), "message": reason})

    def reset(self, reason: str = "reset") -> None:
        """Cancel + forget every session; disk artifacts stay untouched (R59)."""
        self.cancel(reason=reason)
        with self._lock:
            self.state = "reset"
            self.flow.event("flow_reset", reason=reason)
            self.persist()

    def _close_all(self, state: str, error: str | None = None) -> None:
        for sid, loop in list(self._loops.items()):
            loop.stop()
            rec = self._sessions.get(sid)
            if rec is not None and rec.state not in ("closed", "failed"):
                rec.state = state
                rec.closed_at = _now()
                if error:
                    rec.error = error
            self._loops.pop(sid, None)
        for rec in self._sessions.values():
            if rec.state not in ("closed", "failed", "cancelled"):
                rec.state = "cancelled"
                rec.closed_at = _now()
                rec.error = rec.error or error

    def _set_state(self, session: AgentSession, state: str, error: str | None = None) -> None:
        with self._lock:
            rec = self._sessions.get(session.session_id or "")
            if rec is None:
                return
            rec.state = state
            rec.effort = session.effort
            if error:
                rec.error = error
            if state in ("closed", "failed", "cancelled"):
                rec.closed_at = rec.closed_at or _now()
            self.persist()

    # -- persistence ----------------------------------------------
    def agents(self) -> dict:
        out = {role: "idle" for role in ROLE_ORDER}
        for rec in self._sessions.values():
            current = out.get(rec.role)
            if current in (None, "idle", "closed"):
                out[rec.role] = rec.state
        return out

    def persist(self) -> None:
        with self._lock:
            if self.lifecycle is not None:
                try:
                    self.lifecycle.heartbeat()
                except Exception:  # noqa: BLE001 - heartbeat must not break agents
                    pass
            self.flow.data["sessions"] = {sid: rec.to_dict() for sid, rec in self._sessions.items()}
            self.flow.data["agents"] = self.agents()
            self.flow.data["usage"] = self.usage.snapshot()
            try:
                self.flow.save()
            except OSError:
                # Flow persistence must never crash an agent turn.
                pass

    def to_dict(self) -> dict:
        return {
            "flow_id": self.flow_id,
            "state": self.state,
            "sessions": [r.to_dict() for r in self._sessions.values()],
            "usage": self.usage.snapshot(),
        }


class AgentRuntime:
    """Process-level registry: one :class:`FlowRuntime` per flow_id.

    The registry is the only supported way to start sessions.  Starting a new
    flow never reuses sessions from another flow.
    """

    def __init__(self, workdir: str | Path, provider, tools=None, *,
                 policy: EffortPolicy | None = None,
                 max_tokens: int | None = None,
                 max_cost_usd: float | None = None,
                 max_output_tokens: int | None = None,
                 on_event=None, lifecycle=None):
        self.workdir = Path(workdir)
        self.provider = provider
        self.tools = tools
        self.policy = policy or EffortPolicy()
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.max_output_tokens = max_output_tokens
        self.on_event = on_event
        self.lifecycle = lifecycle
        self._flows: dict[str, FlowRuntime] = {}
        self._lock = threading.RLock()

    def start_flow(self, flow_id: str | None = None, flow: Flow | None = None) -> FlowRuntime:
        with self._lock:
            if flow is None:
                flow = Flow(self.workdir / "flows", flow_id=flow_id)
            if flow.flow_id in self._flows:
                raise AsaError("F-322", f"flow already started: {flow.flow_id}")
            runtime = FlowRuntime(
                flow, self.provider, self.tools, policy=self.policy,
                max_tokens=self.max_tokens, max_cost_usd=self.max_cost_usd,
                on_event=self.on_event, lifecycle=self.lifecycle,
            )
            self._flows[flow.flow_id] = runtime
            return runtime

    def attach(self, flow: Flow) -> FlowRuntime:
        return self.start_flow(flow=flow)

    def get(self, flow_id: str) -> FlowRuntime | None:
        return self._flows.get(flow_id)

    def active(self) -> list[FlowRuntime]:
        return [r for r in self._flows.values() if r.state == "running"]

    def stop_flow(self, flow_id: str) -> None:
        runtime = self._require(flow_id)
        runtime.stop()

    def cancel_flow(self, flow_id: str, reason: str = "cancelled") -> None:
        runtime = self._require(flow_id)
        runtime.cancel(reason)

    def reset_flow(self, flow_id: str, reason: str = "reset") -> None:
        runtime = self._require(flow_id)
        runtime.reset(reason)
        with self._lock:
            self._flows.pop(flow_id, None)

    def stop_all(self) -> None:
        for runtime in list(self._flows.values()):
            if runtime.state == "running":
                runtime.stop()

    def cancel_all(self, reason: str = "cancelled") -> None:
        for runtime in list(self._flows.values()):
            if runtime.state == "running":
                runtime.cancel(reason)

    def _require(self, flow_id: str) -> FlowRuntime:
        runtime = self._flows.get(flow_id)
        if runtime is None:
            raise AsaError("F-322", f"unknown flow: {flow_id}")
        return runtime


def new_session_id(role: str) -> str:
    """Helper for ad-hoc sessions that are not bound to a flow (tests/tools)."""
    return f"{role}-{uuid.uuid4().hex[:8]}"
