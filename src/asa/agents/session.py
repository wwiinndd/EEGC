"""Per-role agent sessions: one independent context + transcript per role (R83/R97/R98).

A session never carries chat history across roles or flows.  The only inputs are
the system prompt and the handoff JSON payload; transcripts are append-only audit
files under ``runs/<flow>/sessions/<role>.jsonl`` and are never re-injected.

R97/R98 additions:

* provider calls use the injected retry policy; exhausted/4xx failures log a
  transcript + flow event and raise ``F-320``;
* payload/messages are budgeted against the provider/model context window and
  structurally compressed at ~90% (trace only, no human warning);
* one aggressive compression retry on provider ``context_length_exceeded``;
* tool calls are capped (12) and fatal/retryable tool results abort the turn.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from ..core.errors import AsaError
from ..llm.provider import DEFAULT_CONTEXT_WINDOW
from .context import ContextBudget, payload_sha256

TOOL_RESULT_CHARS = 8000


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


DEFAULT_MAX_OUTPUT_TOKENS = 80_000


def _output_budget(effort: str | None, cap: int | None = None) -> int:
    """Per-call completion budget (reasoning + JSON).

    Base values are the old budgets ×10; ``cap`` is the user setting
    (``agent_max_output_tokens``, default 80k).  Provider/model limits still
    apply: a too-large ``max_tokens`` may be rejected by the API.
    """
    ceiling = int(cap or 0)
    if ceiling > 0:
        return max(1, ceiling)
    return {"off": 2_000, "low": 3_000, "standard": 5_000, "high": 8_000}.get(
        effort or "standard", 5_000) * 10


def _call_provider(provider, method: str, *args, effort: str | None = None, **kwargs):
    """Call a provider method, tolerating providers without the effort kwarg."""
    fn = getattr(provider, method)
    if effort is not None:
        try:
            return fn(*args, effort=effort, **kwargs)
        except TypeError:
            # Legacy/fake providers do not accept ``effort``.
            pass
    return fn(*args, **kwargs)


def _is_context_error(exc: Exception) -> bool:
    return (isinstance(exc, AsaError)
            and (exc.detail or {}).get("reason") == "CONTEXT_LENGTH_EXCEEDED")


class AgentSession:
    def __init__(self, role: str, provider, system_prompt: str, transcript_path: Path, *,
                 flow_id: str | None = None, session_id: str | None = None,
                 effort: str = "standard", usage=None, flow=None,
                 context_window: int | None = None, max_tool_calls: int = 12,
                 max_output_tokens: int | None = None):
        self.role = role
        self.provider = provider
        self.system_prompt = system_prompt
        self.transcript_path = Path(transcript_path)
        self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        self.flow_id = flow_id
        self.session_id = session_id or f"{flow_id or 'adhoc'}:{role}"
        self.effort = effort
        self.max_output_tokens = int(max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS)
        self.usage = usage
        self.flow = flow
        self.round = 0
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.context_window = int(context_window or getattr(provider, "context_window", 0)
                                  or DEFAULT_CONTEXT_WINDOW)
        self.last_context_report: dict | None = None

    # -- audit log -------------------------------------------------
    def log(self, kind: str, payload) -> None:
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "flow_id": self.flow_id,
            "session_id": self.session_id,
            "role": self.role,
            "kind": kind,
            "payload": payload,
        }
        with self.transcript_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _log = log

    def _flow_event(self, kind: str, **payload) -> None:
        if self.flow is None:
            return
        try:
            self.flow.event(kind, **payload)
        except Exception:  # noqa: BLE001
            pass

    def _record_usage(self, resp=None) -> None:
        if self.usage is None:
            return
        usage = getattr(self.provider, "last_usage", None)
        if usage is None and isinstance(resp, dict):
            usage = resp.get("usage")
        usage = usage or {}
        rec = self.usage.record(self.role, self.effort, usage, session_id=self.session_id)
        self.log("usage", rec.to_dict())

    def _fail(self, exc: Exception, kind: str = "agent_failure") -> None:
        code = getattr(exc, "code", "F-320")
        message = getattr(exc, "message", str(exc))
        detail = getattr(exc, "detail", {}) or {}
        self.log("failure", {"kind": kind, "code": code, "message": message, "detail": detail})
        self._flow_event(kind, role=self.role, session_id=self.session_id,
                         code=code, message=message)
        if isinstance(exc, AsaError):
            raise exc
        raise AsaError(code, message, detail) from exc

    # -- context ---------------------------------------------------
    def _budget(self) -> ContextBudget:
        return ContextBudget(window=self.context_window, max_tool_calls=self.max_tool_calls)

    def _prepare(self, payload, messages, *, aggressive=False):
        budget = self._budget()
        p, m, report = budget.fit(payload, messages, aggressive=aggressive)
        self.last_context_report = report
        self.log("context_report", report)
        if report.get("overflow"):
            self._fail(AsaError("F-320", "context window exceeded after compression",
                                {"reason": "CONTEXT_OVERFLOW", **report}), "context_failure")
        return p, m

    # -- calls -----------------------------------------------------
    def ask_loop(self, payload: dict, tools: list[dict], executor, validator=None,
                 max_tokens: int | None = None, max_steps: int = 6, effort: str | None = None) -> dict:
        if effort:
            self.effort = effort
        if not max_tokens:
            max_tokens = _output_budget(self.effort, self.max_output_tokens)
        self.log("input", payload)
        sent_payload, messages = self._prepare(
            payload,
            [{"role": "system", "content": self.system_prompt}],
        )
        messages.insert(1, {"role": "user", "content": json.dumps(sent_payload, ensure_ascii=False)})
        self.log("payload_sent", {"sha256": payload_sha256(sent_payload),
                                  "context": self.last_context_report})
        tool_calls = 0
        context_retried = False
        for step in range(max_steps):
            try:
                resp = _call_provider(self.provider, "complete_with_tools", messages, tools,
                                      max_tokens=max_tokens, effort=self.effort,
                                      temperature=0.0)
            except AsaError as exc:
                if _is_context_error(exc) and not context_retried:
                    context_retried = True
                    sent_payload, messages = self._prepare(
                        sent_payload, messages, aggressive=True)
                    self.log("context_retry", {"reason": "CONTEXT_LENGTH_EXCEEDED",
                                               "sent_sha256": payload_sha256(sent_payload)})
                    try:
                        resp = _call_provider(self.provider, "complete_with_tools", messages,
                                              tools, max_tokens=max_tokens,
                                              effort=self.effort, temperature=0.0)
                    except Exception as exc2:  # noqa: BLE001
                        self._fail(exc2, "provider_failure")
                        raise
                else:
                    self._fail(exc, "provider_failure")
                    raise
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, "provider_failure")
                raise
            self._record_usage(resp)
            self.round += 1
            self.log("step", {"step": step, "effort": self.effort,
                              "content": resp.get("content"),
                              "tool_calls": resp.get("tool_calls")})
            calls = resp.get("tool_calls") or []
            if not calls:
                raw = resp.get("content") or ""
                try:
                    obj = _extract_json(raw)
                    if validator:
                        validator(obj)
                    return obj
                except Exception as exc:  # noqa: BLE001
                    repair = ("Your previous output was invalid JSON or failed validation: "
                              f"{exc}. Return ONLY the corrected JSON object.")
                    try:
                        # R97.3: exactly one repair attempt.
                        raw2 = _call_provider(
                            self.provider, "complete", self.system_prompt,
                            json.dumps(sent_payload, ensure_ascii=False) + "\n\n" + repair,
                            max_tokens=max_tokens, effort=self.effort, temperature=0.0)
                        self._record_usage()
                        self.log("raw_repair", raw2)
                        obj = _extract_json(raw2)
                        if validator:
                            validator(obj)
                        return obj
                    except Exception as exc2:  # noqa: BLE001
                        self._fail(AsaError("F-040", f"agent output invalid after repair: {exc2}",
                                            {"reason": "INVALID_JSON"}), "agent_output_failure")
            messages.append({
                "role": "assistant", "content": resp.get("content") or "",
                "tool_calls": [
                    {"id": c["id"] or f"call_{step}_{i}", "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
                    for i, c in enumerate(calls)
                ],
            })
            for i, c in enumerate(calls):
                call_id = c["id"] or f"call_{step}_{i}"
                tool_calls += 1
                if tool_calls > self.max_tool_calls:
                    self._fail(AsaError(
                        "F-320", f"tool call limit exceeded ({self.max_tool_calls})",
                        {"reason": "TOOL_CALL_LIMIT", "limit": self.max_tool_calls}),
                        "tool_limit")
                try:
                    result = self._execute_tool(executor, c["name"], c.get("arguments") or {})
                except AsaError as exc:
                    self._fail(exc, "tool_failure")
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": self._cap_tool_result(c["name"], result)})
            sent_payload, messages = self._prepare(sent_payload, messages)
        self._fail(AsaError("F-040", f"agent loop exceeded {max_steps} steps",
                            {"reason": "LOOP_LIMIT"}), "agent_loop_failure")
        return {}

    def _execute_tool(self, executor, name: str, args: dict) -> dict:
        result = executor.execute(self.role, name, args)
        if not isinstance(result, dict):
            result = {"result": result}
        attempts = 0
        while (result.get("error") and result.get("retryable")
               and not result.get("fatal") and attempts < 2):
            attempts += 1
            self.log("tool_retry", {"name": name, "attempt": attempts, "result": result})
            result = executor.execute(self.role, name, args)
            if not isinstance(result, dict):
                result = {"result": result}
        if result.get("error"):
            self.log("tool_error", {"name": name, "result": result})
            self._flow_event("tool_error", role=self.role, tool=name,
                             code=result.get("error"), message=result.get("message"),
                             fatal=bool(result.get("fatal")), attempts=result.get("attempts"))
            if result.get("fatal") or result.get("retryable"):
                raise AsaError("F-320", f"tool {name} failed: {result.get('message') or result}",
                               {"reason": "TOOL_FATAL", "tool": name,
                                "tool_error": result.get("error"),
                                "attempts": result.get("attempts")})
        self.log("tool_result", {"name": name, "result": result})
        return result

    @staticmethod
    def _cap_tool_result(name: str, result: dict) -> str:
        if name.startswith("knowledge") and isinstance(result.get("results"), list):
            rows = []
            for row in result["results"][:5]:
                encoded = json.dumps(row, ensure_ascii=False, sort_keys=True)
                if len(encoded) > 1000:
                    row = {"id": (row or {}).get("id") if isinstance(row, dict) else None,
                           "summary": encoded[:1000] + "…"}
                rows.append(row)
            result = {**result, "results": rows}
        elif name == "web_fetch" and isinstance(result, dict):
            content = result.get("content")
            if isinstance(content, str) and len(content) > 8000:
                result = {**result, "content": content[:8000] + "…"}
        raw = json.dumps(result, ensure_ascii=False)
        if len(raw) > TOOL_RESULT_CHARS and name == "web_fetch":
            overhead = len(json.dumps({**result, "content": ""}, ensure_ascii=False))
            keep = max(100, TOOL_RESULT_CHARS - overhead - 2)
            content = str(result.get("content") or "")
            result = {**result, "content": content[:keep] + "…"}
            raw = json.dumps(result, ensure_ascii=False)
        if len(raw) > TOOL_RESULT_CHARS:
            raw = json.dumps({"_truncated": True, "preview": raw[:TOOL_RESULT_CHARS] + "…"},
                             ensure_ascii=False)
        return raw

    def ask(self, payload: dict, validator=None, max_tokens: int | None = None,
            effort: str | None = None) -> dict:
        if effort:
            self.effort = effort
        if not max_tokens:
            max_tokens = _output_budget(self.effort, self.max_output_tokens)
        self.log("input", payload)
        sent_payload, _ = self._prepare(payload, [])
        user = json.dumps(sent_payload, ensure_ascii=False)
        self.log("payload_sent", {"sha256": payload_sha256(sent_payload),
                                  "context": self.last_context_report})
        context_retried = False
        while True:
            try:
                raw = _call_provider(self.provider, "complete", self.system_prompt, user,
                                     max_tokens=max_tokens, effort=self.effort,
                                     temperature=0.0)
                break
            except AsaError as exc:
                if _is_context_error(exc) and not context_retried:
                    context_retried = True
                    sent_payload, _ = self._prepare(sent_payload, [], aggressive=True)
                    user = json.dumps(sent_payload, ensure_ascii=False)
                    self.log("context_retry", {"reason": "CONTEXT_LENGTH_EXCEEDED",
                                               "sent_sha256": payload_sha256(sent_payload)})
                    continue
                self._fail(exc, "provider_failure")
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, "provider_failure")
        self._record_usage()
        self.round += 1
        self.log("raw", raw)
        try:
            obj = _extract_json(raw)
            if validator:
                validator(obj)
            return obj
        except Exception as exc:  # noqa: BLE001
            repair = (
                "Your previous output was invalid JSON or failed validation: "
                f"{exc}. Return ONLY the corrected JSON object."
            )
            try:
                raw = _call_provider(self.provider, "complete", self.system_prompt,
                                     user + "\n\n" + repair, max_tokens=max_tokens,
                                     effort=self.effort, temperature=0.0)
                self._record_usage()
                self.log("raw_repair", raw)
                obj = _extract_json(raw)
                if validator:
                    validator(obj)
                return obj
            except Exception as exc2:  # noqa: BLE001
                self._fail(AsaError("F-040", f"agent output invalid after repair: {exc2}",
                                    {"reason": "INVALID_JSON"}), "agent_output_failure")
                raise
