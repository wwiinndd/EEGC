"""Tool schemas, permissions, and execution for agent loops (R32/R83/R97).

Role permissions are intentionally explicit:

* Supervisor: knowledge/web + ``run_preprocessing``/``request_new_tool``;
* Coordinator: only ``run_analyst`` / ``audit_space`` / ``run_build`` / ``finish``.
  It can never invoke the Supervisor (no such tool exists, and direct calls are
  rejected by :meth:`AgentTools.execute`);
* Analyst/Evidence: knowledge + web; Method: local knowledge only;
* build is a deterministic tool invoked by the Coordinator, never an LLM role.

R97: every call has a timeout (knowledge 5s, search/fetch 30s); transient tool
errors are retried with the *same name+args* at most twice; permission/unknown/
budget errors are fatal immediately.  Fatal results are raised by the session so
the current turn/flow aborts instead of producing a half-baked result.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from ..core.errors import AsaError

#: R97.2 built-in tool timeouts (seconds).
TOOL_TIMEOUTS = {
    "knowledge_search": 5.0,
    "knowledge_get": 5.0,
    "knowledge_list": 5.0,
    "web_search": 30.0,
    "web_fetch": 30.0,
    "run_preprocessing": 300.0,
    "request_new_tool": 30.0,
    # Coordinator subagent tools run several provider calls; give them room.
    "run_analyst": 900.0,
    "audit_space": 900.0,
    "run_build": 900.0,
    "finish": 30.0,
}
DEFAULT_TOOL_TIMEOUT = 60.0
TOOL_RETRY_LIMIT = 2


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


KNOWLEDGE_SEARCH = _fn("knowledge_search", "Search curated evidence/rules by keywords.",
                       {"query": {"type": "string"}, "top_k": {"type": "integer"}}, ["query"])
KNOWLEDGE_GET = _fn("knowledge_get", "Get one knowledge entry by id.",
                    {"id": {"type": "string"}}, ["id"])
KNOWLEDGE_LIST = _fn("knowledge_list", "List knowledge entries.", {"kind": {"type": "string"}}, [])
WEB_SEARCH = _fn("web_search", "Search the web (DeepSeek Search API).",
                 {"query": {"type": "string"}, "count": {"type": "integer"}}, ["query"])
WEB_FETCH = _fn("web_fetch", "Fetch a web page (DeepSeek Fetch API).",
                {"url": {"type": "string"}}, ["url"])

RUN_PREPROCESSING = _fn(
    "run_preprocessing",
    "Execute the approved preprocessing spec with the tool pack; returns success/failure.",
    {"spec": {"type": "object", "properties": {
        "bandpass": {"type": ["array", "null"], "items": {"type": "number"},
                     "minItems": 2, "maxItems": 2},
        "notch": {"type": ["number", "null"]},
        "resample_hz": {"type": ["number", "null"]},
        "window_s": {"type": ["number", "null"]},
        "step_s": {"type": ["number", "null"]},
        "channels": {"type": ["array", "null"], "items": {"type": "string"}},
        "derive": {"type": ["array", "null"],
                   "items": {"type": "array", "items": {"type": "string"}}},
        "unit_mapping": {"type": ["object", "null"]},
     }}, "out_dir": {"type": "string"}}, [])
REQUEST_NEW_TOOL = _fn(
    "request_new_tool",
    "Author a missing tool (declarative request or an authored tools/<id>/ package), "
    "audit it, register it, then retry.",
    {"name": {"type": "string"}, "reason": {"type": "string"}, "spec": {"type": "object"},
     "package_dir": {"type": "string"}}, ["name"])

RUN_ANALYST = _fn(
    "run_analyst",
    "Wake the Analyst session to design/revise/optimize the candidate space.",
    {"instruction": {"type": "string"}, "focus": {"type": "string"}}, [])
AUDIT_SPACE = _fn(
    "audit_space",
    "Run the Evidence and Method auditors (fixed high effort) on the current space.",
    {"note": {"type": "string"}}, [])
RUN_BUILD = _fn(
    "run_build",
    "Build the current audited candidate space (deterministic build executor).",
    {"note": {"type": "string"}}, [])
FINISH = _fn(
    "finish",
    "Finish the analysis phase; the flow result is assembled from recorded state.",
    {"status": {"type": "string"}, "reason": {"type": "string"}}, [])

#: Coordinator-only tools; never contains a Supervisor tool.
COORDINATOR_TOOLS = [RUN_ANALYST, AUDIT_SPACE, RUN_BUILD, FINISH]
_SUBAGENT_TOOL_NAMES = frozenset(t["function"]["name"] for t in COORDINATOR_TOOLS)

ROLE_TOOLS = {
    "supervisor": [KNOWLEDGE_SEARCH, KNOWLEDGE_GET, KNOWLEDGE_LIST, WEB_SEARCH, WEB_FETCH,
                   RUN_PREPROCESSING, REQUEST_NEW_TOOL],
    "analyst": [KNOWLEDGE_SEARCH, KNOWLEDGE_GET, KNOWLEDGE_LIST, WEB_SEARCH, WEB_FETCH],
    "evidence": [KNOWLEDGE_SEARCH, KNOWLEDGE_GET, KNOWLEDGE_LIST, WEB_SEARCH, WEB_FETCH],
    # R26/R32: the knowledge-entry Evidence Auditor can check a citation source
    # (web budget 3) but never designs/audits the candidate space.
    "knowledge_auditor": [KNOWLEDGE_SEARCH, KNOWLEDGE_GET, KNOWLEDGE_LIST,
                          WEB_SEARCH, WEB_FETCH],
    "method": [KNOWLEDGE_SEARCH, KNOWLEDGE_GET, KNOWLEDGE_LIST],
    "coordinator": list(COORDINATOR_TOOLS),
    "build": [],
}

FATAL_CODES = frozenset({"F-320", "F-321", "F-322", "F-001", "F-080"})


class AgentTools:
    def __init__(self, knowledge=None, web=None, *, subagents: dict | None = None,
                 preprocessor=None, toolpack=None, flow=None, retrieval=None,
                 timeouts: dict | None = None, retry_limit: int = TOOL_RETRY_LIMIT,
                 custom_tools: dict | None = None, data_root=None):
        self.knowledge = knowledge
        self.web = web
        #: Optional budgeted retrieval service (core.retrieval.RetrievalService).
        self.retrieval = retrieval
        #: Coordinator subagent dispatch: name -> callable(args) -> dict
        self.subagents = dict(subagents or {})
        #: Supervisor preprocessing executor: callable(args) -> dict
        self.preprocessor = preprocessor
        self.toolpack = toolpack
        self.flow = flow
        self.timeouts = {**TOOL_TIMEOUTS, **(timeouts or {})}
        self.retry_limit = max(0, int(retry_limit))
        #: name -> sandbox.SandboxTool or callable(args)->dict
        self.custom_tools = dict(custom_tools or {})
        self.data_root = data_root
        #: Roles whose external search budget is exhausted; further web calls
        #: are returned as a non-fatal stop signal so the agent can answer with
        #: local evidence instead of aborting the whole audit session.
        self._web_budget_exhausted: set[str] = set()

    def definitions(self, role: str) -> list[dict]:
        defs = list(ROLE_TOOLS.get(role, []))

        def _provided(name: str, native) -> bool:
            if native is not None:
                return True
            if self.retrieval is None:
                return False
            if hasattr(self.retrieval, "provides"):
                return bool(self.retrieval.provides(name))
            return bool(getattr(self.retrieval, "handles", lambda _n: False)(name))

        if self.knowledge is None:
            defs = [d for d in defs
                    if not d["function"]["name"].startswith("knowledge_")
                    or _provided(d["function"]["name"], None)]
        if self.web is None:
            defs = [d for d in defs
                    if not d["function"]["name"].startswith("web_")
                    or _provided(d["function"]["name"], None)]
        return defs

    # -- public entry ----------------------------------------------
    def execute(self, role: str, name: str, args: dict) -> dict:
        allowed = {d["function"]["name"] for d in self.definitions(role)} | set(self.custom_tools)
        if name in ("web_search", "web_fetch") and role in self._web_budget_exhausted:
            return {"error": "F-040", "fatal": False, "retryable": False,
                    "budget_exhausted": True, "attempts": 0,
                    "message": "web budget exhausted; do not call web tools again; "
                               "finish using local knowledge/evidence only"}
        if name not in allowed:
            result = {"error": "forbidden" if role == "coordinator" else "not_permitted",
                      "message": (f"coordinator cannot invoke supervisor"
                                  if role == "coordinator" and "supervisor" in name
                                  else f"tool not permitted for role {role}: {name}"),
                      "fatal": True, "retryable": False, "attempts": 0}
            self._log_failure(role, name, result)
            return result
        last = None
        for attempt in range(self.retry_limit + 1):
            try:
                result = self._dispatch_with_timeout(role, name, args or {})
                result = dict(result) if isinstance(result, dict) else {"result": result}
            except AsaError as exc:
                detail = exc.detail or {}
                if role == "knowledge_auditor" and (
                        "budget" in str(exc.message).lower()
                        or detail.get("limit") is not None):
                    # A knowledge-entry audit can finish from local evidence;
                    # external budget exhaustion must not abort the overlay.
                    self._web_budget_exhausted.add(role)
                    result = {"error": "F-040", "fatal": False, "retryable": False,
                              "budget_exhausted": True,
                              "message": (f"{exc.message}; stop external searching and "
                                          "return the verdict from local knowledge only")}
                elif (exc.code in ("F-320", "F-321", "F-322")
                        and detail.get("reason") != "TOOL_TIMEOUT"):
                    # Cancellation/budget/provider errors are flow-fatal right away.
                    self._log_failure(role, name, {"error": exc.code,
                                                   "message": exc.message, "fatal": True})
                    raise
                else:
                    result = self._error_result(name, exc)
            except Exception as exc:  # noqa: BLE001 - tool failures are data, not crashes
                # R97.3: any other tool failure is retryable (up to the shared
                # limit) and becomes fatal when the retries are exhausted.
                result = {"error": "tool_failed", "message": f"{type(exc).__name__}: {exc}",
                          "retryable": True, "fatal": False}
            result["attempts"] = attempt + 1
            if not result.get("error"):
                self._audit_overlay_drafts(role, result)
                return result
            result.setdefault("fatal", False)
            result.setdefault("retryable", False)
            last = result
            if result.get("fatal") or not result.get("retryable") or attempt >= self.retry_limit:
                break
            self._log_failure(role, name, {**result, "retrying": True})
        assert last is not None
        self._log_failure(role, name, last)
        if last.get("retryable"):
            last["fatal"] = True
        return last

    # -- dispatch --------------------------------------------------
    def _audit_overlay_drafts(self, role: str, result: dict) -> None:
        """R26: hand new overlay drafts to the Evidence Auditor after dispatch.

        The audit call is intentionally *outside* ``_dispatch_with_timeout`` so a
        nested LLM session never counts against the 30s retrieval tool timeout.
        The knowledge auditor's own retrieval must not recursively audit itself;
        its drafts stay queued for the next role.  Audit failures degrade to a
        non-citable draft (still ``pending_review``) instead of failing the tool.
        """
        if self.retrieval is None or role == "knowledge_auditor":
            return
        audit = getattr(self.retrieval, "audit_pending", None)
        if not callable(audit):
            return
        try:
            audited = audit()
        except Exception as exc:  # noqa: BLE001 - audit failure must not fake a pass
            result["overlay_audit_error"] = f"{type(exc).__name__}: {exc}"
            if self.flow is not None:
                try:
                    self.flow.event("overlay_audit_failed", role=role, error=str(exc))
                except Exception:  # noqa: BLE001
                    pass
            return
        if not audited:
            return
        result["overlay_audit"] = [{"id": e.get("id"), "status": e.get("status"),
                                    "reject_reason": e.get("reject_reason")}
                                   for e in audited]
        if self.flow is not None:
            try:
                self.flow.event("overlay_audit", role=role,
                                entries=result["overlay_audit"])
            except Exception:  # noqa: BLE001
                pass

    def _dispatch_with_timeout(self, role: str, name: str, args: dict) -> dict:
        if name in self.custom_tools:
            return self._run_custom(name, args)
        timeout = float(self.timeouts.get(name, DEFAULT_TOOL_TIMEOUT))
        if timeout <= 0:
            return self._dispatch(role, name, args)
        executor = ThreadPoolExecutor(max_workers=1)
        fut = executor.submit(self._dispatch, role, name, args)
        try:
            return fut.result(timeout=timeout)
        except FutureTimeout:
            raise AsaError("F-320", f"tool {name} timed out after {timeout:g}s",
                           {"reason": "TOOL_TIMEOUT", "retryable": True,
                            "timeout_s": timeout})
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _dispatch(self, role: str, name: str, args: dict) -> dict:
        if name in _SUBAGENT_TOOL_NAMES:
            handler = self.subagents.get(name)
            if handler is None:
                return {"error": "unavailable", "fatal": True,
                        "message": f"{name} is not wired in this runtime"}
            return handler(args or {})
        if (self.retrieval is not None and hasattr(self.retrieval, "handles")
                and self.retrieval.handles(name)):
            return self.retrieval.execute_tool(role, name, args or {})
        if name == "run_preprocessing":
            if self.preprocessor is None:
                return {"error": "unavailable", "fatal": True,
                        "message": "no preprocessing executor"}
            return self.preprocessor(args or {})
        if name == "request_new_tool":
            if self.toolpack is None:
                return {"error": "unavailable", "fatal": True, "message": "no tool pack"}
            package_dir = args.get("package_dir")
            if package_dir and hasattr(self.toolpack, "submit"):
                # R72: authored package -> Method Auditor (max 3 rounds) ->
                # register only on pass; a reject is returned as findings and
                # nothing is registered.
                result = self.toolpack.submit(str(package_dir), data_root=self.data_root)
                if self.flow is not None:
                    self.flow.event(
                        "tool_registered" if result.get("registered") else "tool_rejected",
                        tool=result.get("tool") or args.get("name"),
                        version=result.get("version"), rounds=result.get("rounds"),
                        findings=len(result.get("findings") or []))
                return result
            result = self.toolpack.request(args.get("name", ""), args.get("reason", ""),
                                           args.get("spec"))
            if self.flow is not None:
                self.flow.event("tool_created", tool=args.get("name"), reason=args.get("reason"))
            return result
        if name == "knowledge_search":
            if self.knowledge is None:
                return {"error": "knowledge_unavailable", "fatal": True,
                        "message": "knowledge base unavailable"}
            hits = self.knowledge.search(args.get("query", ""), top_k=int(args.get("top_k", 8)))
            return {"results": [_brief(e) for e in hits]}
        if name == "knowledge_get":
            if self.knowledge is None:
                return {"error": "knowledge_unavailable", "fatal": True,
                        "message": "knowledge base unavailable"}
            return self.knowledge.get(args.get("id", ""))
        if name == "knowledge_list":
            if self.knowledge is None:
                return {"error": "knowledge_unavailable", "fatal": True,
                        "message": "knowledge base unavailable"}
            return {"results": [_brief(e) for e in self.knowledge.list(kind=args.get("kind"))]}
        if name == "web_search":
            if self.web is None:
                return {"error": "web_unavailable", "fatal": True,
                        "message": "web search unavailable"}
            query = str(args.get("query") or "").strip()
            if not query:
                # Model tool-call slips must be correctable, not flow-fatal.
                return {"error": "invalid_arguments", "fatal": False, "retryable": False,
                        "message": "web_search requires a non-empty query"}
            return {"results": self.web.search(query, int(args.get("count", 5)))}
        if name == "web_fetch":
            if self.web is None:
                return {"error": "web_unavailable", "fatal": True,
                        "message": "web fetch unavailable"}
            url = str(args.get("url") or "").strip()
            if not url or not url.lower().startswith(("http://", "https://")):
                return {"error": "invalid_arguments", "fatal": False, "retryable": False,
                        "message": "web_fetch requires an http(s) URL"}
            return self.web.fetch(url)
        return {"error": "unknown_tool", "fatal": True, "message": f"unknown tool: {name}"}

    def _run_custom(self, name: str, args: dict) -> dict:
        tool = self.custom_tools[name]
        try:
            if hasattr(tool, "run"):
                result = tool.run(args)
            else:
                result = tool(args)
            if isinstance(result, dict) and result.get("timeout"):
                return {"error": "tool_timeout", "fatal": False, "retryable": True,
                        "message": f"{name} timed out"}
            return result if isinstance(result, dict) else {"result": result}
        except AsaError as exc:
            return self._error_result(name, exc)
        except Exception as exc:  # noqa: BLE001
            return {"error": "tool_failed", "message": str(exc), "fatal": False,
                    "retryable": True}

    @staticmethod
    def _error_result(name: str, exc: AsaError) -> dict:
        detail = exc.detail or {}
        retryable = bool(detail.get("retryable"))
        fatal = bool(detail.get("fatal"))
        message = exc.message
        if "budget" in message.lower() or detail.get("limit") is not None:
            fatal, retryable = True, False
        elif exc.code in FATAL_CODES:
            fatal = True
            retryable = False
        # R97.2/R97.3: a timeout is a retryable tool error (up to the shared
        # retry limit) and becomes fatal only after the retries are exhausted.
        if exc.code == "F-041":
            # HTTP client errors (404/410/...) are not worth retrying: let the
            # agent see the error and pick another citation instead of aborting
            # the whole audit session (F-320).
            if detail.get("retryable") is not None:
                retryable = bool(detail["retryable"])
            else:
                retryable = True
            fatal = False
        elif detail.get("reason") == "TOOL_TIMEOUT":
            retryable = True
            fatal = False
        return {"error": exc.code, "message": message,
                "retryable": retryable, "fatal": fatal, "detail": detail}

    def _log_failure(self, role: str, name: str, result: dict) -> None:
        if self.flow is None:
            return
        try:
            self.flow.event("tool_failure", role=role, tool=name,
                            code=result.get("error"), message=result.get("message"),
                            retryable=bool(result.get("retryable")),
                            fatal=bool(result.get("fatal")),
                            attempts=result.get("attempts"))
        except Exception:  # noqa: BLE001
            pass


def _brief(entry: dict) -> dict:
    return {
        "id": entry.get("id"),
        "kind": entry.get("_kind"),
        "citation": entry.get("citation"),
        "statement": entry.get("statement"),
        "grade": entry.get("evidence_grade"),
        "pack": entry.get("_pack"),
    }


def tool_names(role: str) -> list[str]:
    return [d["function"]["name"] for d in ROLE_TOOLS.get(role, [])]
