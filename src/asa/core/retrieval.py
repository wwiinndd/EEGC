"""Per-role, per-space-version search budgets and budgeted retrieval (R24/R27/R31/R32).

Budget defaults (each space version has its own counters, reset on revision)::

    local (knowledge_search) 8
    web   (web_search)       3
    fetch (web_fetch)       10

Exhausting a budget raises ``F-040 KNOWLEDGE_INSUFFICIENT``; the UI should surface
that as "检索预算用尽，请补充知识或调整设计".
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import AsaError
from .overlay import atomic_write_text, now_iso, sha256_bytes

LIMITS = {"local": 8, "web": 3, "fetch": 10}
RETRIEVAL_TOOL_KINDS = {"knowledge_search": "local", "web_search": "web", "web_fetch": "fetch"}


class SearchBudget:
    def __init__(self, role: str = "analyst", space_version: int = 1,
                 limits: dict | None = None):
        self.role = role
        self.space_version = int(space_version)
        self.limits = {**LIMITS, **(limits or {})}
        self.counters = {kind: 0 for kind in self.limits}
        self.events: list[dict] = []

    # ---- accounting ----------------------------------------------------
    def begin_space(self, space_version: int) -> "SearchBudget":
        """A new space version resets this role's budget (R32)."""
        self.space_version = int(space_version)
        self.counters = {kind: 0 for kind in self.limits}
        self.events.append({"ts": now_iso(), "role": self.role, "kind": "reset",
                            "space_version": self.space_version})
        return self

    def used(self, kind: str) -> int:
        return int(self.counters.get(kind, 0))

    def remaining(self, kind: str) -> int:
        return max(0, int(self.limits.get(kind, 0)) - self.used(kind))

    def can(self, kind: str) -> bool:
        return self.remaining(kind) > 0

    def charge(self, kind: str, detail: dict | None = None) -> int:
        if kind not in self.limits:
            raise AsaError("F-001", f"unknown search budget kind: {kind}")
        limit = int(self.limits[kind])
        used = self.used(kind)
        if used >= limit:
            self.events.append({"ts": now_iso(), "role": self.role, "kind": kind,
                                "space_version": self.space_version, "status": "exhausted"})
            raise AsaError("F-040",
                           f"search budget exhausted: {kind} {used}/{limit} "
                           f"(role={self.role}, space_version={self.space_version})",
                           {"kind": kind, "used": used, "limit": limit,
                            "role": self.role, "space_version": self.space_version})
        self.counters[kind] = used + 1
        event = {"ts": now_iso(), "role": self.role, "kind": kind,
                 "space_version": self.space_version,
                 "used": self.counters[kind], "limit": limit, "status": "ok"}
        if detail:
            event.update(detail)
        self.events.append(event)
        return self.remaining(kind)

    # ---- serialization (flow.json / usage ledger) ----------------------
    def to_dict(self) -> dict:
        return {
            "schema": "asa.search-budget/v1",
            "role": self.role,
            "space_version": self.space_version,
            "limits": dict(self.limits),
            "counters": dict(self.counters),
            "events": list(self.events[-200:]),
        }

    @classmethod
    def from_dict(cls, obj: dict) -> "SearchBudget":
        b = cls(obj.get("role", "analyst"), int(obj.get("space_version", 1)), obj.get("limits"))
        b.counters.update({k: int(v) for k, v in (obj.get("counters") or {}).items()})
        b.events = list(obj.get("events") or [])
        return b

    def save(self, path: str | Path) -> None:
        atomic_write_text(path, json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "SearchBudget":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RetrievalService:
    """Budgeted local/web retrieval that writes external results into an overlay draft.

    The Space/Analyst only sees ``results``; overlay drafts must still pass the
    Evidence Auditor before they can be cited (R26).
    """

    def __init__(self, knowledge=None, web=None, overlay=None, budget: SearchBudget | None = None,
                 overlay_pack: str = "runtime", actor: str = "analyst",
                 auto_overlay: bool = True, base_pack_id: str | None = None,
                 base_version: int | None = None, verifier=None,
                 budgets: dict | None = None):
        self.knowledge = knowledge
        self.web = web
        self.overlay = overlay
        self.budget = budget or SearchBudget(role=actor)
        #: role -> SearchBudget; the service keeps one budget per role (R32).
        self.budgets: dict[str, SearchBudget] = dict(budgets or {})
        self.budgets.setdefault(self.budget.role, self.budget)
        self.overlay_pack = overlay_pack
        self.actor = actor
        self.auto_overlay = auto_overlay and overlay is not None
        self.base_pack_id = base_pack_id
        self.base_version = base_version
        #: Optional ``(entries) -> list[dict]`` auto-verifier (R26).  The runtime
        #: sets this so pending drafts are handed to the Evidence Auditor after
        #: the tool call returns (never inside the tool timeout).
        self.verifier = verifier
        self.pending_audit: list[dict] = []
        #: Space version in which the auto-audit failed (e.g. the auditor's
        #: search budget was exhausted).  Further audits are skipped and queued
        #: drafts stay ``pending_review`` until ``begin_space`` resets the
        #: budgets; this stops a failing verifier from being re-raised for every
        #: new draft in the same space version.
        self.audit_blocked_version: int | None = None

    # ---- budgets -------------------------------------------------------
    def budget_for(self, role: str | None = None) -> SearchBudget:
        role = str(role or self.budget.role)
        if role == self.budget.role:
            return self.budget
        budget = self.budgets.get(role)
        if budget is None:
            budget = SearchBudget(role=role, space_version=self.budget.space_version,
                                  limits=dict(self.budget.limits))
            self.budgets[role] = budget
        return budget

    def begin_space(self, space_version: int) -> "RetrievalService":
        """Reset every role's budget for a new space version (R32)."""
        for budget in self.budgets.values():
            budget.begin_space(space_version)
        self.audit_blocked_version = None
        return self

    # ---- auto verification queue --------------------------------------
    def _queue_for_audit(self, entries: list[dict]) -> None:
        for entry in entries or []:
            if entry.get("status") == "pending_review":
                self.pending_audit.append(entry)

    def set_verifier(self, verifier) -> "RetrievalService":
        self.verifier = verifier
        return self

    def audit_pending(self, verifier=None) -> list[dict]:
        """Hand queued drafts to the Evidence Auditor (R26).

        Called by ``AgentTools.execute`` after the tool dispatch returns, so the
        LLM audit is not counted against the tool timeout.  Drafts stay
        ``pending_review`` (therefore not citable) if no verifier is wired or the
        verifier fails.
        """
        fn = verifier or self.verifier
        if fn is None or not self.pending_audit:
            return []
        if self.audit_blocked_version == self.budget.space_version:
            return []
        pending = list(self.pending_audit)
        self.pending_audit = []
        try:
            return list(fn(pending) or [])
        except Exception:
            # Fail safe: keep the drafts queued (still pending_review, not
            # citable) and skip further audits until the next space version.
            self.pending_audit = pending + self.pending_audit
            self.audit_blocked_version = self.budget.space_version
            raise

    # ---- local ---------------------------------------------------------
    def search_local(self, query: str, top_k: int = 8, kind: str | None = None,
                     role: str | None = None) -> dict:
        if self.knowledge is None:
            raise AsaError("F-040", "knowledge base unavailable")
        budget = self.budget_for(role)
        remaining = budget.charge("local", {"op": "knowledge_search", "query_len": len(query)})
        hits = self.knowledge.search(query, top_k=top_k, kind=kind)
        return {"results": hits, "remaining": {"local": remaining},
                "budget": budget.to_dict()}

    # ---- external ------------------------------------------------------
    @staticmethod
    def url_entry_id(url: str) -> str:
        return "X-" + sha256_bytes(url.encode("utf-8"))[:12]

    def _add_drafts(self, drafts: list[dict]) -> list[dict]:
        if not drafts or not self.auto_overlay:
            return []
        state = self.overlay.load(self.overlay_pack) if self.overlay.exists(self.overlay_pack) else None
        existing = {e.get("id") for e in (state or {}).get("entries", [])} if state else set()
        todo = [d for d in drafts if d.get("id") not in existing]
        if not todo:
            return []
        res = self.overlay.add_drafts(
            self.overlay_pack, todo, source="external_search", actor=self.actor,
            base_pack_id=self.base_pack_id, base_version=self.base_version,
        )
        return res["entries"]

    def web_search(self, query: str, count: int = 5, role: str | None = None) -> dict:
        if self.web is None:
            raise AsaError("F-041", "web search unavailable")
        budget = self.budget_for(role)
        remaining = budget.charge("web", {"op": "web_search", "query_len": len(query)})
        results = self.web.search(query, count)
        drafts = []
        if self.auto_overlay:
            for r in results:
                url = str(r.get("url") or "")
                if not url:
                    continue
                drafts.append({
                    "id": self.url_entry_id(url),
                    "type": "evidence",
                    "citation": url,
                    "title": r.get("title"),
                    "url": url,
                    "source": "external_search",
                    "evidence_grade": "【检索·摘要】",
                    "license": "unknown",
                    "source_detail": {"url": url, "query": query,
                                      "date": r.get("date"),
                                      "authority": r.get("authority")},
                    "key_info": {"query": query, "snippet": r.get("summary") or r.get("snippet"),
                                 "date": r.get("date"), "authority": r.get("authority"),
                                 "retrieved_at": now_iso()},
                })
        written = self._add_drafts(drafts)
        self._queue_for_audit(written)
        return {"results": results, "overlay_drafts": written,
                "remaining": {"web": remaining}, "budget": budget.to_dict()}

    def web_fetch(self, url: str, role: str | None = None) -> dict:
        if self.web is None:
            raise AsaError("F-041", "web fetch unavailable")
        budget = self.budget_for(role)
        remaining = budget.charge("fetch", {"op": "web_fetch", "url_sha8": sha256_bytes(url.encode())[:8]})
        data = self.web.fetch(url)
        content = data.get("content") or ""
        content_sha = data.get("content_sha256") or sha256_bytes(content.encode("utf-8"))
        content_chars = int(data.get("content_chars") or len(content))
        draft = None
        if self.auto_overlay:
            entry_id = self.url_entry_id(url)
            state = self.overlay.load(self.overlay_pack) if self.overlay.exists(self.overlay_pack) else None
            existing = {e.get("id") for e in (state or {}).get("entries", [])} if state else set()
            if entry_id not in existing:
                drafts = self.overlay.add_drafts(self.overlay_pack, [{
                    "id": entry_id,
                    "type": "evidence",
                    "citation": url,
                    "title": data.get("title"),
                    "url": url,
                    "source": "external_search",
                    "evidence_grade": "【检索·全文】",
                    "license": "unknown",
                    "source_detail": {"url": url, "fetched_at": now_iso()},
                    "key_info": {"content_sha256": content_sha,
                                 "content_chars": content_chars,
                                 "fetched_at": now_iso(),
                                 "untrusted": bool(data.get("untrusted")),
                                 "injection_flags": list(data.get("injection_flags") or []),
                                 "excerpt": content[:500]},
                }], source="external_search", actor=self.actor,
                    base_pack_id=self.base_pack_id, base_version=self.base_version)
                draft = drafts["entries"][0]
                self._queue_for_audit([draft])
        return {"title": data.get("title"), "content": content,
                "content_sha256": content_sha, "fetched_at": now_iso(),
                "untrusted": bool(data.get("untrusted")),
                "injection_flags": list(data.get("injection_flags") or []),
                "overlay_draft": draft, "remaining": {"fetch": remaining},
                "budget": budget.to_dict()}

    # ---- misc ----------------------------------------------------------
    @staticmethod
    def handles(name: str) -> bool:
        return name in RETRIEVAL_TOOL_KINDS

    def provides(self, name: str) -> bool:
        """Whether this service can actually serve ``name`` right now."""
        if name == "knowledge_search":
            return self.knowledge is not None
        if name in ("web_search", "web_fetch"):
            return self.web is not None
        return False

    def execute_tool(self, role: str, name: str, args: dict) -> dict | None:
        """Optional bridge for ``AgentTools.execute`` (enforces budget + drafts).

        Runtimes own their tool executor; when a retrieval service is available
        they should route the three retrieval tools through this method and keep
        the permission check on their side.
        """
        if name == "knowledge_search":
            return self.search_local(args.get("query", ""), top_k=int(args.get("top_k", 8)),
                                     role=role)
        if name == "web_search":
            return self.web_search(args.get("query", ""), int(args.get("count", 5)), role=role)
        if name == "web_fetch":
            return self.web_fetch(args.get("url", ""), role=role)
        return None

    def status(self) -> dict:
        data = self.budget.to_dict()
        if len(self.budgets) > 1:
            data["roles"] = {role: budget.to_dict() for role, budget in self.budgets.items()}
        data["pending_audit"] = len(self.pending_audit)
        return data
