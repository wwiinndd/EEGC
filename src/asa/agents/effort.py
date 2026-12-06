"""Reasoning effort policy and per-flow usage ledger (business-logic R8).

Effort is resolved per role and per invocation:

* ``auto`` (default) uses the role defaults; audits are always ``high``;
* a global setting (``off/per/l...``) overrides non-audit roles;
* per-role overrides win over the global setting;
* a rejected proposal or a ``needs_revision`` audit escalates the *next* invocation
  by one level (capped at ``high``).

Every model call records the effective effort plus token usage.  The ledger is
persisted into ``flow.json`` under ``usage`` and enforces the per-flow budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..core.errors import AsaError

EFFORTS = ("off", "low", "standard", "high")
_RANK = {name: i for i, name in enumerate(EFFORTS)}

#: Audits are fixed to high and cannot be lowered (R8.3).
FIXED_HIGH_ROLES = frozenset({"evidence", "method", "knowledge_auditor"})

#: Role defaults for ``auto`` mode (R8.1).
ROLE_DEFAULTS = {
    "supervisor": "standard",
    "coordinator": "low",
    "analyst": "standard",
    "evidence": "high",
    "method": "high",
    "knowledge_auditor": "high",
    "summary": "low",
    "build": "off",
}


class EffortPolicy:
    """Resolve the reasoning effort for a role invocation."""

    def __init__(self, setting: str = "auto", overrides: dict[str, str] | None = None):
        setting = (setting or "auto").lower()
        if setting not in ("auto",) + EFFORTS:
            raise AsaError("F-000", f"invalid effort setting: {setting}")
        self.setting = setting
        self.overrides = dict(overrides or {})

    def resolve(self, role: str, escalation: int = 0) -> str:
        role = role.lower()
        if role in FIXED_HIGH_ROLES:
            return "high"
        if role in self.overrides:
            base = self.overrides[role]
        elif self.setting != "auto":
            base = self.setting
        else:
            base = ROLE_DEFAULTS.get(role, "standard")
        if base not in _RANK:
            base = ROLE_DEFAULTS.get(role, "standard")
        level = min(_RANK[base] + max(0, int(escalation)), len(EFFORTS) - 1)
        return EFFORTS[level]

    @staticmethod
    def escalate(effort: str, by: int = 1) -> str:
        return EFFORTS[min(_RANK.get(effort, 0) + max(0, by), len(EFFORTS) - 1)]


@dataclass
class UsageRecord:
    role: str
    effort: str
    session_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    downgraded: bool = False
    unsupported: bool = False
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "effort": self.effort,
            "session_id": self.session_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "downgraded": self.downgraded,
            "unsupported": self.unsupported,
            "ts": self.ts,
        }


class UsageLedger:
    """Per-flow usage/effort ledger with a hard token/cost budget."""

    def __init__(self, max_tokens: int | None = None, max_cost_usd: float | None = None):
        self.max_tokens = int(max_tokens) if max_tokens else None
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self.records: list[UsageRecord] = []
        self.on_record = None  # optional callback(ledger) used by FlowRuntime

    # -- recording -------------------------------------------------
    def record(self, role: str, effort: str, usage: dict | None, session_id: str | None = None) -> UsageRecord:
        usage = usage or {}
        prompt = _int(usage.get("prompt_tokens") or usage.get("input_tokens"))
        completion = _int(usage.get("completion_tokens") or usage.get("output_tokens"))
        reasoning = _int(
            usage.get("reasoning_tokens")
            or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        )
        rec = UsageRecord(
            role=role,
            effort=effort,
            session_id=session_id,
            prompt_tokens=prompt,
            completion_tokens=completion,
            reasoning_tokens=reasoning,
            total_tokens=_int(usage.get("total_tokens")) or prompt + completion,
            cost_usd=float(usage.get("cost_usd") or 0.0),
            downgraded=bool(usage.get("downgraded")),
            unsupported=bool(usage.get("unsupported")),
        )
        self.records.append(rec)
        if self.on_record:
            self.on_record(self)
        self._check_budget()
        return rec

    def _check_budget(self) -> None:
        totals = self.totals()
        if self.max_tokens is not None and totals["total_tokens"] > self.max_tokens:
            raise AsaError(
                "F-320",
                f"flow token budget exceeded ({totals['total_tokens']} > {self.max_tokens})",
                {"limit": self.max_tokens, "used": totals["total_tokens"]},
            )
        if self.max_cost_usd is not None and totals["cost_usd"] > self.max_cost_usd:
            raise AsaError(
                "F-320",
                f"flow cost budget exceeded ({totals['cost_usd']:.4f} > {self.max_cost_usd:.4f})",
                {"limit": self.max_cost_usd, "used": totals["cost_usd"]},
            )

    # -- views -----------------------------------------------------
    def totals(self) -> dict:
        return {
            "calls": len(self.records),
            "prompt_tokens": sum(r.prompt_tokens for r in self.records),
            "completion_tokens": sum(r.completion_tokens for r in self.records),
            "reasoning_tokens": sum(r.reasoning_tokens for r in self.records),
            "total_tokens": sum(r.total_tokens for r in self.records),
            "cost_usd": round(sum(r.cost_usd for r in self.records), 6),
        }

    def by_role(self) -> dict:
        out: dict[str, dict] = {}
        for r in self.records:
            row = out.setdefault(r.role, {"calls": 0, "efforts": [], "reasoning_tokens": 0, "total_tokens": 0})
            row["calls"] += 1
            if not row["efforts"] or row["efforts"][-1] != r.effort:
                row["efforts"].append(r.effort)
            row["reasoning_tokens"] += r.reasoning_tokens
            row["total_tokens"] += r.total_tokens
        return out

    def snapshot(self) -> dict:
        return {
            "schema": "asa.usage/v1",
            "limits": {"max_tokens": self.max_tokens, "max_cost_usd": self.max_cost_usd},
            "totals": self.totals(),
            "by_role": self.by_role(),
            "records": [r.to_dict() for r in self.records],
        }


def _int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
