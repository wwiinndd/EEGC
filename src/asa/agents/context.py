"""Context-window budgeting and structured compression (R98).

Rules:

* every ``ask``/``ask_loop`` starts from a freshly built system + payload; history
  is never replayed (transcripts are audit-only);
* estimate tokens as ``chars / 4``; the budget is the provider/model context
  window (known table, setting override, fallback 128k);
* at ~90% of the window compress automatically (no human warning);
* compression order: tool results (knowledge/web) -> findings -> historical
  metrics -> previous space -> task card narrative;
* provider HTTP 400 ``context_length_exceeded`` -> one more aggressive
  compression and retry; still failing -> ``F-320``.

The full payload is already written to the transcript by ``AgentSession``; this
module returns the *sent* payload plus a small report (hash/actions) for the trace.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field

from ..llm.provider import DEFAULT_CONTEXT_WINDOW

SEVERITY_RANK = {"blocker": 0, "high": 1, "medium": 2, "low": 3}
DEFAULT_TRIGGER = 0.9
DEFAULT_MAX_TOOL_CALLS = 12
MAX_KNOWLEDGE_RESULTS = 5
MAX_KNOWLEDGE_CHARS = 1000
MAX_WEB_FETCH_CHARS = 8000
MAX_GENERIC_TOOL_CHARS = 8000


def estimate_tokens(value) -> int:
    if value is None:
        return 0
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return max(1, (len(value) + 3) // 4)


def payload_sha256(payload) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class ContextBudget:
    window: int = DEFAULT_CONTEXT_WINDOW
    trigger: float = DEFAULT_TRIGGER
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_knowledge_results: int = MAX_KNOWLEDGE_RESULTS
    max_knowledge_chars: int = MAX_KNOWLEDGE_CHARS
    max_web_fetch_chars: int = MAX_WEB_FETCH_CHARS
    aggressive: bool = False

    @property
    def trigger_tokens(self) -> int:
        return max(1, int(self.window * self.trigger))

    def usage(self, payload, messages=None) -> dict:
        p = estimate_tokens(payload)
        m = estimate_tokens(messages or [])
        return {"payload_tokens": p, "messages_tokens": m, "total_tokens": p + m,
                "window": self.window, "trigger_tokens": self.trigger_tokens,
                "ratio": round((p + m) / max(1, self.window), 4)}

    def fit(self, payload, messages=None, *, aggressive: bool | None = None):
        """Return ``(payload, messages, report)``; may still overflow."""
        aggressive = self.aggressive if aggressive is None else bool(aggressive)
        before = self.usage(payload, messages)
        # R98: only compress when the estimated usage reaches the trigger.  A
        # small payload (e.g. the audit handoff) must reach the LLM verbatim.
        if before["total_tokens"] <= self.trigger_tokens:
            return payload, list(messages or []), {
                "schema": "asa.context/v1", "before": before, "after": before,
                "window": self.window, "trigger_tokens": self.trigger_tokens,
                "aggressive": aggressive, "actions": [],
                "payload_sha256": payload_sha256(payload), "overflow": False,
            }
        actions: list[str] = []
        p = copy.deepcopy(payload)
        m = copy.deepcopy(messages or [])
        # 1) tool results first (R98.3)
        p = _compress_payload(p, aggressive, actions, self)
        m = _compress_messages(m, aggressive, actions, self)
        after = self.usage(p, m)
        if after["total_tokens"] > self.trigger_tokens:
            # 2) aggressive structured truncation, still deterministic.
            p = _compress_payload(p, True, actions, self)
            m = _compress_messages(m, True, actions, self)
            after = self.usage(p, m)
            actions.append("aggressive_pass")
        if after["total_tokens"] > self.window:
            p = _hard_truncate(p, self.window // 2, actions)
            m = _compress_messages(m, True, actions, self)
            after = self.usage(p, m)
            actions.append("hard_truncate")
        report = {
            "schema": "asa.context/v1",
            "before": before,
            "after": after,
            "window": self.window,
            "trigger_tokens": self.trigger_tokens,
            "aggressive": aggressive,
            "actions": actions,
            "payload_sha256": payload_sha256(p),
            "overflow": after["total_tokens"] > self.window,
        }
        return p, m, report


def _compress_payload(node, aggressive: bool, actions: list[str], budget: ContextBudget):
    if isinstance(node, list):
        return [_compress_payload(v, aggressive, actions, budget) for v in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key in ("findings", "audit_findings") and isinstance(value, list):
            out[key] = _compact_findings(value, aggressive)
            actions.append(f"findings:{key}")
            continue
        if key in ("attempt_history", "history", "rounds") and isinstance(value, list):
            limit = 5 if aggressive else 10
            compact = []
            for row in value[-limit:]:
                if isinstance(row, dict):
                    compact.append({k: row.get(k) for k in
                                    ("round", "space_hash", "plan_sigs", "val_ba",
                                     "verdict", "findings_summary")})
                else:
                    compact.append(row)
            out[key] = compact
            actions.append(f"history:{key}")
            continue
        if key in ("metrics", "last_metrics", "previous_metrics", "best_metrics"):
            out[key] = _compact_metrics(value, aggressive)
            actions.append(f"metrics:{key}")
            continue
        if key in ("previous_space", "space", "current_space") and isinstance(value, dict):
            out[key] = _compact_space(value, aggressive)
            actions.append(f"space:{key}")
            continue
        if key == "task_card" and isinstance(value, dict):
            out[key] = _compact_task_card(value, aggressive)
            actions.append("task_card")
            continue
        if key == "context" and isinstance(value, dict):
            out[key] = _compress_payload(value, aggressive, actions, budget)
            continue
        if isinstance(value, str) and len(value) > (1000 if aggressive else 4000):
            out[key] = value[: (1000 if aggressive else 4000)] + "…"
            actions.append(f"string:{key}")
            continue
        if isinstance(value, (dict, list)):
            out[key] = _compress_payload(value, aggressive, actions, budget)
        else:
            out[key] = value
    return out


def _compact_findings(findings: list, aggressive: bool) -> list:
    rows = [f for f in findings if isinstance(f, dict)]
    rows.sort(key=lambda f: SEVERITY_RANK.get(str(f.get("severity", "low")).lower(), 9))
    keep = 3 if aggressive else 8
    out = []
    for f in rows[:keep]:
        out.append({
            "id": f.get("id"),
            "severity": f.get("severity"),
            "problem": _clip(f.get("problem"), 160 if aggressive else 300),
            "requiredFix": _clip(f.get("requiredFix"), 160 if aggressive else 300),
        })
    return out


def _compact_metrics(metrics, aggressive: bool):
    if isinstance(metrics, list):
        return metrics[-(3 if aggressive else 3):]
    if not isinstance(metrics, dict):
        return metrics
    keys = ("balanced_accuracy", "balanced_accuracy_ci95", "auc", "auc_ci95", "n",
            "n_classes", "chance", "cohen_kappa", "majority_baseline")
    if aggressive:
        keys = ("balanced_accuracy", "auc", "n")
    return {k: metrics.get(k) for k in keys if k in metrics}


def _compact_space(space: dict, aggressive: bool) -> dict:
    plans = space.get("plans") or []
    out = {"schema": space.get("schema"), "plans": []}
    for p in plans:
        if not isinstance(p, dict):
            continue
        row = {"id": p.get("id"), "features": p.get("features"),
               "classifier": p.get("classifier")}
        if not aggressive:
            row["feature_params"] = p.get("feature_params") or {}
            row["classifier_params"] = p.get("classifier_params") or {}
            row["hypothesis_id"] = p.get("hypothesis_id")
        out["plans"].append(row)
    return out


def _compact_task_card(tc: dict, aggressive: bool) -> dict:
    keep = ("task_id", "dataset", "task_family", "classes", "unit", "protocol")
    out = {k: tc.get(k) for k in keep if k in tc}
    hyps = tc.get("hypotheses") or []
    if isinstance(hyps, list):
        out["hypotheses"] = [
            {"id": h.get("id"),
             "statement": _clip(h.get("statement"), 400 if aggressive else 1200),
             "falsification": _clip(h.get("falsification"), 300 if aggressive else 800)}
            for h in hyps if isinstance(h, dict)
        ][: (8 if aggressive else 40)]
    for key in ("notes", "rationale", "description", "data_facts"):
        if key in tc and not aggressive:
            out[key] = _clip(str(tc.get(key)), 500)
    return out


def _compress_messages(messages: list, aggressive: bool, actions: list[str],
                       budget: ContextBudget) -> list:
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        m = dict(msg)
        if m.get("role") == "tool":
            m["content"] = _compress_tool_content(m.get("content"), aggressive, budget, actions)
        elif m.get("role") == "assistant" and isinstance(m.get("content"), str):
            limit = 1000 if aggressive else 4000
            if len(m["content"]) > limit:
                m["content"] = m["content"][:limit] + "…"
        out.append(m)
    # keep the system + most recent messages; tool results are cheapest to drop.
    if aggressive and len(out) > 10:
        head = out[:2]
        tail = out[-8:]
        actions.append("messages:tail")
        return head + tail
    return out


def _compress_tool_content(content, aggressive: bool, budget: ContextBudget,
                           actions: list[str]) -> str:
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, sort_keys=True)
    try:
        obj = json.loads(content)
    except Exception:  # noqa: BLE001
        return _clip(content, 1000 if aggressive else MAX_GENERIC_TOOL_CHARS)
    if isinstance(obj, dict):
        if isinstance(obj.get("results"), list):
            rows = obj["results"][:budget.max_knowledge_results]
            capped = []
            for r in rows:
                encoded = json.dumps(r, ensure_ascii=False, sort_keys=True)
                if len(encoded) > budget.max_knowledge_chars:
                    r = {"id": (r or {}).get("id") if isinstance(r, dict) else None,
                         "summary": _clip(encoded, budget.max_knowledge_chars)}
                capped.append(r)
            obj["results"] = capped
            actions.append("tool:knowledge_results")
        if isinstance(obj.get("content"), str) and len(obj["content"]) > budget.max_web_fetch_chars:
            obj["content"] = obj["content"][:budget.max_web_fetch_chars] + "…"
            actions.append("tool:web_fetch")
        if isinstance(obj.get("overlay_drafts"), list):
            obj["overlay_drafts"] = obj["overlay_drafts"][:3]
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _hard_truncate(node, max_tokens: int, actions: list[str]):
    raw = json.dumps(node, ensure_ascii=False, sort_keys=True)
    keep = max(200, max_tokens * 4)
    if len(raw) <= keep:
        return node
    return {"_truncated": True, "preview": raw[:keep]}


def _clip(value, limit: int):
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"
