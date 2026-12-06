"""Deterministic optimization de-duplication (R99).

A candidate space is reduced to a canonical plan set that excludes free-form
rationale, so an LLM cannot bypass the duplicate check by rephrasing text.  The
same hash/plan signatures feed both the Analyst payload (compactly) and the
commit gate (do not build/audit an attempt that was already tried).
"""
from __future__ import annotations

import hashlib
import json

PLAN_KEYS = ("id", "features", "feature_params", "classifier", "classifier_params")


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def plan_signature(plan: dict) -> dict:
    return {k: (plan.get(k) if plan.get(k) is not None else ({} if k.endswith("params") else None))
            for k in PLAN_KEYS}


def space_signature(space: dict) -> dict:
    plans = [plan_signature(p) for p in (space.get("plans") or []) if isinstance(p, dict)]
    plans.sort(key=lambda p: _canonical(p))
    return {"plans": plans}


def space_hash(space: dict) -> str:
    return hashlib.sha256(_canonical(space_signature(space)).encode("utf-8")).hexdigest()


def plan_sigs(space: dict) -> list[str]:
    return sorted(hashlib.sha256(_canonical(plan_signature(p)).encode("utf-8")).hexdigest()
                  for p in (space.get("plans") or []) if isinstance(p, dict))


def is_duplicate(space: dict, history: list[dict]) -> tuple[bool, str | None]:
    """Return ``(duplicate, reason)`` for a space against attempt history.

    R99.3: only an **identical canonical plan set** is a duplicate, i.e. the
    ``space_hash`` below (plans sorted; rationale/expected_direction/
    falsification excluded) must equal a hash already in ``attempt_history``.
    A subset of previously seen plans, or a recombination of plan signatures
    that appeared in different historical spaces, is a *new* space and must not
    be blocked — the earlier "signature set is covered by history" rule was
    stricter than the design and killed legitimate recombinations.
    """
    h = space_hash(space)
    for row in history:
        if row.get("space_hash") == h:
            return True, "same space hash"
    return False, None


def history_entry(round_no: int, space: dict | None, *, val_ba=None, verdict=None,
                  findings_summary: str | None = None) -> dict:
    space = space or {}
    return {
        "round": int(round_no),
        "space_hash": space_hash(space) if space else None,
        "plan_sigs": plan_sigs(space) if space else [],
        "val_ba": val_ba,
        "verdict": verdict,
        "findings_summary": findings_summary,
    }


def compact_history(history: list[dict], limit: int = 10) -> list[dict]:
    return history[-limit:]


def best_summary(history: list[dict]) -> dict | None:
    rows = [r for r in history if r.get("val_ba") is not None]
    if not rows:
        return None
    best = max(rows, key=lambda r: float(r.get("val_ba") or -1))
    return {"round": best.get("round"), "space_hash": best.get("space_hash"),
            "val_ba": best.get("val_ba"), "verdict": best.get("verdict")}


def forbidden_payload(history: list[dict], limit: int = 10) -> dict:
    rows = compact_history(history, limit)
    return {
        "attempt_history": rows,
        "best": best_summary(history),
        "forbidden_space_hashes": [r["space_hash"] for r in rows if r.get("space_hash")],
        # Informational only: plan signatures may be recombined into a new set.
        "forbidden_plan_sigs": sorted({s for r in rows for s in (r.get("plan_sigs") or [])}),
        "instruction": ("Do not repeat any space hash in attempt_history (an "
                        "identical canonical plan set); a new combination of known "
                        "plan signatures is allowed and will be audited."),
    }


def findings_summary(findings: list[dict], limit: int = 5) -> str:
    bits = []
    for f in findings[:limit]:
        if not isinstance(f, dict):
            continue
        bits.append(f"{f.get('severity', '?')}:{f.get('problem', '')[:80]}")
    return "; ".join(bits)
