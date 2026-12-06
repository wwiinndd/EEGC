"""Automatic Evidence Auditor sessions for overlay knowledge entries (R26/R74).

``OverlayStore.record_verdict`` is only a state machine; this module is the
caller that actually raises the Evidence Auditor session for every new overlay
draft produced by user imports or external search.  Rules:

* only ``pass`` makes an entry citable (the store enforces this);
* ``needs_revision`` is re-audited at most ``MAX_VERIFY_ROUNDS`` times; the store
  turns the next ``needs_revision`` into ``rejected`` / ``revision_exhausted``;
* ``reject`` is final and the entry stays on disk as audit evidence;
* audit failures are *not* turned into passes: the entry stays
  ``pending_review`` and the caller decides how to surface the error.
"""
from __future__ import annotations

from ..core.overlay import MAX_VERIFY_ROUNDS, OverlayStore
from .roles import validate_verdict

DEFAULT_ROLE = "knowledge_auditor"


class OverlayAuditor:
    """Raises one reused Evidence Auditor session for overlay entries."""

    def __init__(self, runtime, overlay: OverlayStore, pack_id: str = "runtime", *,
                 role: str = DEFAULT_ROLE, max_rounds: int = MAX_VERIFY_ROUNDS,
                 refresh=None, transcript=None, references=None):
        self.runtime = runtime
        self.overlay = overlay
        self.pack_id = pack_id
        self.role = role
        self.max_rounds = max(0, int(max_rounds))
        #: Optional callable invoked after a verdict so the runtime can reload
        #: its ``KnowledgeBase`` and see newly approved entries.
        self.refresh = refresh
        #: Optional ``ids -> report`` reference check (``KnowledgeBase.ensure_usable``).
        #: A pass that is not actually usable (missing/conflicting reference) must
        #: not stay approved (R26).
        self.references = references
        self._session = None
        self.transcript = transcript

    # ---- session -------------------------------------------------------
    def _open(self):
        if self._session is None:
            flow_dir = getattr(getattr(self.runtime, "flow", None), "dir", None)
            transcript = self.transcript
            if transcript is None and flow_dir is not None:
                transcript = flow_dir / "sessions" / f"{self.role}.jsonl"
            self._session = self.runtime.open_session(
                self.role, effort="high", transcript=transcript,
            )
        return self._session

    def close(self) -> None:
        if self._session is not None:
            try:
                self.runtime.close_session(self._session, "closed")
            except Exception:  # noqa: BLE001 - closing is best-effort
                pass
            self._session = None

    # ---- public API ----------------------------------------------------
    def verify(self, entries: list[dict]) -> list[dict]:
        """Audit queued drafts; returns the updated entries in input order."""
        out = []
        for entry in entries or []:
            out.append(self.verify_one(entry))
        return out

    def verify_one(self, entry: dict) -> dict:
        entry_id = str(entry.get("id") or "")
        status = entry.get("status")
        if not entry_id or status not in {None, "draft", "pending_review", "needs_revision"}:
            # Deterministic checks already rejected it (or it is already final).
            return entry
        session = self._open()
        current = entry
        for round_no in range(self.max_rounds + 1):
            payload = {
                "kind": "overlay_entry",
                "pack_id": self.pack_id,
                "entry": current,
                "deterministic_checks": (current.get("checks") or {}).get("findings") or [],
                "round": round_no + 1,
                "max_rounds": self.max_rounds,
                "instruction": (
                    "Verify this knowledge entry. It may only be cited by the "
                    "Analyst/Space after your 'pass'. Return the JSON verdict."
                ),
            }
            try:
                verdict = self.runtime.submit(session, payload, validator=validate_verdict)
            except Exception:
                # A failed session (budget exhaustion, provider error) must not
                # be reused; the retrieval service keeps the drafts pending and
                # blocks further audits until the next space version.
                self.close()
                raise
            result = self.overlay.record_verdict(
                self.pack_id, entry_id, verdict["verdict"],
                findings=list(verdict.get("findings") or []),
                auditor=self.role, note=verdict.get("note"),
            )
            current = result["entry"]
            self._refresh(current)
            if verdict["verdict"] == "pass":
                current = self._check_references(current)
            if verdict["verdict"] != "needs_revision":
                break
            if current.get("status") in ("approved", "rejected"):
                break
        return current

    # ---- helpers -------------------------------------------------------
    def _refresh(self, entry: dict) -> None:
        if self.refresh is None:
            return
        try:
            self.refresh(entry)
        except Exception:  # noqa: BLE001 - refresh is best-effort
            pass

    def _check_references(self, entry: dict) -> dict:
        """R26: an approved entry must also pass the citation reference check.

        ``record_verdict(pass)`` already flipped the entry to ``approved``; if the
        (freshly reloaded) knowledge base still cannot use it — missing id,
        unresolved conflict, stale overlay view — the verdict is downgraded to
        ``rejected`` so the entry never becomes citable by accident.
        """
        if self.references is None:
            return entry
        entry_id = str(entry.get("id") or "")
        try:
            report = self.references([entry_id]) or {}
        except Exception as exc:  # noqa: BLE001 - unusable must mean "not approved"
            report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if report.get("ok"):
            return entry
        findings = [{
            "id": "reference_check",
            "severity": "high",
            "problem": ("approved entry is not usable by the knowledge base: "
                        + str(report.get("error") or report.get("missing")
                              or report.get("unverified") or "unknown reason")),
            "requiredFix": "fix the citation/source and re-run the Evidence Auditor",
        }]
        result = self.overlay.record_verdict(
            self.pack_id, entry_id, "reject", findings=findings, auditor=self.role,
            note="reference check failed after pass",
        )
        self._refresh(result["entry"])
        try:
            flow = getattr(self.runtime, "flow", None)
            if flow is not None:
                flow.event("overlay_reference_check_failed", entry_id=entry_id,
                           report=report)
        except Exception:  # noqa: BLE001
            pass
        return result["entry"]
