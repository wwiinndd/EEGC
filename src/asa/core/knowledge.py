"""Knowledge packs: curated base packs + verified overlays, keyword search (no RAG).

Design refs: R23/R24/R25/R26.  Base packs are read-only/versioned; overlays are
append-only and only entries approved by the Evidence Auditor are usable.
``KnowledgeBase.from_dir`` merges both layers (base wins on id conflicts) and
exposes provenance for Space/asset records.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .basepack import BasePackStore
from .errors import AsaError
from .overlay import OverlayStore


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9\u4e00-\u9fff]+", str(text).lower()) if t}


class KnowledgeBase:
    def __init__(self, entries: list[dict], packs: list[dict] | None = None, *,
                 root: str | Path | None = None,
                 base: BasePackStore | None = None,
                 overlay: OverlayStore | None = None,
                 conflicts: list[dict] | None = None,
                 raw_overlay: dict[str, dict] | None = None):
        self.entries = entries
        self.packs = packs or []
        self.root = Path(root) if root else None
        self.base = base
        self.overlay = overlay
        self.conflicts = conflicts or []
        self._raw_overlay = raw_overlay or {}
        self.by_id = {e["id"]: e for e in entries if e.get("id")}

    # ---- loading -------------------------------------------------------
    @classmethod
    def from_dir(cls, root: str | Path, *, include_unverified: bool = False) -> "KnowledgeBase":
        root = Path(root)
        base = BasePackStore(root)
        overlay = OverlayStore(root)
        entries: list[dict] = []
        packs: list[dict] = []
        raw_overlay: dict[str, dict] = {}
        conflicts: list[dict] = []

        base_ids: set[str] = set()
        for meta in base.list_packs():
            pack_id = meta.get("pack_id")
            if not pack_id:
                continue
            state = base.load(pack_id)
            packs.append({"pack_id": pack_id, "layer": "base",
                          "version": state["version"],
                          "version_str": (state.get("pack") or {}).get("version"),
                          "content_hash": state.get("content_hash"),
                          "counts": {"entries": len(state["entries"])}})
            for e in state["entries"]:
                e = dict(e)
                e["_layer"] = "base"
                e["_status"] = "approved"
                e["_pack"] = pack_id
                e["_version"] = state["version"]
                base_ids.add(e["id"])
                entries.append(e)

        seen: set[str] = set(base_ids)
        for meta in overlay.list_packs():
            pack_id = meta.get("pack_id")
            if not pack_id:
                continue
            state = overlay.load(pack_id)
            packs.append({"pack_id": pack_id, "layer": "overlay",
                          "base_pack_id": meta.get("base_pack_id"),
                          "base_version": meta.get("base_version"),
                          "version": state["version"],
                          "version_str": str(state["version"]),
                          "content_hash": state.get("content_hash"),
                          "counts": {"entries": len(state["entries"])}})
            for e in state["entries"]:
                e = dict(e)
                e["_layer"] = "overlay"
                e["_pack"] = pack_id
                e["_version"] = state["version"]
                e["_status"] = e.get("status") or "draft"
                if e.get("id"):
                    raw_overlay[e["id"]] = e
                if e.get("id") in base_ids:
                    conflicts.append({"id": e.get("id"), "kind": "overlay_shadows_base",
                                      "pack": pack_id, "resolution": "base wins"})
                    continue
                if e["_status"] != "approved" and not include_unverified:
                    continue
                if e.get("id") in seen:
                    conflicts.append({"id": e.get("id"), "kind": "duplicate_overlay_id",
                                      "pack": pack_id, "resolution": "first overlay wins"})
                    continue
                seen.add(e.get("id"))
                entries.append(e)

        return cls(entries, packs, root=root, base=base, overlay=overlay,
                   conflicts=conflicts, raw_overlay=raw_overlay)

    # ---- refresh -------------------------------------------------------
    def reload(self, *, include_unverified: bool = False) -> "KnowledgeBase":
        """Re-read packs/overlays in place (R26).

        The runtime holds one ``KnowledgeBase`` per flow; when the Evidence
        Auditor approves a freshly written overlay draft the same instance must
        see it, otherwise the Analyst could not cite an entry approved moments
        ago.
        """
        if self.root is None:
            return self
        fresh = type(self).from_dir(self.root, include_unverified=include_unverified)
        self.entries = fresh.entries
        self.packs = fresh.packs
        self.base = fresh.base
        self.overlay = fresh.overlay
        self.conflicts = fresh.conflicts
        self._raw_overlay = fresh._raw_overlay
        self.by_id = fresh.by_id
        return self

    # ---- read API ------------------------------------------------------
    def get(self, entry_id: str, *, include_unverified: bool = False) -> dict:
        if entry_id in self.by_id:
            return self.by_id[entry_id]
        raw = self._raw_overlay.get(entry_id)
        if raw is not None and include_unverified:
            return raw
        if raw is not None:
            raise AsaError("F-040", f"knowledge entry not usable (status={raw.get('status')}): {entry_id}")
        raise AsaError("F-040", f"knowledge entry not found: {entry_id}")

    def list(self, kind: str | None = None, limit: int = 50, *, include_unverified: bool = False) -> list[dict]:
        items = list(self.entries)
        if include_unverified:
            items += [e for e in self._raw_overlay.values() if e.get("id") not in self.by_id]
        out = []
        for e in items:
            if kind is not None and e.get("_kind") != kind:
                continue
            if not include_unverified and e.get("_status") != "approved":
                continue
            out.append(e)
        return out[:limit]

    def search(self, query: str, top_k: int = 8, kind: str | None = None) -> list[dict]:
        q = _tokens(query)
        usable = [e for e in self.entries if e.get("_status") == "approved"]
        if not q:
            return [e for e in usable if kind is None or e.get("_kind") == kind][:top_k]
        scored = []
        for e in usable:
            if kind and e.get("_kind") != kind:
                continue
            text = json.dumps(e, ensure_ascii=False)
            t = _tokens(text)
            overlap = len(q & t)
            if e.get("id") and e["id"].lower() in query.lower():
                overlap += 5
            if overlap:
                scored.append((overlap, e))
        scored.sort(key=lambda x: (-x[0], str(x[1].get("id"))))
        return [e for _, e in scored[:top_k]]

    def digest(self, query: str, top_k: int = 5) -> str:
        rows = []
        for e in self.search(query, top_k=top_k):
            if e.get("_kind") == "evidence":
                rows.append(f"[{e['id']}] {e.get('citation', '')} | {e.get('evidence_grade', '')}")
            else:
                rows.append(f"[{e['id']}] {e.get('statement', '')}")
        return "\n".join(rows)

    # ---- verification / provenance ------------------------------------
    def references_report(self, ids: list[str]) -> dict:
        """Check that Space/asset references exist and are approved (R26)."""
        found, missing, unverified = [], [], []
        for entry_id in ids:
            if entry_id in self.by_id:
                e = self.by_id[entry_id]
                found.append({"id": entry_id, "layer": e.get("_layer"),
                              "pack": e.get("_pack"), "version": e.get("_version"),
                              "status": "approved"})
                continue
            raw = self._raw_overlay.get(entry_id)
            if raw is not None:
                unverified.append({"id": entry_id, "status": raw.get("status"),
                                   "pack": raw.get("_pack"),
                                   "reason": raw.get("reject_reason") or "not approved by Evidence Auditor"})
            else:
                missing.append(entry_id)
        return {"ok": not missing and not unverified, "entries": found,
                "missing": missing, "unverified": unverified}

    def ensure_usable(self, ids: list[str]) -> dict:
        report = self.references_report(ids)
        if not report["ok"]:
            raise AsaError("F-040", "knowledge references are missing or not verified",
                           {"missing": report["missing"], "unverified": report["unverified"]})
        return report

    def has_usable(self, kind: str | None = None) -> bool:
        return any(e.get("_status") == "approved" and (kind is None or e.get("_kind") == kind)
                   for e in self.entries)

    def provenance(self) -> dict:
        """Layer versions/hashes to stamp into Space/asset provenance (R25)."""
        return {
            "base": [{k: p.get(k) for k in ("pack_id", "version", "version_str", "content_hash")}
                     for p in self.packs if p.get("layer") == "base"],
            "overlay": [{k: p.get(k) for k in ("pack_id", "version", "base_pack_id",
                                               "base_version", "content_hash")}
                        for p in self.packs if p.get("layer") == "overlay"],
            "conflicts": list(self.conflicts),
        }

    def status_counts(self) -> dict:
        counts: dict[str, int] = {}
        for e in self.entries:
            key = f"{e.get('_layer')}:{e.get('_status')}"
            counts[key] = counts.get(key, 0) + 1
        for e in self._raw_overlay.values():
            if e.get("id") not in self.by_id:
                key = f"overlay:{e.get('status')}"
                counts[key] = counts.get(key, 0) + 1
        return counts
