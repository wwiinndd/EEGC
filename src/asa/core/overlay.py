"""Append-only knowledge overlays.

Design refs: R24/R25/R26/R69/R74 (see ``docs/business-logic.md``).

Key rules
---------
* base packs are never edited in place; every overlay append produces a new
  immutable version directory (``versions/vNNNN``) and only the pointer
  ``pack.json`` changes;
* overlay entries start as ``draft`` -> deterministic checks -> ``pending_review``
  -> Evidence Auditor verdict (``approved`` / ``rejected`` / ``needs_revision``);
  ``needs_revision`` is reworked at most ``MAX_VERIFY_ROUNDS`` times;
* only ``approved`` overlay entries are usable by Analyst/Space; rejected entries
  stay on disk as audit evidence;
* user files are imported by *pointer* (path + size + sha256); the source file is
  never deleted and large files are not copied.  A snapshot copy is opt-in and
  capped by ``max_snapshot_bytes``; PDFs are not supported (R25.5).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .errors import AsaError

OVERLAY_SCHEMA = "asa.overlay-pack/v1"
STATUSES = ("draft", "pending_review", "approved", "rejected", "needs_revision")
SOURCE_PREFIX = {"user_file": "U-", "external_search": "X-", "agent_note": "N-"}
TEXT_EXT = {".txt", ".md", ".markdown", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".log"}
FORBIDDEN_EXT = {".pdf"}  # R25.5: user files do not support PDF yet
INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)",
    r"you\s+are\s+now",
    r"system\s+prompt",
    r"<\|?\s*(im_start|system)\s*\|?>",
    r"rm\s+-rf\s+/",
)
MAX_VERIFY_ROUNDS = 2
MAX_SNAPSHOT_BYTES = 5 * 1024 * 1024


# --------------------------------------------------------------------------- io
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    # newline="\n": never let Windows translate "\n" to "\r\n" — payload
    # hashes (knowledge packs) are computed over the in-memory text, so the
    # bytes on disk must be identical on every platform.
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def jsonl_text(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_json(path: str | Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def content_hash(files: dict[str, str]) -> str:
    """Deterministic hash over the text payload of one pack version."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode())
        h.update(b"\0")
        h.update(str(files[name]).encode())
        h.update(b"\0")
    return h.hexdigest()


def _safe_pack_id(pack_id: str) -> str:
    pid = str(pack_id or "").strip()
    if not pid or "/" in pid or "\\" in pid or pid in {".", ".."} or pid.startswith("."):
        raise AsaError("F-001", f"invalid pack id: {pack_id!r}")
    return pid


def _entry_kind(entry: dict) -> str:
    kind = entry.get("kind") or entry.get("_kind")
    if kind in {"evidence", "rules"}:
        return kind
    return "rules" if ("statement" in entry and "task_family" in entry) else "evidence"


def _strip_internal(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _texts(entry: dict) -> list[str]:
    out = []
    for key in ("statement", "citation", "title", "notes", "summary", "key_info", "recommend", "rationale"):
        val = entry.get(key)
        if isinstance(val, str):
            out.append(val)
        elif val is not None:
            out.append(json.dumps(val, ensure_ascii=False))
    return out


def scan_entry(entry: dict) -> list[dict]:
    """Deterministic checks before the Evidence Auditor sees an entry (R26)."""
    findings: list[dict] = []
    eid = str(entry.get("id") or "")
    source = entry.get("source") or "user_file"
    kind = _entry_kind(entry)
    prefix = SOURCE_PREFIX.get(source)

    if not eid:
        findings.append({"id": "missing_id", "severity": "blocker",
                         "problem": "overlay entry has no id", "requiredFix": "provide an id"})
    elif prefix and not eid.startswith(prefix):
        findings.append({"id": "id_prefix", "severity": "blocker",
                         "problem": f"overlay ids for source={source} must start with {prefix}",
                         "requiredFix": f"rename id to {prefix}..."})
    if kind == "evidence" and not str(entry.get("citation") or "").strip():
        findings.append({"id": "missing_citation", "severity": "high",
                         "problem": "evidence entry has no citation",
                         "requiredFix": "add citation/url/doi"})
    if kind == "rules" and not str(entry.get("statement") or "").strip():
        findings.append({"id": "missing_statement", "severity": "high",
                         "problem": "rule entry has no statement", "requiredFix": "add statement"})
    if not entry.get("license"):
        findings.append({"id": "missing_license", "severity": "low",
                         "problem": "entry has no license field",
                         "requiredFix": "record license or 'unknown'"})
    for text in _texts(entry):
        for pat in INJECTION_PATTERNS:
            if re.search(pat, text, flags=re.IGNORECASE):
                findings.append({"id": "prompt_injection", "severity": "blocker",
                                 "problem": f"prompt-injection pattern in entry text: {pat}",
                                 "requiredFix": "remove instruction-like content; quote the source instead"})
                break
    if source == "user_file":
        detail = entry.get("source_detail") or {}
        raw = detail.get("path") or detail.get("source_path")
        if not raw:
            findings.append({"id": "missing_source_path", "severity": "blocker",
                             "problem": "user_file entry has no source path",
                             "requiredFix": "import the file first (pointer with path/sha256)"})
        else:
            p = Path(raw)
            if not p.exists():
                findings.append({"id": "source_missing", "severity": "blocker",
                                 "problem": f"source file is gone: {p}",
                                 "requiredFix": "restore the file or re-import it"})
            elif p.suffix.lower() in FORBIDDEN_EXT:
                findings.append({"id": "unsupported_format", "severity": "blocker",
                                 "problem": "PDF user files are not supported (R25.5)",
                                 "requiredFix": "convert to text/markdown first"})
            elif detail.get("sha256"):
                try:
                    actual = sha256_file(p)
                except OSError as exc:  # noqa: BLE001
                    findings.append({"id": "source_unreadable", "severity": "blocker",
                                     "problem": f"cannot read source: {exc}",
                                     "requiredFix": "check file permissions"})
                else:
                    if actual != detail["sha256"]:
                        findings.append({"id": "source_changed", "severity": "blocker",
                                         "problem": "source file hash changed since import",
                                         "requiredFix": "re-import or update the pointer"})
    return findings


class OverlayStore:
    """Versioned overlay packs under ``<knowledge_root>/overlays/<pack_id>``."""

    def __init__(self, knowledge_root: str | Path):
        self.knowledge_root = Path(knowledge_root)
        self.root = self.knowledge_root / "overlays"

    # ---- paths ---------------------------------------------------------
    def pack_dir(self, pack_id: str) -> Path:
        return self.root / _safe_pack_id(pack_id)

    def pointer_path(self, pack_id: str) -> Path:
        return self.pack_dir(pack_id) / "pack.json"

    def version_dir(self, pack_id: str, version: int) -> Path:
        return self.pack_dir(pack_id) / "versions" / f"v{int(version):04d}"

    def snapshot_dir(self, pack_id: str) -> Path:
        return self.pack_dir(pack_id) / "snapshots"

    # ---- read ----------------------------------------------------------
    def exists(self, pack_id: str) -> bool:
        return self.pointer_path(pack_id).exists() or self.pack_dir(pack_id).is_dir()

    def meta(self, pack_id: str) -> dict | None:
        return load_json(self.pointer_path(pack_id))

    def list_packs(self) -> list[dict]:
        if not self.root.exists():
            return []
        out = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            pointer = load_json(d / "pack.json")
            if pointer is None:
                # legacy flat overlay without a pointer: still readable
                if (d / "evidence.jsonl").exists() or (d / "rules.jsonl").exists():
                    pointer = {"schema": OVERLAY_SCHEMA, "pack_id": d.name,
                               "current_version": 0, "versions": []}
                else:
                    continue
            pointer.setdefault("pack_id", d.name)
            out.append(pointer)
        return out

    def _read_flat(self, pack_id: str) -> tuple[list[dict], list[dict], list[dict]]:
        d = self.pack_dir(pack_id)
        entries = []
        for fname, kind in (("evidence.jsonl", "evidence"), ("rules.jsonl", "rules")):
            for row in read_jsonl(d / fname):
                row = dict(row)
                row["_kind"] = kind
                entries.append(row)
        notes = read_jsonl(d / "notes.jsonl")
        files = load_json(d / "files.json", []) or []
        return entries, notes, files

    def load(self, pack_id: str) -> dict:
        """Load the current version (read-only)."""
        pack_id = _safe_pack_id(pack_id)
        pointer = load_json(self.pointer_path(pack_id))
        if pointer is not None:
            version = int(pointer.get("current_version") or 0)
            vdir = self.version_dir(pack_id, version)
            if not vdir.is_dir():
                raise AsaError("F-042", f"overlay pack {pack_id} version dir missing: {vdir}")
            entries = []
            for fname, kind in (("evidence.jsonl", "evidence"), ("rules.jsonl", "rules")):
                for row in read_jsonl(vdir / fname):
                    row = dict(row)
                    row["_kind"] = kind
                    entries.append(row)
            notes = read_jsonl(vdir / "notes.jsonl")
            files = load_json(vdir / "files.json", []) or []
            manifest = load_json(vdir / "MANIFEST.json", {}) or {}
            meta = dict(pointer)
            meta["version_meta"] = load_json(vdir / "pack.json", {}) or {}
            return {"pack": meta, "version": version, "dir": vdir, "entries": entries,
                    "notes": notes, "files": files, "content_hash": manifest.get("content_hash")}
        if self.pack_dir(pack_id).is_dir():
            entries, notes, files = self._read_flat(pack_id)
            return {"pack": {"pack_id": pack_id, "schema": OVERLAY_SCHEMA, "current_version": 0},
                    "version": 0, "dir": self.pack_dir(pack_id), "entries": entries,
                    "notes": notes, "files": files, "content_hash": None}
        raise AsaError("F-040", f"overlay pack not found: {pack_id}")

    def entry(self, pack_id: str, entry_id: str) -> dict | None:
        for e in self.load(pack_id)["entries"]:
            if e.get("id") == entry_id:
                return e
        return None

    def has(self, pack_id: str, entry_id: str) -> bool:
        return self.entry(pack_id, entry_id) is not None

    def usable(self, pack_id: str) -> list[dict]:
        return [e for e in self.load(pack_id)["entries"] if e.get("status") == "approved"]

    # ---- rollback (R25/R40 imports) ------------------------------------
    def rollback(self, pack_id: str, version: int, *, actor: str = "user",
                 reason: str | None = None) -> dict:
        """Point the overlay back to a published version; append-only, audited.

        Imported packs only carry the version they were exported from, so this
        makes an imported overlay version addressable again after later appends
        (no version directory is ever rewritten or deleted).
        """
        pack_id = _safe_pack_id(pack_id)
        pointer = load_json(self.pointer_path(pack_id))
        if pointer is None or "current_version" not in pointer:
            raise AsaError("F-001", f"overlay pack has no versioned history: {pack_id}")
        versions = {int(v["version"]): v for v in pointer.get("versions") or []}
        if int(version) not in versions:
            raise AsaError("F-001", f"unknown overlay version {version} for {pack_id}")
        target = versions[int(version)]
        old = int(pointer.get("current_version") or 0)
        if old == int(version):
            return {"pack_id": pack_id, "version": old, "unchanged": True,
                    "content_hash": target.get("content_hash")}
        vmeta = load_json(self.version_dir(pack_id, int(version)) / "pack.json", {}) or {}
        pointer["current_version"] = int(version)
        pointer["updated_at"] = now_iso()
        event = {"ts": pointer["updated_at"], "action": "rollback", "actor": actor,
                 "from_version": old, "to_version": int(version),
                 "reason": reason, "content_hash": target.get("content_hash")}
        pointer["rollbacks"] = list(pointer.get("rollbacks") or []) + [event]
        atomic_write_text(self.pointer_path(pack_id), json.dumps(pointer, ensure_ascii=False, indent=2) + "\n")
        with open(self.pack_dir(pack_id) / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        return {"pack_id": pack_id, "version": int(version),
                "version_str": str(vmeta.get("version", int(version))),
                "from_version": old, "content_hash": target.get("content_hash")}

    # ---- version writes ------------------------------------------------
    def _write_version(self, pack_id: str, entries: list[dict], notes: list[dict], files: list[dict],
                       *, action: str, actor: str, base_pack_id: str | None,
                       base_version: int | None, extra: dict | None = None) -> int:
        pack_id = _safe_pack_id(pack_id)
        pointer = load_json(self.pointer_path(pack_id), {}) or {}
        # Append-only numbering also has to stay valid after a rollback: use the
        # highest version ever published + 1, never a version directory that exists.
        known = [int(v.get("version", 0)) for v in pointer.get("versions") or []]
        version = max(known + [int(pointer.get("current_version") or 0)]) + 1
        vdir = self.version_dir(pack_id, version)
        if vdir.exists():
            raise AsaError("F-042", f"overlay version already exists: {vdir}")
        vdir.mkdir(parents=True, exist_ok=False)
        clean = [_strip_internal(e) for e in entries]
        evidence = [e for e in clean if _entry_kind(e) == "evidence"]
        rules = [e for e in clean if _entry_kind(e) == "rules"]
        payload = {
            "evidence.jsonl": jsonl_text(evidence),
            "rules.jsonl": jsonl_text(rules),
            "notes.jsonl": jsonl_text(notes),
            "files.json": json.dumps(files, ensure_ascii=False, indent=2, sort_keys=True),
        }
        for name, text in payload.items():
            atomic_write_text(vdir / name, text)
        chash = content_hash(payload)
        created = now_iso()
        vmeta = {
            "schema": OVERLAY_SCHEMA,
            "pack_id": pack_id,
            "version": version,
            "created_at": created,
            "action": action,
            "actor": actor,
            "base_pack_id": base_pack_id if base_pack_id is not None else pointer.get("base_pack_id"),
            "base_version": base_version if base_version is not None else pointer.get("base_version"),
            "counts": {"evidence": len(evidence), "rules": len(rules),
                       "notes": len(notes), "files": len(files),
                       "approved": sum(1 for e in clean if e.get("status") == "approved")},
            "content_hash": chash,
        }
        if extra:
            vmeta.update(extra)
        atomic_write_text(vdir / "pack.json", json.dumps(vmeta, ensure_ascii=False, indent=2) + "\n")
        manifest = {
            "schema": OVERLAY_SCHEMA,
            "content_hash": chash,
            "created_at": created,
            "files": [{"name": name, "sha256": sha256_bytes(text.encode()), "bytes": len(text.encode())}
                      for name, text in sorted(payload.items())],
        }
        atomic_write_text(vdir / "MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        versions = list(pointer.get("versions") or [])
        versions.append({"version": version, "dir": f"versions/v{version:04d}",
                         "content_hash": chash, "created_at": created,
                         "action": action, "actor": actor})
        new_pointer = {
            "schema": OVERLAY_SCHEMA,
            "pack_id": pack_id,
            "title": pointer.get("title") or f"overlay {pack_id}",
            "created_at": pointer.get("created_at") or created,
            "updated_at": created,
            "base_pack_id": vmeta.get("base_pack_id"),
            "base_version": vmeta.get("base_version"),
            "current_version": version,
            "versions": versions,
            "promotions": list(pointer.get("promotions") or []),
        }
        if extra:
            for key, val in extra.items():
                if key not in new_pointer:
                    new_pointer[key] = val
        atomic_write_text(self.pointer_path(pack_id), json.dumps(new_pointer, ensure_ascii=False, indent=2) + "\n")
        return version

    # ---- drafts --------------------------------------------------------
    def add_drafts(self, pack_id: str, entries: list[dict], *, source: str | None = None,
                   actor: str = "agent", base_pack_id: str | None = None,
                   base_version: int | None = None, base_ids=None,
                   notes: list[dict] | None = None, files: list[dict] | None = None,
                   strict: bool = False) -> dict:
        """Append one or more entries as one new overlay version."""
        if not entries:
            raise AsaError("F-001", "no overlay entries to append")
        state = self.load(pack_id) if self.exists(pack_id) else {
            "entries": [], "notes": [], "files": [], "pack": {}, "version": 0}
        existing_ids = {e.get("id") for e in state["entries"] if e.get("id")}
        base_ids = set(base_ids or ())
        checked: list[dict] = []
        seen_new: set[str] = set()
        for raw in entries:
            entry = _strip_internal(dict(raw))
            src = source or entry.get("source") or "user_file"
            entry["source"] = src
            entry.setdefault("type", "evidence" if _entry_kind(entry) == "evidence" else "rule")
            entry["added_at"] = now_iso()
            entry["added_by"] = actor
            findings = scan_entry(entry)
            if entry.get("id") in existing_ids or entry.get("id") in seen_new:
                findings.append({"id": "duplicate_id", "severity": "blocker",
                                 "problem": f"overlay already has id {entry.get('id')}",
                                 "requiredFix": "use a new id"})
            if entry.get("id"):
                seen_new.add(entry["id"])
            if entry.get("id") in base_ids:
                entry["conflicts_with_base"] = True
                findings.append({"id": "shadows_base", "severity": "medium",
                                 "problem": "id already exists in the base pack; base wins (R25)",
                                 "requiredFix": "use a distinct overlay id if this is new evidence"})
            blockers = [f for f in findings if f["severity"] == "blocker"]
            entry["checks"] = {"checked_at": now_iso(), "findings": findings,
                               "ok": not blockers}
            entry["verify"] = {"rounds": [], "revisions": 0,
                               "verified_by": None, "verified_at": None}
            entry["status"] = "rejected" if blockers else "pending_review"
            if blockers:
                entry["reject_reason"] = "; ".join(f["id"] for f in blockers)
                if strict:
                    raise AsaError("F-042", f"overlay entry rejected by deterministic checks: {entry.get('id')}",
                                   {"findings": findings})
            checked.append(entry)
        version = self._write_version(
            pack_id, state["entries"] + checked,
            list(state.get("notes") or []) + list(notes or []),
            list(state.get("files") or []) + list(files or []),
            action="append", actor=actor,
            base_pack_id=base_pack_id, base_version=base_version,
            extra={"entry_ids": [e.get("id") for e in checked],
                   "source": source or checked[0].get("source")},
        )
        return {"version": version, "entries": checked}

    def add_draft(self, pack_id: str, entry: dict, **kwargs) -> dict:
        return self.add_drafts(pack_id, [entry], **kwargs)["entries"][0]

    def add_notes(self, pack_id: str, notes: list[dict], *, actor: str = "agent") -> int:
        state = self.load(pack_id)
        return self._write_version(
            pack_id, state["entries"], list(state["notes"]) + list(notes), state["files"],
            action="note", actor=actor, base_pack_id=state["pack"].get("base_pack_id"),
            base_version=state["pack"].get("base_version"),
        )

    # ---- verification --------------------------------------------------
    def record_verdict(self, pack_id: str, entry_id: str, verdict: str, *,
                       findings: list[dict] | None = None, auditor: str = "evidence_auditor",
                       note: str | None = None) -> dict:
        """Record an Evidence Auditor verdict; returns the updated entry."""
        if verdict not in {"pass", "needs_revision", "reject"}:
            raise AsaError("F-001", f"invalid audit verdict: {verdict}")
        state = self.load(pack_id)
        entries = [dict(e) for e in state["entries"]]
        target = next((e for e in entries if e.get("id") == entry_id), None)
        if target is None:
            raise AsaError("F-040", f"overlay entry not found: {entry_id}")
        if target.get("status") == "rejected":
            raise AsaError("F-042", f"entry is already rejected: {entry_id}")
        verify = dict(target.get("verify") or {"rounds": [], "revisions": 0})
        rounds = list(verify.get("rounds") or [])
        rounds.append({"ts": now_iso(), "verdict": verdict, "auditor": auditor,
                       "findings": list(findings or []), "note": note})
        verify["rounds"] = rounds
        revisions = int(verify.get("revisions") or 0)
        if verdict == "pass":
            target["status"] = "approved"
            target["reject_reason"] = None
            verify["verified_by"] = auditor
            verify["verified_at"] = now_iso()
        elif verdict == "reject":
            target["status"] = "rejected"
            target["reject_reason"] = "auditor_reject"
        else:
            revisions += 1
            verify["revisions"] = revisions
            if revisions > MAX_VERIFY_ROUNDS:
                target["status"] = "rejected"
                target["reject_reason"] = "revision_exhausted"
            else:
                target["status"] = "needs_revision"
        target["verify"] = verify
        version = self._write_version(
            pack_id, entries, state["notes"], state["files"],
            action="verify", actor=auditor,
            base_pack_id=state["pack"].get("base_pack_id"),
            base_version=state["pack"].get("base_version"),
            extra={"entry_id": entry_id, "verdict": verdict, "revisions": revisions},
        )
        return {"entry": target, "version": version}

    def revise(self, pack_id: str, entry_id: str, patch: dict, *, actor: str = "agent") -> dict:
        """Apply a revision to a needs_revision/draft entry and queue it for review."""
        allowed = {"statement", "citation", "title", "key_info", "evidence_grade",
                   "license", "notes", "summary", "applies_when", "recommend",
                   "evidence_refs", "identifiers", "source_detail"}
        bad = set(patch) - allowed
        if bad:
            raise AsaError("F-001", f"fields not revisable: {sorted(bad)}")
        state = self.load(pack_id)
        entries = [dict(e) for e in state["entries"]]
        target = next((e for e in entries if e.get("id") == entry_id), None)
        if target is None:
            raise AsaError("F-040", f"overlay entry not found: {entry_id}")
        if target.get("status") not in {"draft", "needs_revision", "pending_review"}:
            raise AsaError("F-042", f"entry cannot be revised in status {target.get('status')}")
        target.update(patch)
        findings = scan_entry(target)
        blockers = [f for f in findings if f["severity"] == "blocker"]
        target["checks"] = {"checked_at": now_iso(), "findings": findings, "ok": not blockers}
        target["status"] = "rejected" if blockers else "pending_review"
        if blockers:
            target["reject_reason"] = "; ".join(f["id"] for f in blockers)
        version = self._write_version(
            pack_id, entries, state["notes"], state["files"],
            action="revise", actor=actor,
            base_pack_id=state["pack"].get("base_pack_id"),
            base_version=state["pack"].get("base_version"),
            extra={"entry_id": entry_id},
        )
        return {"entry": target, "version": version}

    # ---- user file imports (pointers + optional snapshot) --------------
    def import_user_file(self, pack_id: str, path: str | Path, *, entry: dict | None = None,
                         snapshot: bool = False, actor: str = "user",
                         max_snapshot_bytes: int = MAX_SNAPSHOT_BYTES,
                         base_pack_id: str | None = None,
                         base_version: int | None = None) -> dict:
        src = Path(path).expanduser()
        if not src.exists():
            raise AsaError("F-070", f"user file not found: {src}")
        if not src.is_file():
            raise AsaError("F-070", f"not a regular file: {src}")
        ext = src.suffix.lower()
        if ext in FORBIDDEN_EXT:
            raise AsaError("F-070", "PDF user files are not supported (R25.5)")
        if ext and ext not in TEXT_EXT:
            raise AsaError("F-070", f"unsupported user file type: {ext or '<none>'}")
        size = src.stat().st_size
        digest = sha256_file(src)
        excerpt = ""
        try:
            with open(src, "r", encoding="utf-8", errors="ignore") as fh:
                excerpt = fh.read(2000)
        except OSError:
            excerpt = ""
        snap_rel = None
        if snapshot:
            if size > int(max_snapshot_bytes):
                raise AsaError("F-070", f"snapshot exceeds {max_snapshot_bytes} bytes; keep the pointer instead")
            target = self.snapshot_dir(pack_id) / f"{digest[:12]}-{src.name}"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".tmp")
                shutil.copyfile(src, tmp)
                tmp.replace(target)
            # POSIX separators: this value is persisted inside pack manifests
            # and must be stable across platforms (Windows would emit "\\").
            snap_rel = target.relative_to(self.knowledge_root).as_posix()
        pointer = {
            "name": src.name,
            "source_path": str(src.resolve()),
            "size": size,
            "sha256": digest,
            "snapshot": bool(snapshot),
            "snapshot_path": snap_rel,
            "kind": ext.lstrip("."),
            "excerpt": excerpt,
            "imported_at": now_iso(),
            "imported_by": actor,
        }
        state = self.load(pack_id) if self.exists(pack_id) else {
            "entries": [], "notes": [], "files": [], "pack": {}, "version": 0}
        existing_files = list(state["files"])
        new_files = []
        draft = None
        if not any(f.get("sha256") == digest and f.get("name") == src.name for f in existing_files):
            new_files = [pointer]
        if entry is not None:
            e = _strip_internal(dict(entry))
            e.setdefault("source", "user_file")
            e["source_detail"] = dict(e.get("source_detail") or {}, **pointer)
            if excerpt:
                ki = dict(e.get("key_info") or {})
                ki.setdefault("excerpt", excerpt[:1000])
                e["key_info"] = ki
            res = self.add_drafts(
                pack_id, [e], source="user_file", actor=actor,
                base_pack_id=base_pack_id, base_version=base_version,
                files=new_files,
            )
            draft = res["entries"][0]
            version = res["version"]
        else:
            version = self._write_version(
                pack_id, state["entries"], state["notes"], existing_files + new_files,
                action="import_file", actor=actor,
                base_pack_id=base_pack_id, base_version=base_version,
                extra={"file": src.name, "sha256": digest, "snapshot": bool(snapshot)},
            )
        return {"version": version, "pointer": pointer, "entry": draft}

    def check_pointers(self, pack_id: str) -> dict:
        """Re-hash user-file pointers; report missing/changed sources (never moves them)."""
        state = self.load(pack_id)
        ok, missing, changed = [], [], []
        for f in state["files"]:
            src = Path(f.get("source_path") or "")
            if not src.exists():
                missing.append({"name": f.get("name"), "path": str(src)})
                continue
            try:
                actual = sha256_file(src)
            except OSError as exc:  # noqa: BLE001
                missing.append({"name": f.get("name"), "path": str(src), "error": str(exc)})
                continue
            if f.get("sha256") and actual != f["sha256"]:
                changed.append({"name": f.get("name"), "path": str(src),
                                "expected": f["sha256"], "actual": actual})
            else:
                ok.append({"name": f.get("name"), "path": str(src)})
        return {"pack_id": pack_id, "version": state["version"], "ok": ok,
                "missing": missing, "changed": changed,
                "all_ok": not missing and not changed}

    # ---- provenance ----------------------------------------------------
    def mark_promoted(self, pack_id: str, *, base_pack_id: str, base_version: int,
                      actor: str = "user", note: str | None = None) -> dict:
        pointer = load_json(self.pointer_path(pack_id))
        if pointer is None:
            raise AsaError("F-040", f"overlay pack not found: {pack_id}")
        promotions = list(pointer.get("promotions") or [])
        promotions.append({"ts": now_iso(), "base_pack_id": base_pack_id,
                           "base_version": base_version, "actor": actor, "note": note})
        pointer["promotions"] = promotions
        pointer["updated_at"] = now_iso()
        atomic_write_text(self.pointer_path(pack_id), json.dumps(pointer, ensure_ascii=False, indent=2) + "\n")
        return pointer
