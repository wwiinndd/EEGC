"""Versioned base knowledge packs and promotion/rollback (R25/R74).

Layout (new, versioned)::

    <knowledge_root>/packs/<pack_id>/
        pack.json                 # pointer: current_version + versions[]
        versions/v0001/           # immutable snapshot
            pack.json / evidence.jsonl / rules.jsonl
            primitives.json / task_families.json / notes.jsonl / MANIFEST.json
        history.jsonl             # promote / rollback audit trail

Legacy flat packs (``pack.json`` + ``evidence.jsonl`` at the pack root) are still
readable; the first publish migrates the flat payload into ``versions/v0001`` and
keeps the legacy files untouched.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .errors import AsaError
from .overlay import (
    atomic_write_text,
    content_hash,
    jsonl_text,
    load_json,
    now_iso,
    read_jsonl,
    sha256_bytes,
    _entry_kind,
    _safe_pack_id,
    _strip_internal,
)

BASE_SCHEMA = "asa.knowledge-pack/v1"


def _bump_semver(value: str | None) -> str:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)$", str(value or ""))
    if not m:
        return "1.0.0"
    return f"{m.group(1)}.{m.group(2)}.{int(m.group(3)) + 1}"


def _append_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)


class BasePackStore:
    def __init__(self, knowledge_root: str | Path):
        self.knowledge_root = Path(knowledge_root)
        self.root = self.knowledge_root / "packs"

    # ---- paths ---------------------------------------------------------
    def pack_dir(self, pack_id: str) -> Path:
        return self.root / _safe_pack_id(pack_id)

    def pointer_path(self, pack_id: str) -> Path:
        return self.pack_dir(pack_id) / "pack.json"

    def version_dir(self, pack_id: str, version: int) -> Path:
        return self.pack_dir(pack_id) / "versions" / f"v{int(version):04d}"

    def exists(self, pack_id: str) -> bool:
        return self.pack_dir(pack_id).is_dir()

    # ---- read ----------------------------------------------------------
    def pointer(self, pack_id: str) -> dict | None:
        return load_json(self.pointer_path(pack_id))

    def list_packs(self) -> list[dict]:
        if not self.root.exists():
            return []
        out = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            ptr = self.pointer(d.name)
            if ptr is None:
                continue
            if "current_version" not in ptr:
                # legacy flat pack: expose a synthesized pointer
                ptr = dict(ptr)
                ptr.update({"pack_id": ptr.get("pack_id") or d.name, "current_version": 0,
                            "version": ptr.get("version") or "0.1.0", "versions": []})
            out.append(ptr)
        return out

    def versions(self, pack_id: str) -> list[dict]:
        ptr = self.pointer(pack_id)
        if ptr and isinstance(ptr.get("versions"), list) and ptr["versions"]:
            return list(ptr["versions"])
        return [{"version": 0, "dir": ".", "action": "legacy-flat",
                 "content_hash": None, "created_at": None}]

    def _read_flat(self, pack_id: str) -> dict:
        d = self.pack_dir(pack_id)
        entries = []
        for fname, kind in (("evidence.jsonl", "evidence"), ("rules.jsonl", "rules")):
            for row in read_jsonl(d / fname):
                row = dict(row)
                row["_kind"] = kind
                entries.append(row)
        return {
            "entries": entries,
            "notes": read_jsonl(d / "notes.jsonl"),
            "primitives": load_json(d / "primitives.json"),
            "task_families": load_json(d / "task_families.json"),
            "pack": load_json(d / "pack.json", {}) or {},
        }

    def _read_version(self, vdir: Path, pack_id: str, version: int) -> dict:
        entries = []
        for fname, kind in (("evidence.jsonl", "evidence"), ("rules.jsonl", "rules")):
            for row in read_jsonl(vdir / fname):
                row = dict(row)
                row["_kind"] = kind
                entries.append(row)
        manifest = load_json(vdir / "MANIFEST.json", {}) or {}
        return {
            "entries": entries,
            "notes": read_jsonl(vdir / "notes.jsonl"),
            "primitives": load_json(vdir / "primitives.json"),
            "task_families": load_json(vdir / "task_families.json"),
            "pack": load_json(vdir / "pack.json", {}) or {},
            "content_hash": manifest.get("content_hash"),
        }

    def load(self, pack_id: str) -> dict:
        """Load the *current* version of a base pack (read-only)."""
        pack_id = _safe_pack_id(pack_id)
        ptr = self.pointer(pack_id)
        if not self.exists(pack_id):
            raise AsaError("F-040", f"knowledge pack not found: {pack_id}")
        if ptr is not None and "current_version" in ptr:
            version = int(ptr["current_version"])
            vdir = self.version_dir(pack_id, version)
            if not vdir.is_dir():
                raise AsaError("F-042", f"base pack {pack_id} version dir missing: {vdir}")
            data = self._read_version(vdir, pack_id, version)
            data["pack"] = {**ptr, **data["pack"]}
            data["version"] = version
            data["dir"] = vdir
            return data
        data = self._read_flat(pack_id)
        data["version"] = 0
        data["dir"] = self.pack_dir(pack_id)
        data["pack"] = {"pack_id": pack_id, **data["pack"], "current_version": 0}
        data["content_hash"] = None
        return data

    def history(self, pack_id: str) -> list[dict]:
        return read_jsonl(self.pack_dir(pack_id) / "history.jsonl")

    # ---- writes --------------------------------------------------------
    def _write_version(self, pack_id: str, data: dict, *, action: str, actor: str,
                       note: str | None = None, extra: dict | None = None) -> int:
        pack_id = _safe_pack_id(pack_id)
        ptr = self.pointer(pack_id)
        if ptr is None and self.exists(pack_id):
            # legacy flat pack: snapshot it as v0001 first (never rewrite the flat files)
            flat = self._read_flat(pack_id)
            if flat["entries"] or flat["notes"] or flat["primitives"] or flat["task_families"]:
                self._create_version(pack_id, flat, version=1, action="migrate",
                                     actor="system", note="legacy flat pack migrated",
                                     pointer=None, extra={"migrated_from": "flat"})
                ptr = self.pointer(pack_id)
        current = int((ptr or {}).get("current_version") or 0)
        version = current + 1
        self._create_version(pack_id, data, version=version, action=action, actor=actor,
                             note=note, pointer=ptr, extra=extra)
        return version

    def _create_version(self, pack_id: str, data: dict, *, version: int, action: str,
                        actor: str, note: str | None, pointer: dict | None,
                        extra: dict | None = None) -> dict:
        pdir = self.pack_dir(pack_id)
        vdir = self.version_dir(pack_id, version)
        if vdir.exists():
            raise AsaError("F-042", f"base pack version already exists: {vdir}")
        vdir.mkdir(parents=True, exist_ok=False)
        entries = [_strip_internal(e) for e in data.get("entries") or []]
        evidence = [e for e in entries if _entry_kind(e) == "evidence"]
        rules = [e for e in entries if _entry_kind(e) == "rules"]
        payload = {
            "evidence.jsonl": jsonl_text(evidence),
            "rules.jsonl": jsonl_text(rules),
            "notes.jsonl": jsonl_text(list(data.get("notes") or [])),
        }
        primitives = data.get("primitives")
        if primitives is not None:
            payload["primitives.json"] = json.dumps(primitives, ensure_ascii=False, indent=2, sort_keys=True)
        families = data.get("task_families")
        if families is not None:
            payload["task_families.json"] = json.dumps(families, ensure_ascii=False, indent=2, sort_keys=True)
        for name, text in payload.items():
            atomic_write_text(vdir / name, text)
        chash = content_hash(payload)
        created = now_iso()
        legacy_version = (pointer or {}).get("version") or (data.get("pack") or {}).get("version")
        version_str = _bump_semver(str(legacy_version)) if version > 1 else (legacy_version or "0.1.0")
        vmeta = {
            "schema": BASE_SCHEMA,
            "pack_id": pack_id,
            "title": (data.get("pack") or {}).get("title") or (pointer or {}).get("title") or pack_id,
            "version": version_str,
            "current_version": version,
            "created_at": created,
            "action": action,
            "actor": actor,
            "note": note,
            "license": (data.get("pack") or {}).get("license") or (pointer or {}).get("license"),
            "sources": (data.get("pack") or {}).get("sources") or (pointer or {}).get("sources") or [],
            "counts": {"evidence": len(evidence), "rules": len(rules),
                       "notes": len(list(data.get("notes") or []))},
            "content_hash": chash,
        }
        if extra:
            vmeta.update(extra)
        atomic_write_text(vdir / "pack.json", json.dumps(vmeta, ensure_ascii=False, indent=2) + "\n")
        manifest = {
            "schema": BASE_SCHEMA,
            "content_hash": chash,
            "created_at": created,
            "files": [{"name": name, "sha256": sha256_bytes(text.encode()), "bytes": len(text.encode())}
                      for name, text in sorted(payload.items())],
        }
        atomic_write_text(vdir / "MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        versions = list((pointer or {}).get("versions") or [])
        versions.append({"version": version, "dir": f"versions/v{version:04d}",
                         "content_hash": chash, "created_at": created,
                         "action": action, "actor": actor, "note": note})
        new_pointer = {
            "schema": BASE_SCHEMA,
            "pack_id": pack_id,
            "title": vmeta["title"],
            "license": vmeta["license"],
            "sources": vmeta["sources"],
            "current_version": version,
            "version": version_str,
            "created_at": (pointer or {}).get("created_at") or created,
            "updated_at": created,
            "versions": versions,
        }
        atomic_write_text(self.pointer_path(pack_id), json.dumps(new_pointer, ensure_ascii=False, indent=2) + "\n")
        _append_text(pdir / "history.jsonl", json.dumps({
            "ts": created, "action": action, "actor": actor, "version": version,
            "version_str": version_str, "content_hash": chash, "note": note,
        }, ensure_ascii=False, sort_keys=True) + "\n")
        return {"version": version, "version_str": version_str, "content_hash": chash,
                "counts": vmeta["counts"]}

    def publish(self, pack_id: str, *, entries: list[dict] | None = None,
                notes: list[dict] | None = None, primitives=None, task_families=None,
                title: str | None = None, license: str | None = None,
                actor: str = "user", note: str | None = None) -> dict:
        if self.exists(pack_id):
            state = self.load(pack_id)
        else:
            state = {"entries": [], "notes": [], "primitives": None,
                     "task_families": None, "pack": {}}
        data = {
            "entries": state["entries"] if entries is None else entries,
            "notes": state["notes"] if notes is None else notes,
            "primitives": state["primitives"] if primitives is None else primitives,
            "task_families": state["task_families"] if task_families is None else task_families,
            "pack": dict(state.get("pack") or {},
                         title=title or (state.get("pack") or {}).get("title"),
                         license=license or (state.get("pack") or {}).get("license")),
        }
        return self._write_version(pack_id, data, action="publish", actor=actor, note=note)

    # ---- promotion / rollback (R74) ------------------------------------
    def promote(self, overlay_store, overlay_pack_id: str, *, target_pack_id: str | None = None,
                actor: str = "user", approved_by: str | None = None,
                auto_approve: bool = False, note: str | None = None) -> dict:
        """Promote approved overlay entries into a new base pack version.

        Promotion is *not* automatic (R69/R74): either a human approver or the
        explicit ``auto_approve`` switch is required.
        """
        if not approved_by and not auto_approve:
            raise AsaError("F-003", "promoting knowledge to a base pack needs approval (R74)")
        ov = overlay_store.load(overlay_pack_id)
        approved = [e for e in ov["entries"] if e.get("status") == "approved"]
        if not approved:
            raise AsaError("F-040", f"overlay {overlay_pack_id} has no approved entries to promote")
        target = target_pack_id or ov["pack"].get("base_pack_id") or overlay_pack_id
        if self.exists(target):
            base = self.load(target)
        else:
            base = {"entries": [], "notes": [], "primitives": None,
                    "task_families": None, "pack": {}}
        base_ids = {e.get("id") for e in base["entries"]}
        appended, skipped = [], []
        for e in approved:
            if e.get("id") in base_ids:
                skipped.append(e.get("id"))
                continue
            clean = _strip_internal(dict(e))
            clean.pop("checks", None)
            clean["promoted_from"] = {"overlay_pack": overlay_pack_id,
                                      "overlay_version": ov["version"], "at": now_iso()}
            appended.append(clean)
        data = {
            "entries": base["entries"] + appended,
            "notes": base["notes"] + [n for n in ov["notes"] if n.get("status") in (None, "approved")],
            "primitives": base.get("primitives"),
            "task_families": base.get("task_families"),
            "pack": base.get("pack") or {},
        }
        extra = {"overlay_pack": overlay_pack_id, "overlay_version": ov["version"],
                 "promoted": [e.get("id") for e in appended], "skipped": skipped,
                 "approval": {"approved_by": approved_by, "auto": bool(auto_approve)}}
        version = self._write_version(target, data, action="promote",
                                      actor=approved_by or actor, note=note, extra=extra)
        ptr = self.pointer(target) or {}
        vinfo = next((v for v in ptr.get("versions") or [] if int(v.get("version", -1)) == version), {})
        overlay_store.mark_promoted(overlay_pack_id, base_pack_id=target,
                                    base_version=version,
                                    actor=approved_by or actor, note=note)
        return {"pack_id": target, "version": version,
                "version_str": ptr.get("version"),
                "content_hash": vinfo.get("content_hash"),
                "promoted": extra["promoted"], "skipped": skipped}

    def rollback(self, pack_id: str, version: int, *, actor: str = "user",
                 reason: str | None = None) -> dict:
        """Point the pack back to a published version; audit it in history.jsonl."""
        ptr = self.pointer(pack_id)
        if ptr is None or "current_version" not in ptr:
            raise AsaError("F-001", f"pack has no versioned history: {pack_id}")
        versions = {int(v["version"]): v for v in ptr.get("versions") or []}
        if int(version) not in versions:
            raise AsaError("F-001", f"unknown pack version {version} for {pack_id}")
        target = versions[int(version)]
        old = int(ptr.get("current_version") or 0)
        if old == int(version):
            return {"pack_id": pack_id, "version": old, "unchanged": True,
                    "content_hash": target.get("content_hash")}
        vmeta = load_json(self.version_dir(pack_id, int(version)) / "pack.json", {}) or {}
        ptr["current_version"] = int(version)
        ptr["version"] = vmeta.get("version") or ptr.get("version")
        ptr["updated_at"] = now_iso()
        atomic_write_text(self.pointer_path(pack_id), json.dumps(ptr, ensure_ascii=False, indent=2) + "\n")
        event = {"ts": ptr["updated_at"], "action": "rollback", "actor": actor,
                 "from_version": old, "to_version": int(version),
                 "reason": reason, "content_hash": target.get("content_hash")}
        _append_text(self.pack_dir(pack_id) / "history.jsonl",
                     json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        return {"pack_id": pack_id, "version": int(version),
                "version_str": vmeta.get("version"), "from_version": old,
                "content_hash": target.get("content_hash")}
