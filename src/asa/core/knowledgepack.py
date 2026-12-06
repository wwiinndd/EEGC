"""Knowledge pack export / import with MANIFEST + per-file sha256 + license (R25/R40).

Base and overlay packs are already versioned, append-only stores (``basepack.py`` /
``overlay.py``).  This module makes one immutable *pack version* portable:

* ``export_knowledge_pack`` writes a zip (or directory) with::

      MANIFEST.json                 # outer manifest: pack id/version/license/provenance
      pack/<version payload files>  # pack.json, evidence.jsonl, ..., MANIFEST.json

  The outer ``MANIFEST.json`` records ``size`` + ``sha256`` for every payload file,
  the pack version's ``content_hash``, pack/layer identity, license and provenance
  (source root, version record, base history / overlay promotion trail).  An
  existing export target is never overwritten (``F-001``), matching ``assetpack``.

* ``import_knowledge_pack`` accepts a zip or directory, verifies the outer
  MANIFEST, every file hash/size, the recomputed ``content_hash`` and the inner
  ``MANIFEST.json``, then atomically renames a fully written pack directory into
  ``<knowledge_root>/{packs,overlays}/<pack_id>/``.  Nothing is ever rewritten in
  an existing pack: a clashing id is imported as ``<id>-v2`` (asset import
  semantics) or rejected with ``F-042`` when ``on_conflict="reject"``.  Missing
  files / hash mismatch / traversal / malformed manifests are rejected with the
  existing codes (``F-002``/``F-070``/``F-042``).

The imported version keeps its original version number and its payload files stay
byte-identical (round-trip); the pointer ``pack.json`` (``current_version`` +
``versions[]``) is synthesized next to it so ``KnowledgeBase`` can read/search it
and ``BasePackStore.rollback`` / ``OverlayStore.rollback`` work on it.
"""
from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from .basepack import BASE_SCHEMA, BasePackStore
from .errors import AsaError
from .hashing import sha256_canonical, write_json_atomic
from .overlay import (
    OVERLAY_SCHEMA,
    OverlayStore,
    content_hash,
    sha256_bytes,
)

EXPORT_SCHEMA = "asa.knowledge-export/v1"
MANIFEST_NAME = "MANIFEST.json"
PAYLOAD_DIR = "pack"
LAYERS = ("base", "overlay")
#: Files that make up a legacy flat pack (no ``versions/`` directory yet).
LEGACY_FILES = ("pack.json", "evidence.jsonl", "rules.jsonl", "notes.jsonl",
                "files.json", "primitives.json", "task_families.json")
TMP_PREFIX = ".tmp-knowledge-import-"
#: ``pack.json`` is version metadata and the inner MANIFEST stores hashes, so the
#: version ``content_hash`` covers only the append-only payload files.
HASH_EXCLUDE = ("pack.json", MANIFEST_NAME)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _store(layer: str, knowledge_root: str | Path):
    if layer not in LAYERS:
        raise AsaError("F-001", f"invalid knowledge layer: {layer!r}",
                       {"reason": "INPUT_INVALID"})
    if layer == "base":
        return BasePackStore(knowledge_root), "packs"
    return OverlayStore(knowledge_root), "overlays"


def _safe_rel(path: str) -> Path:
    pure = Path(path)
    if not path or pure.is_absolute() or ".." in pure.parts or pure.parts[0] == "":
        raise AsaError("F-070", f"unsafe path in knowledge manifest: {path!r}",
                       {"reason": "IMPORT_INVALID"})
    return pure


def _payload_files(src_dir: Path, *, legacy: bool,
                   virtual: dict[str, bytes] | None = None) -> list[dict]:
    """List ``(relative posix path, size/bytes, sha256)`` for one version payload.

    ``virtual`` carries a synthesized ``pack.json`` for legacy flat packs that
    never had one (overlay packs written before versioning) so the exported zip
    is exactly the payload the importer will recreate.
    """
    virtual = virtual or {}
    if legacy:
        names = [name for name in LEGACY_FILES
                 if (src_dir / name).is_file() or name in virtual]
    else:
        names = [p.relative_to(src_dir).as_posix() for p in sorted(src_dir.rglob("*"))
                 if p.is_file() and not p.is_symlink()]
        names += [name for name in virtual if name not in names]
    files = []
    for rel in names:
        if rel.endswith(".tmp"):
            continue
        data = virtual[rel] if rel in virtual else (src_dir / rel).read_bytes()
        files.append({"path": rel, "size": len(data), "bytes": len(data),
                      "sha256": sha256_bytes(data)})
    files.sort(key=lambda entry: entry["path"])
    return files


def _read_payload_texts(src_dir: Path, files: list[dict], *, skip_manifest: bool = True,
                        virtual: dict[str, bytes] | None = None) -> dict[str, str]:
    virtual = virtual or {}
    texts = {}
    for entry in files:
        rel = entry["path"]
        if skip_manifest and rel == MANIFEST_NAME:
            continue
        try:
            data = virtual[rel] if rel in virtual else (src_dir / rel).read_bytes()
            texts[rel] = data.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:  # noqa: BLE001
            raise AsaError("F-070", f"knowledge payload is not UTF-8 text: {rel}: {exc}",
                           {"reason": "IMPORT_INVALID", "path": rel}) from exc
    return texts


def _hash_texts(texts: dict[str, str]) -> str:
    return content_hash({k: v for k, v in texts.items() if k not in HASH_EXCLUDE})


def _payload_hash(src_dir: Path, files: list[dict],
                  virtual: dict[str, bytes] | None = None) -> str:
    return _hash_texts(_read_payload_texts(src_dir, files, skip_manifest=True,
                                           virtual=virtual))


def _pack_version(pack_json: dict, layer: str, fallback: int | None = None) -> int | None:
    raw = pack_json.get("current_version")
    if raw is None:
        raw = pack_json.get("version")
        if isinstance(raw, str):
            raw = fallback
    try:
        return int(raw) if raw is not None else fallback
    except (TypeError, ValueError):
        return fallback


def _version_label(version: int, pack_json: dict, layer: str) -> str:
    if layer == "base":
        label = pack_json.get("version")
        if isinstance(label, str) and label.strip():
            return label.strip()
    return str(version)


def _zip_target(dest: Path, pack_id: str, label: str) -> Path:
    if dest.suffix.lower() == ".zip":
        return dest
    if dest.is_dir():
        return dest / f"{pack_id}-{label}.zip"
    return Path(str(dest) + ".zip")


def _summary(manifest: dict, files: list[dict]) -> dict:
    return {
        "schema": manifest["schema"],
        "layer": manifest["layer"],
        "pack": manifest["pack"],
        "license": manifest["license"],
        "content_hash": manifest["content_hash"],
        "manifest_sha256": sha256_canonical(manifest),
        "files": files,
        "n_files": len(files),
        "total_bytes": manifest["total_bytes"],
        "provenance": manifest.get("provenance") or {},
    }


def export_knowledge_pack(
    knowledge_root: str | Path,
    layer: str,
    pack_id: str,
    dest: str | Path,
    *,
    version: int | None = None,
    archive: bool = True,
    license: str | None = None,
    storage=None,
) -> dict:
    """Export one base/overlay pack version; never overwrites an existing export."""
    knowledge_root = Path(knowledge_root)
    store, _subdir = _store(layer, knowledge_root)
    state = store.load(pack_id)               # F-040 when the pack does not exist
    current = int(state["version"])
    version = current if version is None else int(version)
    legacy = version == 0
    if legacy:
        if current != 0:
            raise AsaError("F-040", f"pack {pack_id} has no legacy flat payload to export")
        src_dir = store.pack_dir(pack_id)
    else:
        src_dir = store.version_dir(pack_id, version)
        if not src_dir.is_dir():
            raise AsaError("F-040", f"knowledge pack {pack_id} version {version} not found")
    virtual: dict[str, bytes] = {}
    pack_json_path = src_dir / "pack.json"
    if legacy and not pack_json_path.is_file():
        # Legacy flat overlay packs may have no pack.json at all; export a
        # minimal, deterministic one so re-import is self-consistent.
        virtual["pack.json"] = (json.dumps({
            "schema": BASE_SCHEMA if layer == "base" else OVERLAY_SCHEMA,
            "pack_id": pack_id,
            "title": pack_id,
            "version": "0.1.0",
        }, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files = _payload_files(src_dir, legacy=legacy, virtual=virtual)
    if not any(f["path"] == "pack.json" for f in files):
        raise AsaError("F-070", f"pack.json is missing from knowledge pack {pack_id}",
                       {"reason": "IMPORT_INVALID"})
    try:
        pack_json = json.loads(virtual["pack.json"].decode("utf-8")
                               if "pack.json" in virtual
                               else pack_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # noqa: BLE001
        raise AsaError("F-070", f"cannot read pack.json in knowledge pack {pack_id}: {exc}",
                       {"reason": "IMPORT_INVALID"}) from exc
    if not isinstance(pack_json, dict):
        raise AsaError("F-070", f"invalid pack.json in knowledge pack {pack_id}",
                       {"reason": "IMPORT_INVALID"})
    payload_hash = _payload_hash(src_dir, files, virtual=virtual)
    if not legacy:
        try:
            inner_manifest = json.loads(
                (src_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # noqa: BLE001
            raise AsaError("F-070",
                           f"cannot read MANIFEST.json in knowledge pack {pack_id} v{version}: {exc}",
                           {"reason": "IMPORT_INVALID"}) from exc
        inner_hash = inner_manifest.get("content_hash")
        if inner_hash and inner_hash != payload_hash:
            raise AsaError("F-002", f"knowledge pack {pack_id} v{version} MANIFEST hash mismatch",
                           {"reason": "HASH_MISMATCH", "path": MANIFEST_NAME})
    else:
        inner_manifest = None
    version_label = _version_label(version, pack_json, layer)
    pointer = store.meta(pack_id) if layer == "overlay" else store.pointer(pack_id)
    pointer = pointer or {}
    version_record = next(
        (v for v in (pointer.get("versions") or []) if int(v.get("version", -1)) == version),
        None,
    )
    provenance = {
        "source_root": knowledge_root.resolve().as_posix(),
        "source_dir": src_dir.resolve().as_posix(),
        "layer": layer,
        "version": version,
        "version_record": version_record,
        "exported_at": _now(),
        "exported_by": "asa",
    }
    if layer == "base":
        provenance["history"] = store.history(pack_id)[-20:]
    else:
        provenance["promotions"] = list(pointer.get("promotions") or [])
    if layer == "overlay":
        pack_block = {
            "pack_id": pointer.get("pack_id") or pack_json.get("pack_id") or pack_id,
            "title": pointer.get("title") or pack_json.get("title"),
            "version": version,
            "version_str": str(version),
            "base_pack_id": pack_json.get("base_pack_id") or pointer.get("base_pack_id"),
            "base_version": pack_json.get("base_version")
                            if pack_json.get("base_version") is not None
                            else pointer.get("base_version"),
        }
        license_value = license if license is not None else pack_json.get("license")
    else:
        pack_block = {
            "pack_id": pointer.get("pack_id") or pack_json.get("pack_id") or pack_id,
            "title": pointer.get("title") or pack_json.get("title"),
            "version": version,
            "version_str": version_label,
            "base_pack_id": None,
            "base_version": None,
        }
        license_value = (license if license is not None else
                         pack_json.get("license") or pointer.get("license"))
    manifest = {
        "schema": EXPORT_SCHEMA,
        "kind": "knowledge",
        "created_at": _now(),
        "tool_version": __version__,
        "layer": layer,
        "pack": pack_block,
        "license": license_value,
        "content_hash": payload_hash,
        "files": files,
        "total_bytes": int(sum(f["size"] for f in files)),
        "provenance": provenance,
    }

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if archive:
        target = _zip_target(dest, pack_block["pack_id"], version_label)
        if target.exists():
            raise AsaError("F-001", f"refusing to overwrite existing export: {target}",
                           {"reason": "INPUT_INVALID"})
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        try:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for entry in files:
                    arcname = f"{PAYLOAD_DIR}/{entry['path']}"
                    if entry["path"] in virtual:
                        zf.writestr(arcname, virtual[entry["path"]])
                    else:
                        zf.write(src_dir / entry["path"], arcname=arcname)
                zf.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink()
        out_path = target
    else:
        target = dest
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise AsaError("F-001", f"refusing to overwrite existing export: {target}",
                           {"reason": "INPUT_INVALID"})
        tmp = target.parent / f".tmp-knowledge-export-{uuid.uuid4().hex[:10]}"
        try:
            (tmp / PAYLOAD_DIR).mkdir(parents=True)
            for entry in files:
                out = tmp / PAYLOAD_DIR / entry["path"]
                out.parent.mkdir(parents=True, exist_ok=True)
                if entry["path"] in virtual:
                    out.write_bytes(virtual[entry["path"]])
                else:
                    shutil.copyfile(src_dir / entry["path"], out)
            write_json_atomic(tmp / MANIFEST_NAME, manifest)
            if target.exists():
                target.rmdir()
            tmp.replace(target)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        out_path = target

    result = {
        "path": str(out_path),
        "archive": bool(archive),
        "manifest": manifest,
        "layer": layer,
        "pack_id": pack_block["pack_id"],
        "version": version,
        "version_str": version_label,
        "pack": pack_block,
        "license": license_value,
        "content_hash": payload_hash,
        **_summary(manifest, files),
        "source_dir": str(src_dir),
    }
    if storage is not None:
        storage.append({
            "action": "export", "kind": "knowledge", "path": str(out_path),
            "source": str(src_dir), "layer": layer,
            "pack_id": pack_block["pack_id"], "version": version,
            "content_sha256": payload_hash,
            "manifest_sha256": result["manifest_sha256"],
            "n_files": len(files), "size": manifest["total_bytes"],
        })
    return result


# --------------------------------------------------------------------- import
def _load_manifest(src: Path, knowledge_root: Path) -> tuple[dict, Path, Path | None]:
    """Read MANIFEST.json from a zip/directory; return (manifest, root, extract_dir)."""
    if src.is_dir():
        path = src / MANIFEST_NAME
        if not path.exists():
            raise AsaError("F-070", f"MANIFEST.json not found in {src}",
                           {"reason": "IMPORT_INVALID"})
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise AsaError("F-070", f"invalid MANIFEST.json: {exc}",
                           {"reason": "IMPORT_INVALID"}) from exc
        entries = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
        bad = sorted(n for n in entries
                     if n != MANIFEST_NAME and not n.startswith(PAYLOAD_DIR + "/"))
        if bad:
            raise AsaError("F-070", f"unsafe import directory layout: {bad[:5]}",
                           {"reason": "IMPORT_INVALID"})
        return manifest, src, None
    if not src.exists():
        raise AsaError("F-070", f"import source not found: {src}",
                       {"reason": "IMPORT_INVALID"})
    if src.suffix.lower() != ".zip":
        raise AsaError("F-070", f"knowledge import source must be a directory or zip: {src}",
                       {"reason": "IMPORT_INVALID"})
    extract_dir = knowledge_root / ".tmp" / f"knowledge-extract-{uuid.uuid4().hex[:10]}"
    try:
        with zipfile.ZipFile(src) as zf:
            names = zf.namelist()
            manifest_name = MANIFEST_NAME if MANIFEST_NAME in names else None
            prefix = ""
            if manifest_name is None:
                for name in names:
                    if name.endswith("/" + MANIFEST_NAME):
                        manifest_name = name
                        prefix = name[:-len(MANIFEST_NAME)]
                        break
            if manifest_name is None:
                raise AsaError("F-070", f"MANIFEST.json not found in {src}",
                               {"reason": "IMPORT_INVALID"})
            for name in names:
                rel = name[len(prefix):] if prefix and name.startswith(prefix) else name
                if not rel:
                    continue
                pure = Path(rel)
                if pure.is_absolute() or ".." in pure.parts or "\\" in rel:
                    raise AsaError("F-070", f"unsafe path in archive: {name}",
                                   {"reason": "IMPORT_INVALID"})
            manifest = json.loads(zf.read(manifest_name).decode("utf-8"))
            extract_dir.mkdir(parents=True)
            for name in names:
                if name.endswith("/"):
                    continue
                rel = name[len(prefix):] if prefix and name.startswith(prefix) else name
                if not rel:
                    continue
                out = extract_dir / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zf.read(name))
            extra_root = {p.relative_to(extract_dir).as_posix()
                          for p in extract_dir.rglob("*") if p.is_file()}
            bad = sorted(n for n in extra_root
                         if n != MANIFEST_NAME and not n.startswith(PAYLOAD_DIR + "/"))
            if bad:
                raise AsaError("F-070", f"unsafe archive layout: {bad[:5]}",
                               {"reason": "IMPORT_INVALID"})
            return manifest, extract_dir, extract_dir
    except AsaError:
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(extract_dir, ignore_errors=True)
        raise AsaError("F-070", f"cannot read knowledge archive {src}: {exc}",
                       {"reason": "IMPORT_INVALID"}) from exc


def _verify_manifest(manifest: dict, root: Path) -> tuple[list[dict], Path]:
    if manifest.get("schema") != EXPORT_SCHEMA or manifest.get("kind") != "knowledge":
        raise AsaError("F-070", f"unsupported knowledge MANIFEST schema: {manifest.get('schema')}",
                       {"reason": "IMPORT_INVALID"})
    layer = manifest.get("layer")
    if layer not in LAYERS:
        raise AsaError("F-070", f"unsupported knowledge layer: {layer!r}",
                       {"reason": "IMPORT_INVALID"})
    files = manifest.get("files") or []
    if not files:
        raise AsaError("F-070", "knowledge MANIFEST has no files",
                       {"reason": "IMPORT_INVALID"})
    payload_dir = root / PAYLOAD_DIR
    if not payload_dir.is_dir():
        raise AsaError("F-002", f"knowledge payload directory missing: {PAYLOAD_DIR}",
                       {"reason": "HASH_MISMATCH", "path": PAYLOAD_DIR})
    seen: set[str] = set()
    for entry in files:
        rel = str(entry.get("path") or "")
        _safe_rel(rel)
        if rel in seen:
            raise AsaError("F-070", f"duplicated knowledge manifest path: {rel}",
                           {"reason": "IMPORT_INVALID"})
        seen.add(rel)
        path = payload_dir / rel
        if not path.is_file() or path.is_symlink():
            raise AsaError("F-002", f"knowledge import file missing: {rel}",
                           {"reason": "HASH_MISMATCH", "path": rel})
        data = path.read_bytes()
        declared = entry.get("size")
        if declared is None:
            declared = entry.get("bytes")
        if int(declared if declared is not None else -1) != len(data):
            raise AsaError("F-002", f"knowledge import file size mismatch: {rel}",
                           {"reason": "HASH_MISMATCH", "path": rel})
        if str(entry.get("sha256")) != sha256_bytes(data):
            raise AsaError("F-002", f"knowledge import file sha256 mismatch: {rel}",
                           {"reason": "HASH_MISMATCH", "path": rel})
    actual = {p.relative_to(payload_dir).as_posix()
              for p in payload_dir.rglob("*") if p.is_file()}
    extra = sorted(actual - seen)
    if extra:
        raise AsaError("F-070", f"files not listed in knowledge MANIFEST: {extra[:5]}",
                       {"reason": "IMPORT_INVALID", "extra": extra[:10]})
    if "pack.json" not in seen:
        raise AsaError("F-070", "pack.json is missing from the knowledge payload",
                       {"reason": "IMPORT_INVALID"})
    try:
        texts = _read_payload_texts(payload_dir, files, skip_manifest=True)
    except AsaError:
        raise
    recomputed = _hash_texts(texts)
    if str(manifest.get("content_hash")) != recomputed:
        raise AsaError("F-002", "knowledge MANIFEST content_hash mismatch",
                       {"reason": "HASH_MISMATCH"})
    if MANIFEST_NAME in seen:
        try:
            inner = json.loads((payload_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise AsaError("F-070", f"invalid inner MANIFEST.json: {exc}",
                           {"reason": "IMPORT_INVALID"}) from exc
        if str(inner.get("content_hash")) != recomputed:
            raise AsaError("F-002", "knowledge pack inner MANIFEST content_hash mismatch",
                           {"reason": "HASH_MISMATCH", "path": MANIFEST_NAME})
        for row in inner.get("files") or []:
            name = str(row.get("name") or "")
            if name not in texts:
                raise AsaError("F-002", f"inner MANIFEST lists a missing file: {name}",
                               {"reason": "HASH_MISMATCH", "path": name})
            if str(row.get("sha256")) != sha256_bytes(texts[name].encode()):
                raise AsaError("F-002", f"inner MANIFEST sha256 mismatch: {name}",
                               {"reason": "HASH_MISMATCH", "path": name})
    try:
        pack_json = json.loads((payload_dir / "pack.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-070", f"invalid pack.json: {exc}",
                       {"reason": "IMPORT_INVALID"}) from exc
    if not isinstance(pack_json, dict):
        raise AsaError("F-070", "pack.json must be a JSON object",
                       {"reason": "IMPORT_INVALID"})
    return files, payload_dir


def _next_pack_id(root: Path, pack_id: str) -> str:
    """``p1`` -> ``p1-v2`` when taken (asset import semantics, R41)."""
    base, n = pack_id, 1
    candidate = pack_id
    while (root / candidate).exists():
        n += 1
        candidate = f"{base}-v{n}"
    return candidate


def _write_pointer(pack_tmp: Path, layer: str, pack_id: str, version: int,
                   pack_json: dict, payload_hash: str, manifest: dict,
                   license_value, imported: dict) -> None:
    created = pack_json.get("created_at") or _now()
    version_dir_rel = f"versions/v{version:04d}"
    versions = [{
        "version": version,
        "dir": version_dir_rel,
        "content_hash": payload_hash,
        "created_at": created,
        "action": "import",
        "actor": "user",
        "note": "imported knowledge pack",
    }]
    title = pack_json.get("title") or (manifest.get("pack") or {}).get("title") or pack_id
    if layer == "base":
        pointer = {
            "schema": BASE_SCHEMA,
            "pack_id": pack_id,
            "title": title,
            "license": license_value,
            "sources": pack_json.get("sources") or [],
            "current_version": version,
            "version": _version_label(version, pack_json, "base"),
            "created_at": created,
            "updated_at": _now(),
            "versions": versions,
            "imported_from": imported,
        }
    else:
        pointer = {
            "schema": OVERLAY_SCHEMA,
            "pack_id": pack_id,
            "title": title,
            "created_at": created,
            "updated_at": _now(),
            "base_pack_id": pack_json.get("base_pack_id"),
            "base_version": pack_json.get("base_version"),
            "current_version": version,
            "versions": versions,
            "promotions": list(pack_json.get("promotions")
                               or (manifest.get("provenance") or {}).get("promotions") or []),
            "imported_from": imported,
        }
    write_json_atomic(pack_tmp / "pack.json", pointer)


def _synthesize_manifest(payload_dir: Path, layer: str, files: list[dict]) -> str:
    """Build a version MANIFEST for a legacy flat pack imported as ``v1``."""
    schema = BASE_SCHEMA if layer == "base" else OVERLAY_SCHEMA
    texts = _read_payload_texts(payload_dir, files, skip_manifest=True)
    hashable = {k: v for k, v in texts.items() if k not in HASH_EXCLUDE}
    chash = content_hash(hashable)
    manifest = {
        "schema": schema,
        "content_hash": chash,
        "created_at": _now(),
        "files": [{"name": name,
                   "sha256": sha256_bytes(text.encode()),
                   "bytes": len(text.encode())}
                  for name, text in sorted(hashable.items())],
    }
    write_json_atomic(payload_dir / MANIFEST_NAME, manifest)
    return chash


def import_knowledge_pack(
    src: str | Path,
    knowledge_root: str | Path,
    *,
    layer: str | None = None,
    pack_id: str | None = None,
    license: str | None = None,
    on_conflict: str = "rename",
    storage=None,
    limit_bytes: int | None = None,
    actor: str = "user",
) -> dict:
    """Verify an exported knowledge pack and atomically install it; never overwrites."""
    src = Path(src)
    knowledge_root = Path(knowledge_root)
    knowledge_root.mkdir(parents=True, exist_ok=True)
    manifest, root, extract_dir = _load_manifest(src, knowledge_root)
    tmp_pack = knowledge_root / f"{TMP_PREFIX}{uuid.uuid4().hex[:10]}"
    try:
        if on_conflict not in ("rename", "reject"):
            raise AsaError("F-001", f"invalid on_conflict policy: {on_conflict!r}",
                           {"reason": "INPUT_INVALID"})
        files, payload_dir = _verify_manifest(manifest, root)
        layer = layer or str(manifest.get("layer"))
        if layer not in LAYERS:
            raise AsaError("F-070", f"unsupported knowledge layer: {layer!r}",
                           {"reason": "IMPORT_INVALID"})
        store, subdir = _store(layer, knowledge_root)
        pack_json = json.loads((payload_dir / "pack.json").read_text(encoding="utf-8"))
        manifest_pack = manifest.get("pack") or {}
        requested_id = str(pack_id or manifest_pack.get("pack_id")
                           or pack_json.get("pack_id") or "").strip()
        if not requested_id or "/" in requested_id or "\\" in requested_id \
                or requested_id.startswith(".") or requested_id in (".", ".."):
            raise AsaError("F-001", f"invalid knowledge pack id: {requested_id!r}",
                           {"reason": "INPUT_INVALID"})
        if manifest_pack.get("pack_id") and pack_json.get("pack_id") \
                and str(manifest_pack["pack_id"]) != str(pack_json["pack_id"]):
            raise AsaError("F-070", "knowledge MANIFEST pack id does not match pack.json",
                           {"reason": "IMPORT_INVALID"})
        version = manifest_pack.get("version")
        try:
            version = int(version) if version is not None else None
        except (TypeError, ValueError):
            version = None
        meta_version = _pack_version(pack_json, layer, fallback=version)
        if version is None:
            version = meta_version
        if version is None:
            raise AsaError("F-070", "knowledge pack version is unknown",
                           {"reason": "IMPORT_INVALID"})
        if meta_version is not None and int(meta_version) != int(version):
            raise AsaError("F-070", "knowledge MANIFEST version does not match pack.json",
                           {"reason": "IMPORT_INVALID"})
        if version < 0:
            raise AsaError("F-070", f"invalid knowledge pack version: {version}",
                           {"reason": "IMPORT_INVALID"})
        legacy_import = version == 0
        import_version = 1 if legacy_import else version
        payload_hash = str(manifest.get("content_hash"))

        target_root = knowledge_root / subdir
        target_root.mkdir(parents=True, exist_ok=True)
        existing = store.exists(requested_id) or (target_root / requested_id).exists()
        if existing and on_conflict == "reject":
            raise AsaError("F-042",
                           f"knowledge pack already exists: {requested_id}",
                           {"reason": "VERSION_CONFLICT", "pack_id": requested_id})
        target_id = _next_pack_id(target_root, requested_id) if existing else requested_id
        renamed = target_id != requested_id
        target_dir = target_root / target_id
        if target_dir.exists():
            raise AsaError("F-042", f"knowledge pack target appeared concurrently: {target_dir}",
                           {"reason": "VERSION_CONFLICT"})
        version_dir = target_dir / "versions" / f"v{import_version:04d}"
        if version_dir.exists():
            raise AsaError("F-042", f"knowledge pack version already exists: {version_dir}",
                           {"reason": "VERSION_CONFLICT"})
        total_bytes = int(manifest.get("total_bytes")
                          or sum(f["size"] for f in files))
        if storage is not None:
            storage.ensure_capacity(total_bytes)
        elif limit_bytes is not None and total_bytes > int(limit_bytes):
            raise AsaError("F-080", "import would exceed the storage limit",
                           {"reason": "STORAGE_LIMIT", "need_bytes": total_bytes})

        tmp_pack.mkdir(parents=True)
        dst_payload = tmp_pack / "versions" / f"v{import_version:04d}"
        dst_payload.mkdir(parents=True)
        for entry in files:
            out = dst_payload / entry["path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(payload_dir / entry["path"], out)
        if legacy_import:
            payload_hash = _synthesize_manifest(dst_payload, layer, files)
        imported = {
            "source": str(src.resolve()),
            "manifest_sha256": sha256_canonical(manifest),
            "original_pack_id": requested_id,
            "original_version": version,
            "imported_at": _now(),
            "renamed_to": target_id if renamed else None,
            "layer": layer,
        }
        license_value = license if license is not None else manifest.get("license")
        _write_pointer(tmp_pack, layer, target_id, import_version, pack_json,
                       payload_hash, manifest, license_value, imported)
        if target_dir.exists():
            raise AsaError("F-042", f"knowledge pack target appeared concurrently: {target_dir}",
                           {"reason": "VERSION_CONFLICT"})
        tmp_pack.replace(target_dir)
    finally:
        if tmp_pack.exists():
            shutil.rmtree(tmp_pack, ignore_errors=True)
        if extract_dir is not None and extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)
        tmp_root = knowledge_root / ".tmp"
        if tmp_root.exists() and not any(tmp_root.iterdir()):
            tmp_root.rmdir()

    result = {
        "ok": True,
        "dir": str(target_dir),
        "pack_id": target_id,
        "requested_pack_id": requested_id,
        "renamed": renamed,
        "layer": layer,
        "version": import_version,
        "version_str": _version_label(import_version, pack_json, layer),
        "legacy_import": legacy_import,
        "license": license_value,
        "content_hash": payload_hash,
        "n_files": len(files),
        "total_bytes": total_bytes,
        "manifest_sha256": imported["manifest_sha256"],
        "imported_from": imported,
        "source": str(src),
    }
    if storage is not None:
        try:
            storage.register(target_dir, category="knowledge", note="knowledge import")
        except AsaError:
            # target may be outside the data root (explicit --knowledge-root):
            # the append-only import row below still records it.
            pass
        storage.append({
            "action": "import", "kind": "knowledge", "path": str(target_dir),
            "source": str(src), "layer": layer, "pack_id": target_id,
            "version": import_version, "renamed": renamed,
            "manifest_sha256": result["manifest_sha256"],
            "size": total_bytes,
        })
    return result


def list_knowledge_packs(knowledge_root: str | Path) -> dict:
    """Read-only inventory used by CLI/UI (packs + overlays, current version/hash)."""
    knowledge_root = Path(knowledge_root)
    base = BasePackStore(knowledge_root)
    overlay = OverlayStore(knowledge_root)
    rows = []
    for layer, store in (("base", base), ("overlay", overlay)):
        for meta in store.list_packs():
            pack_id = meta.get("pack_id")
            if not pack_id:
                continue
            try:
                state = store.load(pack_id)
            except AsaError:
                continue
            rows.append({
                "layer": layer,
                "pack_id": pack_id,
                "title": meta.get("title"),
                "version": state.get("version"),
                "version_str": (state.get("pack") or {}).get("version"),
                "content_hash": state.get("content_hash"),
                "base_pack_id": meta.get("base_pack_id"),
                "base_version": meta.get("base_version"),
                "n_entries": len(state.get("entries") or []),
                "license": (state.get("pack") or {}).get("license")
                           or meta.get("license"),
            })
    return {"ok": True, "root": str(knowledge_root), "packs": rows}


__all__ = [
    "EXPORT_SCHEMA",
    "MANIFEST_NAME",
    "PAYLOAD_DIR",
    "export_knowledge_pack",
    "import_knowledge_pack",
    "list_knowledge_packs",
]
