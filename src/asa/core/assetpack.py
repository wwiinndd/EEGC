"""Asset export / import with MANIFEST + per-file sha256 + license (R40/R41).

Export (``export_asset``) writes a directory or zip containing every file of
the asset plus ``MANIFEST.json``:

```json
{"schema": "asa.asset-export/v1", "kind": "asset", "created_at": "...",
 "tool_version": "...", "asset": {"asset_id": "...", "name": "...",
 "version": "1.0.0", "asset_class": "full"},
 "license": null, "files": [{"path": "asset.json", "size": 1, "sha256": "..."}],
 "total_bytes": 1, "content_sha256": "..."}
```

Import (``import_asset``) copies to a temporary directory, verifies MANIFEST and
every sha256, then renames atomically. A name clash never overwrites: the
``naming`` rule adds ``-v2``/``-v3`` and ``imported_from`` keeps the original
location and hash (R41.4). Existing data and user source files are untouched.
"""
from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic
from .naming import next_asset_dir, sanitize_asset_name

EXPORT_SCHEMA = "asa.asset-export/v1"
EXCLUDED_DIRS = ("cache", "__pycache__", ".tmp", ".git")
MANIFEST_NAME = "MANIFEST.json"
ORIGINAL_MANIFEST_NAME = "MANIFEST.original.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _asset_body_sha(raw: dict) -> str:
    return sha256_canonical({k: v for k, v in raw.items() if k != "hashes"})


def _read_asset_json(path: Path) -> dict:
    if not path.exists():
        raise AsaError("F-273", f"asset.json not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-273", f"invalid asset.json: {exc}") from exc
    if raw.get("schema_version") != "asa.asset/v1":
        raise AsaError("F-273", f"unsupported asset schema: {raw.get('schema_version')}")
    if raw.get("asset_class", "full") not in ("full", "preprocessing"):
        raise AsaError("F-273", f"unsupported asset_class: {raw.get('asset_class')}")
    stored = (raw.get("hashes") or {}).get("asset_sha256")
    if stored and stored != _asset_body_sha(raw):
        raise AsaError("F-002", "asset.json content hash does not match hashes.asset_sha256",
                       {"reason": "HASH_MISMATCH"})
    return raw


def _collect_files(root: Path, excludes=EXCLUDED_DIRS) -> list[dict]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if path.name in (MANIFEST_NAME, ORIGINAL_MANIFEST_NAME):
            continue
        if any(part in excludes for part in rel.parts[:-1]):
            continue
        files.append({"path": rel.as_posix(), "size": path.stat().st_size,
                      "sha256": sha256_file(path)})
    return files


def _dest_for_zip(dest: Path, asset_id: str, version: str) -> Path:
    if dest.suffix.lower() == ".zip":
        return dest
    if dest.is_dir():
        return dest / f"{sanitize_asset_name(asset_id)}-{version}.zip"
    return Path(str(dest) + ".zip")


def export_asset(
    asset_path: str | Path,
    dest: str | Path,
    *,
    archive: bool = True,
    license: str | None = None,
    storage=None,
    exclude=EXCLUDED_DIRS,
) -> dict:
    """Export an asset directory to ``dest`` (zip by default, never overwrite)."""
    asset_json = Path(asset_path)
    if asset_json.is_dir():
        root = asset_json
        asset_json = root / "asset.json"
    else:
        root = asset_json.parent
    raw = _read_asset_json(asset_json)
    files = _collect_files(root, exclude)
    if not any(f["path"] == "asset.json" for f in files):
        raise AsaError("F-273", "asset.json is missing from the export set")
    manifest = {
        "schema": EXPORT_SCHEMA,
        "kind": "asset",
        "created_at": _now(),
        "tool_version": __version__,
        "asset": {
            "asset_id": raw.get("asset_id") or root.name,
            "name": raw.get("name") or raw.get("asset_id") or root.name,
            "version": str(raw.get("version", "0")),
            "asset_class": raw.get("asset_class", "full"),
        },
        "license": license if license is not None else raw.get("license"),
        "files": files,
        "total_bytes": int(sum(f["size"] for f in files)),
        "content_sha256": sha256_canonical({"files": files}),
    }
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if archive:
        target = _dest_for_zip(dest, manifest["asset"]["asset_id"],
                               manifest["asset"]["version"])
        if target.exists():
            raise AsaError("F-001", f"refusing to overwrite existing export: {target}",
                           {"reason": "INPUT_INVALID"})
        tmp = target.with_name(target.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for entry in files:
                zf.write(root / entry["path"], arcname=entry["path"])
            zf.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
        tmp.replace(target)
        out_path = target
    else:
        target = dest
        if target.exists() and not target.is_dir():
            raise AsaError("F-001", f"refusing to overwrite existing export: {target}",
                           {"reason": "INPUT_INVALID"})
        if target.exists() and any(target.iterdir()):
            raise AsaError("F-001", f"refusing to overwrite existing export: {target}",
                           {"reason": "INPUT_INVALID"})
        tmp = target.parent / f".tmp-export-{uuid.uuid4().hex[:10]}"
        shutil.copytree(root, tmp, ignore=shutil.ignore_patterns(*exclude))
        write_json_atomic(tmp / MANIFEST_NAME, manifest)
        if target.exists():
            target.rmdir()
        tmp.replace(target)
        out_path = target

    result = {
        "path": str(out_path),
        "archive": bool(archive),
        "manifest": manifest,
        "manifest_sha256": sha256_canonical(manifest),
        "content_sha256": manifest["content_sha256"],
        "asset": manifest["asset"],
        "license": manifest["license"],
        "files": files,
        "n_files": len(files),
        "total_bytes": manifest["total_bytes"],
    }
    if storage is not None:
        storage.append({
            "action": "export", "kind": "asset", "path": str(out_path),
            "source": str(root), "asset_id": manifest["asset"]["asset_id"],
            "version": manifest["asset"]["version"],
            "content_sha256": manifest["content_sha256"],
            "n_files": len(files),
        })
    return result


def _bare_manifest(root: Path, src: Path) -> dict:
    """Synthesize an export manifest for a *bare* asset (asset.json + model).

    Research pipelines commonly ship ``asset.json`` + ``model.joblib`` without a
    MANIFEST (the nine-task feature assets do).  Importing them is safe as long
    as asset.json validates and the model file matches its recorded sha256;
    the caller then writes a normal MANIFEST into the imported copy.
    """
    raw = _read_asset_json(root / "asset.json")
    model_file = str((raw.get("fitted") or {}).get("model_file") or "")
    expected = str((raw.get("fitted") or {}).get("model_sha256") or "")
    if model_file:
        model_path = root / model_file
        if not model_path.exists():
            raise AsaError("F-002", f"bare asset is missing model file: {model_file}",
                           {"reason": "HASH_MISMATCH", "path": model_file})
        if expected and sha256_file(model_path) != expected:
            raise AsaError("F-002", "bare asset model sha256 does not match asset.json",
                           {"reason": "HASH_MISMATCH", "path": model_file})
    files = _collect_files(root)
    if not any(f["path"] == "asset.json" for f in files):
        raise AsaError("F-070", "bare asset has no asset.json",
                       {"reason": "IMPORT_INVALID"})
    return {
        "schema": EXPORT_SCHEMA,
        "kind": "asset",
        "created_at": _now(),
        "tool_version": __version__,
        "asset": {
            "asset_id": raw.get("asset_id") or root.name,
            "name": raw.get("name") or raw.get("asset_id") or root.name,
            "version": str(raw.get("version", "0")),
            "asset_class": raw.get("asset_class", "full"),
        },
        "license": raw.get("license"),
        "files": files,
        "total_bytes": int(sum(f["size"] for f in files)),
        "content_sha256": sha256_canonical({"files": files}),
        "bare_asset": True,
        "source": str(src),
    }


def _load_manifest(src: Path) -> tuple[dict, Path | None]:
    """Read MANIFEST.json from a zip or directory; returns (manifest, extract_dir)."""
    if src.is_dir():
        path = src / MANIFEST_NAME
        if not path.exists():
            if (src / "asset.json").exists():
                return _bare_manifest(src, src), None
            raise AsaError("F-070", f"MANIFEST.json not found in {src}",
                           {"reason": "IMPORT_INVALID"})
        try:
            return json.loads(path.read_text(encoding="utf-8")), None
        except Exception as exc:  # noqa: BLE001
            raise AsaError("F-070", f"invalid MANIFEST.json: {exc}",
                           {"reason": "IMPORT_INVALID"}) from exc
    if not src.exists():
        raise AsaError("F-070", f"import source not found: {src}",
                       {"reason": "IMPORT_INVALID"})
    if src.suffix.lower() != ".zip":
        raise AsaError("F-070", f"import source must be a directory or zip: {src}",
                       {"reason": "IMPORT_INVALID"})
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
            asset_json_name = None
            if manifest_name is None:
                for name in names:
                    if name.endswith("asset.json"):
                        asset_json_name = name
                        prefix = name[:-len("asset.json")]
                        break
                if asset_json_name is None:
                    raise AsaError("F-070", f"MANIFEST.json not found in {src}",
                                   {"reason": "IMPORT_INVALID"})
            for name in names:
                rel = name[len(prefix):] if prefix and name.startswith(prefix) else name
                if not rel:
                    continue
                pure = Path(rel)
                if pure.is_absolute() or ".." in pure.parts:
                    raise AsaError("F-070", f"unsafe path in archive: {name}",
                                   {"reason": "IMPORT_INVALID"})
            extract_dir = Path(src).parent / f".tmp-import-{uuid.uuid4().hex[:10]}"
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
            if manifest_name is None:
                return _bare_manifest(extract_dir, src), extract_dir
            manifest = json.loads(zf.read(manifest_name).decode("utf-8"))
            return manifest, extract_dir
    except AsaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-070", f"cannot read import archive {src}: {exc}",
                       {"reason": "IMPORT_INVALID"}) from exc


def _verify_manifest(manifest: dict, root: Path) -> None:
    if manifest.get("schema") != EXPORT_SCHEMA:
        raise AsaError("F-070", f"unsupported MANIFEST schema: {manifest.get('schema')}",
                       {"reason": "IMPORT_INVALID"})
    files = manifest.get("files") or []
    if not files:
        raise AsaError("F-070", "MANIFEST has no files", {"reason": "IMPORT_INVALID"})
    seen = set()
    for entry in files:
        rel = str(entry.get("path") or "")
        pure = Path(rel)
        if not rel or pure.is_absolute() or ".." in pure.parts:
            raise AsaError("F-070", f"unsafe manifest path: {rel!r}",
                           {"reason": "IMPORT_INVALID"})
        if rel in seen:
            raise AsaError("F-070", f"duplicated manifest path: {rel}",
                           {"reason": "IMPORT_INVALID"})
        seen.add(rel)
        path = root / rel
        if not path.exists():
            raise AsaError("F-002", f"import file missing: {rel}",
                           {"reason": "HASH_MISMATCH", "path": rel})
        if int(entry.get("size", -1)) != path.stat().st_size:
            raise AsaError("F-002", f"import file size mismatch: {rel}",
                           {"reason": "HASH_MISMATCH", "path": rel})
        if str(entry.get("sha256")) != sha256_file(path):
            raise AsaError("F-002", f"import file sha256 mismatch: {rel}",
                           {"reason": "HASH_MISMATCH", "path": rel})
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p.name not in (MANIFEST_NAME, ORIGINAL_MANIFEST_NAME)
              and not any(part in EXCLUDED_DIRS for part in p.relative_to(root).parts[:-1])}
    extra = sorted(actual - seen)
    if extra:
        raise AsaError("F-070", f"files not listed in MANIFEST: {extra[:5]}",
                       {"reason": "IMPORT_INVALID", "extra": extra[:10]})


def _finalize_import(tmp: Path, target: Path, src: Path, manifest: dict,
                     original_asset_sha: str | None, license: str | None,
                     renamed: bool) -> tuple[dict, list[dict], dict, dict]:
    """Record import provenance in asset.json and refresh MANIFEST.json."""
    raw = _read_asset_json(tmp / "asset.json")
    imported = {
        "source": str(src.resolve()),
        "manifest_sha256": sha256_canonical(manifest),
        "original_asset_sha256": original_asset_sha,
        "imported_at": _now(),
        "renamed_to": target.name if renamed else None,
        "original_name": manifest.get("asset", {}).get("name"),
    }
    raw["imported_from"] = imported
    raw["license"] = license if license is not None else (
        manifest.get("license") or raw.get("license"))
    raw.setdefault("hashes", {})["asset_sha256"] = _asset_body_sha(raw)
    write_json_atomic(tmp / "asset.json", raw)
    manifest_path = tmp / MANIFEST_NAME
    if manifest_path.exists():
        shutil.copyfile(manifest_path, tmp / ORIGINAL_MANIFEST_NAME)
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        # Bare asset import: record the synthesized manifest as the original.
        original = dict(manifest)
        write_json_atomic(tmp / ORIGINAL_MANIFEST_NAME, original)
        current = dict(manifest)
    files = _collect_files(tmp)
    current["files"] = files
    current["total_bytes"] = int(sum(f["size"] for f in files))
    current["content_sha256"] = sha256_canonical({"files": files})
    current["imported_from"] = imported
    write_json_atomic(manifest_path, current)
    return imported, files, current, raw


def import_asset(
    src: str | Path,
    assets_root: str | Path,
    *,
    name: str | None = None,
    license: str | None = None,
    storage=None,
    limit_bytes: int | None = None,
) -> dict:
    """Verify and import an exported asset; never overwrites an existing name."""
    src = Path(src)
    manifest, extract_dir = _load_manifest(src)
    root = extract_dir or src
    try:
        _verify_manifest(manifest, root)
        raw = _read_asset_json(root / "asset.json")
        original_asset_sha = (raw.get("hashes") or {}).get("asset_sha256")
        asset_name = name or manifest.get("asset", {}).get("name") \
            or manifest.get("asset", {}).get("asset_id") or root.name
        assets_root = Path(assets_root)
        assets_root.mkdir(parents=True, exist_ok=True)
        target = next_asset_dir(assets_root, asset_name)
        requested = assets_root / sanitize_asset_name(asset_name)
        renamed = target != requested
        total_bytes = int(manifest.get("total_bytes") or
                          sum(f["size"] for f in manifest.get("files") or []))
        if storage is not None:
            storage.ensure_capacity(total_bytes)
        elif limit_bytes is not None and total_bytes > int(limit_bytes):
            raise AsaError("F-080", "import would exceed the storage limit",
                           {"reason": "STORAGE_LIMIT", "need_bytes": total_bytes})

        tmp = assets_root / f".tmp-import-{uuid.uuid4().hex[:10]}"
        if tmp.exists():
            shutil.rmtree(tmp)
        try:
            shutil.copytree(root, tmp)
            imported, files, current, raw = _finalize_import(
                tmp, target, src, manifest, original_asset_sha, license, renamed)
            if target.exists():
                raise AsaError("F-070", f"import target appeared concurrently: {target}",
                               {"reason": "IMPORT_INVALID"})
            tmp.replace(target)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    finally:
        if extract_dir is not None and extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)

    result = {
        "ok": True,
        "asset_path": str(target / "asset.json"),
        "dir": str(target),
        "name": raw.get("name") or raw.get("asset_id") or target.name,
        "version": str(raw.get("version", "0")),
        "asset_class": raw.get("asset_class", "full"),
        "license": raw.get("license"),
        "imported_from": imported,
        "renamed": renamed,
        "requested_name": requested.name,
        "n_files": len(files),
        "total_bytes": current["total_bytes"],
        "manifest_sha256": sha256_canonical(current),
        "source": str(src),
    }
    if storage is not None:
        try:
            storage.register(target, category="assets", note="asset import")
        except AsaError:
            # target outside the data root: the append-only import row below
            # still records it, user files are never moved or deleted.
            pass
        storage.append({
            "action": "import", "kind": "asset", "path": str(target),
            "source": str(src), "asset_id": raw.get("asset_id"),
            "version": result["version"], "renamed": renamed,
            "manifest_sha256": result["manifest_sha256"],
        })
    return result
