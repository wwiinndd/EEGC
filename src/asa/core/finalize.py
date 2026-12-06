"""Unified Flow Finalizer (R96).

One entry point handles every terminal flow state:

* ``done``        – keep the final asset/report/flow/provenance, drop intermediate
  rounds/models/preprocess bundles (this flow only);
* ``failed``      – keep the minimal failure record (+logs), drop the rest;
* ``interrupted`` – keep ``flow.json`` + ``interrupted.json`` + ``finalized.json``;
  delete this run's **unexported** assets/reports/transcripts and temp/preprocess/
  rounds dirs; keep exported artifacts, user source files (outside the data root,
  never touched) and completed apply outputs; delete half-written apply outputs;
* ``reset``       – archive flow/logs/reports first, then delete task products and
  this flow's assets (``history/resets.jsonl`` row).

Deletion is ledger-driven: products are first registered (``track``) in the file
ledger and only those paths are removed; unrelated files, shared ``cache/``,
``knowledge/``, ``imports/``, ``history/`` and user data are never touched.
Every branch is idempotent (``finalized.json`` marker / resets ledger / no files
left means the second call is a no-op).
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import AsaError
from .hashing import sha256_file
from .overlay import atomic_write_text, load_json, now_iso
from .preprocess import finalize_preprocess
from .storage import ExportLedger, StorageManager

FINALIZE_SCHEMA = "asa.finalize/v1"
KEEP_INTERRUPTED = {"flow.json", "telemetry.json", "interrupted.json", "finalized.json"}
SHARED_CATEGORIES = {"cache", "knowledge", "imports", "history", "watchdog", "exports", "toolenv"}
APPLY_REPORT = "report.json"
APPLY_PREDICTIONS = ("predictions.csv", "unit_predictions.csv")


def _is_inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _apply_complete(out_dir: Path) -> bool:
    """An apply output is complete only once the final report is on disk."""
    report = out_dir / APPLY_REPORT
    if not report.is_file():
        return False
    try:
        raw = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not str(raw.get("schema_version") or raw.get("schema") or "").startswith("asa.apply"):
        return False
    return any((out_dir / name).is_file() for name in APPLY_PREDICTIONS)


class FlowFinalizer:
    """Execute the terminal cleanup for exactly one flow (R96)."""

    def __init__(self, storage: StorageManager, flow_id: str, *,
                 actor: str = "flow_finalizer"):
        self.storage = storage
        self.flow_id = storage._safe_name(str(flow_id))
        self.actor = actor
        self.exports: ExportLedger = storage.exports

    # ---- markers -------------------------------------------------------
    def _flow_dir(self) -> Path | None:
        dirs = self.storage.flow_dirs(self.flow_id)
        return dirs[0] if dirs else None

    def marker_path(self) -> Path:
        d = self._flow_dir() or (self.storage.root / "runs" / "flows" / self.flow_id)
        return d / "finalized.json"

    def marker(self) -> dict | None:
        p = self.marker_path()
        return load_json(p) if p.exists() else None

    def _write_marker(self, status: str, payload: dict | None = None) -> dict:
        record = {
            "schema": FINALIZE_SCHEMA,
            "flow_id": self.flow_id,
            "status": status,
            "finalized_at": now_iso(),
            "actor": self.actor,
        }
        if payload:
            record.update(payload)
        path = self.marker_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        return record

    # ---- public API ----------------------------------------------------
    def finalize(self, status: str = "done", *, reason: str | None = None,
                 cleanup: bool = True, exported: list[dict] | None = None,
                 actor: str | None = None,
                 keep_preprocess: bool | None = None) -> dict:
        """Run the terminal cleanup for one flow.

        ``keep_preprocess`` decides whether the flow's preprocessing bundle is
        kept (ledger ``keep`` row) or removed (ledger ``cleanup`` row) on
        **success**.  ``None`` reads ``flow.json``'s ``keep_preprocess`` flag
        (written by ``run_pipeline``) and defaults to ``True`` — the same
        "keep by default" contract as the UI wizard.  Failure/interrupt/reset
        always remove intermediate bundles so no half-product survives (R96).
        """
        if actor:
            self.actor = actor
        status = {"cancelled": "interrupted", "aborted": "failed"}.get(status, status)
        if status not in {"done", "failed", "interrupted", "reset"}:
            raise AsaError("F-001", f"invalid finalize status: {status}")
        self._keep_preprocess = self._resolve_keep_preprocess(keep_preprocess)

        marker = self.marker()
        if marker:
            previous = marker.get("status")
            if previous == status:
                return self._result(status, changed=False, idempotent=True, marker=marker)
            # terminal states are final; only an explicit reset may follow them.
            if status != "reset":
                return self._result(status, changed=False, idempotent=True, marker=marker,
                                    note=f"already finalized as {previous}")
        if status != "reset":
            _, data = self.storage._load_flow(self.flow_id)
            phase = (data or {}).get("phase")
            # Never downgrade a finished flow into failed/interrupted, and never
            # treat a failed flow as interrupted (R96 terminal precedence).
            if phase == "done" and status in ("failed", "interrupted"):
                return self._result(status, changed=False, idempotent=True,
                                    note="flow already done")
            if phase in ("failed", "aborted") and status == "interrupted":
                return self._result(status, changed=False, idempotent=True,
                                    note=f"flow already {phase}")
        # T33: persist per-flow telemetry before any cleanup deletes sources.
        self._write_telemetry(status)
        if status == "reset":
            return self._reset(reason=reason or "user_reset", exported=exported or [])
        if status == "done":
            return self._done(reason=reason, cleanup=cleanup)
        if status == "failed":
            return self._failed(reason=reason, cleanup=cleanup)
        return self._interrupted(reason=reason or "interrupted", cleanup=cleanup)

    # ---- preprocessing bundle (R38/R42/R44) ---------------------------
    def _resolve_keep_preprocess(self, explicit: bool | None) -> bool:
        if explicit is not None:
            return bool(explicit)
        _, data = self.storage._load_flow(self.flow_id)
        value = (data or {}).get("keep_preprocess")
        return True if value is None else bool(value)

    def _finalize_preprocess(self, *, keep: bool, reason: str,
                             dirs: list[Path] | None = None) -> dict:
        """Keep or clean this flow's preprocessing bundle via the core helper.

        The bundle was registered by ``preprocess_dataset`` (``start``/``create``
        ledger rows) and only that directory is touched.  Re-running after the
        finalizer marker is written is a no-op (``finalize`` returns early).
        """
        targets = list(dirs) if dirs is not None else self.storage.preprocess_dirs(self.flow_id)
        kept, cleaned = [], []
        for d in targets:
            manifest = Path(d) / "manifest.csv"
            result = {"out_dir": str(d)}
            if manifest.is_file():
                result["manifest_sha256"] = sha256_file(manifest)
            if keep:
                finalize_preprocess(result, keep=True, ledger=self.storage,
                                    flow_id=self.flow_id)
                kept.append(str(d))
                self.storage.flow_event(self.flow_id, "preprocess_kept", out_dir=str(d))
            else:
                finalize_preprocess(result, keep=False, ledger=self.storage,
                                    flow_id=self.flow_id, reason=reason)
                cleaned.append(str(d))
                self.storage.flow_event(self.flow_id, "preprocess_cleaned",
                                        out_dir=str(d), reason=reason)
        return {"kept": kept, "cleaned": cleaned}

    # ---- telemetry -----------------------------------------------------
    def _write_telemetry(self, status: str) -> None:
        """Best-effort T33 telemetry write; never blocks finalization."""
        d = self._flow_dir()
        if d is None or not (d / "flow.json").exists():
            return
        try:
            from .telemetry import write_telemetry

            override = None if status == "reset" else status
            write_telemetry(d, outcome_override=override)
        except Exception:  # noqa: BLE001 - telemetry must not break cleanup
            return

    # ---- tracking ------------------------------------------------------
    def track_products(self) -> list[Path]:
        """Register this flow's product roots in the ledger (idempotent)."""
        paths: list[Path] = []
        for d in self.storage.flow_dirs(self.flow_id):
            paths.append(d)
        for owned in self.storage._flow_owned_paths(self.flow_id):
            paths.append(owned)
        for item in self.storage.apply_outputs():
            if item.get("flow_id") == self.flow_id:
                paths.append(Path(item["path"]))
        self.storage.track_many(paths, flow_id=self.flow_id, kind="flow_product")
        return paths

    def _tracked_roots(self) -> list[Path]:
        return self.storage.tracked(flow_id=self.flow_id)

    def _assert_deletable(self, path: Path, tracked: list[Path]) -> Path:
        root = self.storage.root.resolve()
        rp = self.storage.resolve(path)
        if not _is_inside(self.storage.root, rp):
            raise AsaError("F-001", f"refusing to delete outside data root: {rp}")
        if rp == root:
            raise AsaError("F-001", "refusing to delete the data root")
        rel = rp.relative_to(root)
        if rel.parts and rel.parts[0] in SHARED_CATEGORIES:
            raise AsaError("F-001", f"refusing to delete shared data: {rp}")
        if not any(rp == t.resolve() or t.resolve() in rp.parents for t in tracked):
            raise AsaError("F-001", f"refusing to delete untracked path: {rp}")
        return rp

    def _delete_tracked(self, path: Path, tracked: list[Path], *, category: str = "runs") -> dict:
        rp = self._assert_deletable(path, tracked)
        if not rp.exists() or rp.is_symlink():
            return {"path": str(rp), "bytes": 0, "files": 0, "missing": True}
        return self.storage._delete(rp, category=category, flow_id=self.flow_id)

    # ---- branches ------------------------------------------------------
    def _done(self, *, reason: str | None, cleanup: bool) -> dict:
        self.track_products()
        keep = self._keep_preprocess
        cleanup_res = (self.storage.cleanup_success(
            self.flow_id, keep_preprocess_data=keep) if cleanup else None)
        pre = (self._finalize_preprocess(keep=keep, reason="build_succeeded")
               if cleanup else {"kept": [], "cleaned": []})
        marker = self._write_marker("done", {
            "reason": reason,
            "cleanup": (cleanup_res or {}).get("mode"),
            "keep_preprocess": keep,
        })
        return self._result("done", changed=True, cleanup=cleanup_res,
                            marker=marker, preprocess=pre)

    def _failed(self, *, reason: str | None, cleanup: bool) -> dict:
        self.track_products()
        cleanup_res = self.storage.cleanup_failure(self.flow_id) if cleanup else None
        # R38/R42: a failed flow must not leave a partial preprocessing bundle.
        pre = (self._finalize_preprocess(keep=False, reason="flow_failed")
               if cleanup else {"kept": [], "cleaned": []})
        marker = self._write_marker("failed", {"reason": reason, "keep_preprocess": False})
        return self._result("failed", changed=True, cleanup=cleanup_res,
                            marker=marker, preprocess=pre)

    def _interrupted(self, *, reason: str, cleanup: bool) -> dict:
        flow_dirs = self.storage.flow_dirs(self.flow_id)
        if not flow_dirs and not cleanup:
            return self._result("interrupted", changed=False,
                                note="flow has no products (nothing to interrupt)")
        preprocess_dirs = self.storage.preprocess_dirs(self.flow_id)
        self.track_products()
        tracked = self._tracked_roots()
        mark = self.storage.mark_interrupted(self.flow_id, reason=reason, actor=self.actor)
        deleted: list[dict] = []
        kept: list[str] = []
        if cleanup:
            for base in self.storage.flow_dirs(self.flow_id):
                for f in sorted(base.rglob("*")):
                    if f.is_dir() or f.is_symlink() or not f.is_file():
                        continue
                    rel = f.relative_to(base).as_posix()
                    if rel in KEEP_INTERRUPTED or f.name in KEEP_INTERRUPTED:
                        kept.append(str(f))
                        continue
                    if self.exports.is_exported(f, flow_id=self.flow_id):
                        kept.append(str(f))
                        continue
                    res = self._delete_tracked(f, tracked)
                    if not res.get("missing"):
                        deleted.append(res)
                # drop empty directories left behind (never the flow root itself)
                for d in sorted((p for p in base.rglob("*") if p.is_dir()),
                                key=lambda p: len(str(p)), reverse=True):
                    try:
                        d.rmdir()
                    except OSError:
                        pass
            # unexported assets created by this flow (flow.json referenced)
            for owned in self.storage._flow_owned_paths(self.flow_id):
                if not owned.exists() or owned.is_symlink():
                    continue
                if self.exports.is_exported(owned, flow_id=self.flow_id):
                    kept.append(str(owned))
                    continue
                res = self._delete_tracked(owned, tracked, category="assets")
                if not res.get("missing"):
                    deleted.append(res)
        apply_res = self.finalize_apply_outputs() if cleanup else {"kept": [], "deleted": [], "changed": False}
        # R96: interrupted flows drop unexported intermediate bundles; the
        # cleanup row is written for every bundle that existed before the sweep.
        pre = (self._finalize_preprocess(keep=False, reason="interrupted",
                                         dirs=preprocess_dirs)
               if cleanup else {"kept": [], "cleaned": []})
        total_bytes = sum(int(r.get("bytes") or 0) for r in deleted)
        total_files = sum(int(r.get("files") or 0) for r in deleted)
        marker = self._write_marker("interrupted", {
            "reason": reason,
            "deleted_files": total_files,
            "deleted_bytes": total_bytes,
            "kept_exports": len(kept),
            "apply": {"kept": apply_res["kept"], "deleted": apply_res["deleted"]},
        })
        self.storage.flow_event(self.flow_id, "finalized", status="interrupted",
                                deleted_files=total_files, deleted_bytes=total_bytes,
                                kept_exports=len(kept))
        return self._result("interrupted", changed=True, deleted=deleted, kept=kept,
                            apply=apply_res, marker=marker, mark=mark, reason=reason,
                            preprocess=pre)

    def _reset(self, *, reason: str, exported: list[dict]) -> dict:
        existing = [r for r in self.storage.resets()
                    if r.get("flow_id") == self.flow_id and r.get("action") == "reset"]
        has_products = bool(self.storage.flow_dirs(self.flow_id))
        if not has_products:
            for owned in self.storage._flow_owned_paths(self.flow_id):
                if owned.exists():
                    has_products = True
                    break
        if existing and not has_products:
            return self._result("reset", changed=False, idempotent=True, row=existing[-1])
        # Archive *first*: storage.reset writes history/<flow>-<ts>.zip before it
        # removes flow products and assets (R96.5).
        preprocess_dirs = self.storage.preprocess_dirs(self.flow_id)
        self.track_products()
        owned = [p.resolve() for p in self.storage._flow_owned_paths(self.flow_id)]
        flow_dirs = [p.resolve() for p in self.storage.flow_dirs(self.flow_id)]

        def _belongs(row: dict) -> bool:
            if row.get("flow_id") == self.flow_id:
                return True
            src = Path(row.get("source_path") or "").expanduser()
            try:
                src = src.resolve()
            except OSError:
                return False
            return any(src == o or o in src.parents for o in owned + flow_dirs)

        candidates = list(exported) + [
            {"path": row.get("export_path"), "kind": row.get("kind"),
             "sha256": row.get("sha256"), "source": row.get("source_path")}
            for row in self.exports.rows() if _belongs(row)
        ]
        exports, seen = [], set()
        for item in candidates:
            key = (str(item.get("path")), item.get("kind"))
            if item.get("path") and key not in seen:
                seen.add(key)
                exports.append(item)
        res = self.storage.reset(self.flow_id, reason=reason, archive=True, actor=self.actor,
                                 exported=exports)
        # Reset deletes the flow products (archive first); record the bundle
        # cleanup explicitly so its lifecycle is visible in the ledger too.
        pre = self._finalize_preprocess(keep=False, reason="reset", dirs=preprocess_dirs)
        return self._result("reset", changed=True, archive=res.get("archive"),
                            deleted=res.get("deleted") or [], reset=res, reason=reason,
                            preprocess=pre)

    # ---- apply outputs -------------------------------------------------
    _ALL_FLOWS = object()

    def finalize_apply_outputs(self, *, flow_id=_ALL_FLOWS) -> dict:
        """Delete half-written apply outputs; keep completed (report.json) ones.

        With no ``flow_id`` argument the sweep is scoped to *this* finalizer's
        flow (used by the interrupted lifecycle).  Passing ``flow_id=None``
        explicitly sweeps **all** flows (startup reaper / global cleanup);
        passing a flow id scopes to that flow.  Only paths present in the apply
        ledger are considered; unrelated directories are never touched.
        """
        target_flow = self.flow_id if flow_id is self._ALL_FLOWS else flow_id
        kept, deleted = [], []
        for item in self.storage.apply_outputs():
            if target_flow and item.get("flow_id") not in (target_flow, None):
                continue
            p = Path(item["path"])
            if not p.exists() or p.is_symlink():
                continue
            if _apply_complete(p) or self.exports.is_exported(p, flow_id=target_flow or None):
                kept.append(str(p))
                continue
            if any(self.exports.is_exported(f, flow_id=target_flow or None)
                   for f in p.rglob("*") if f.is_file()):
                # the partial directory itself contains an exported artifact
                kept.append(str(p))
                continue
            try:
                self.storage.track(p, flow_id=item.get("flow_id") or target_flow,
                                   kind="apply_output")
                res = self.storage._delete(p, category="runs",
                                           flow_id=item.get("flow_id") or target_flow)
            except (AsaError, OSError):
                continue
            if not res.get("missing"):
                deleted.append(res)
        return {"kept": kept, "deleted": deleted, "changed": bool(deleted)}

    # ---- result --------------------------------------------------------
    def _result(self, status: str, *, changed: bool, idempotent: bool = False,
                deleted: list[dict] | None = None, kept: list[str] | None = None,
                cleanup: dict | None = None, marker: dict | None = None,
                archive: dict | None = None, apply: dict | None = None,
                reset: dict | None = None, row: dict | None = None,
                mark: dict | None = None, reason: str | None = None,
                preprocess: dict | None = None,
                note: str | None = None) -> dict:
        deleted = deleted or []
        total_bytes = sum(int(d.get("bytes") or 0) for d in deleted)
        total_files = sum(int(d.get("files") or 0) for d in deleted)
        out = {
            "schema": FINALIZE_SCHEMA,
            "flow_id": self.flow_id,
            "status": status,
            "changed": bool(changed),
            "idempotent": bool(idempotent),
            "deleted": [d.get("path") for d in deleted],
            "deleted_files": total_files,
            "deleted_bytes": total_bytes,
            "kept_exports": kept or [],
            "marker": marker,
        }
        if reason is not None:
            out["reason"] = reason
        if note:
            out["note"] = note
        if cleanup is not None:
            out["cleanup"] = cleanup
        if archive is not None:
            out["archive"] = archive
        if apply is not None:
            out["apply"] = apply
        if reset is not None:
            out["reset"] = reset
        if row is not None:
            out["reset_record"] = row
        if mark is not None:
            out["interrupted"] = mark
        if preprocess is not None:
            out["preprocess"] = preprocess
        return out


def finalize_flow(storage: StorageManager, flow_id: str, status: str = "done",
                  **kwargs) -> dict:
    """Convenience wrapper used by runtime/watchdog/service."""
    return FlowFinalizer(storage, flow_id, actor=kwargs.pop("actor", "flow_finalizer")) \
        .finalize(status, **kwargs)


def finalize_apply_outputs(storage: StorageManager, flow_id: str | None = None) -> dict:
    """Startup/shutdown sweep for half-written apply outputs (R96.4).

    ``flow_id=None`` sweeps every flow's apply ledger rows; a concrete flow id
    scopes the sweep to that flow.
    """
    return FlowFinalizer(storage, flow_id or "apply").finalize_apply_outputs(flow_id=flow_id)
