"""Application service used by pywebview js_api and the dev HTTP server."""
from __future__ import annotations

import atexit
import copy
import csv
import functools
import json
import os
import shutil
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from ..agents.lifecycle import FlowLifecycle
from ..agents.orchestrator import RunConfig, run_pipeline
from ..agents.tools import AgentTools
from ..core.apply import apply_path
from ..core.asset import load_asset
from ..core.assetpack import export_asset as export_asset_pack, import_asset as import_asset_pack
from ..core.errors import AsaError
from ..core.finalize import FlowFinalizer, finalize_apply_outputs
from ..core.knowledge import KnowledgeBase
from ..core.knowledgepack import (
    export_knowledge_pack as export_knowledge_pack_core,
    import_knowledge_pack as import_knowledge_pack_core,
    list_knowledge_packs as list_knowledge_packs_core,
)
from ..core.only_preprocess import apply_preprocessing_only, inspect_windows
from ..core.preprocess import cleanup_preprocess, preprocess_dataset
from ..core.preprocessed_input import (
    apply_unit_labels,
    build_from_preprocessed,
    validate_preprocessed_bundle,
)
from ..core.readers import Dataset, read_dataset
from ..core.records import default_unit_kind, records_from_dataset
from ..core.retrieval import RetrievalService, SearchBudget
from ..core.secrets import decrypt_secret, encrypt_secret
from ..core.split import manual_train_val
from ..core.split_plan import validate_split_choice
from ..core.storage import CATEGORIES, StorageManager
from ..core.watchdog import WatchdogSupervisor, startup_reap
from ..core.web import WebClient
from ..tools.preprocess import PreprocessSpec
from ..llm.provider import ChatProvider
from . import dialogs


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _storage_limit_snapshot(usage: dict) -> dict:
    """Fields the settings UI needs when a limit change is rejected (R38/t20)."""
    keys = ("limit_gb", "config_limit_gb", "max_limit_gb", "effective_limit_gb",
            "recommended_limit_gb", "recommended_fraction", "disk_free_gb",
            "disk_total_gb", "limit_source", "limit_warning", "over_max",
            "adopt_available")
    return {k: usage.get(k) for k in keys}


AGENT_ROLES = ("supervisor", "coordinator", "analyst", "evidence", "method")


def _empty_like(dataset: Dataset) -> Dataset:
    """Empty Dataset used as the val slot for CV protocols (no val path)."""
    return Dataset(units=[], source_format=dataset.source_format, sfreq=dataset.sfreq,
                   channels=dataset.channels, classes=dataset.classes,
                   label_map=dataset.label_map, unit_mapping=dataset.unit_mapping)


def _guarded(kind: str):
    """D6/F-323: serialize write operations at the service boundary.

    The UI lock is not a security boundary; a second tab (or a direct API call)
    must get ``F-323`` instead of corrupting a running build / import / cleanup.
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            try:
                self._begin_write(kind)
            except AsaError as exc:
                return {"ok": False, "code": exc.code, "message": exc.message,
                        "detail": exc.detail}
            try:
                return fn(self, *args, **kwargs)
            finally:
                self._end_write()
        return wrapper
    return decorator


def _coerce_int(value, name: str, default=None):
    if value in (None, ""):
        if default is not None:
            return default
        raise AsaError("F-001", f"{name} is required", {"reason": "SPLIT_PARAMS_INVALID"})
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AsaError("F-001", f"{name} must be an integer, got {value!r}",
                       {"reason": "SPLIT_PARAMS_INVALID"}) from exc


def _default_agent_details() -> dict:
    """Per-node topology state; deliberately independent from ``agents()``."""
    details = {}
    for role in AGENT_ROLES:
        details[role] = {"role": role, "state": "idle", "activity": "",
                         "round": 0, "rounds_total": 0, "error": None}
    details["build"] = {"role": "build", "state": "idle", "activity": "",
                        "round": 0, "rounds_total": 0, "error": None}
    details["result"] = {"role": "result", "state": "idle", "activity": "",
                         "asset": None, "asset_name": None, "ba": None,
                         "round": 0, "rounds_total": 0, "error": None}
    return details


def default_config_path() -> Path:
    return Path.home() / ".config" / "asa-studio-v2" / "config.json"


DEFAULT_SETTINGS = {
    "data_root": str(Path.home() / "ASAStudio"),
    "api_key_enc": "",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-chat",
    "storage_limit_gb": None,
    "auto_approve": True,
    "language": "zh",
    "help_seen": False,
    "agent_max_output_tokens": 80_000,
    "agent_max_versions": 4,
}


class AppService:
    def __init__(self, config_path: str | Path | None = None, provider_factory=None,
                 dialog_backend=None, approval_timeout_s: float = 900.0):
        self.config_path = Path(config_path or default_config_path())
        self.provider_factory = provider_factory or ChatProvider
        self.approval_timeout_s = float(approval_timeout_s)
        self.settings = self._load_settings()
        self._migrate_plaintext_key()
        # The desktop shell attaches the pywebview window after creation; tests
        # inject ``dialog_backend`` to exercise the picker contract headlessly.
        self.dialog_window = None
        self.dialog_backend = dialog_backend
        self._lock = threading.Lock()
        # D6/F-323: one non-blocking write token shared by every mutating RPC.
        self._write_gate = threading.Lock()
        self._ui_busy: str | None = None
        self._job = {"status": "idle", "phase": "idle", "round": 0, "rounds_total": 0,
                     "rounds_remaining": 0, "message": "", "ba": None, "error": None, "asset": None,
                     "agents": {}, "votes": {}, "pending_approval": None,
                     "flow_id": None, "cleanup": None}
        self._agent_details = _default_agent_details()
        self._approval_event = None
        self._approval_decision = None
        self._approval_log: list[dict] = []
        # R96 lifecycle: resident watchdog + one running job/flow guard.
        self._watchdog: WatchdogSupervisor | None = None
        self._lifecycle: FlowLifecycle | None = None
        self._flow_id: str | None = None
        self._started = False
        self._startup_recovery: dict | None = None
        self._last_finalize: dict | None = None
        self._apply_progress: dict | None = None

    # ---- write mutex (D6/F-323) ----
    def _begin_write(self, kind: str) -> None:
        if not self._write_gate.acquire(blocking=False):
            busy = self._ui_busy
            raise AsaError("F-323", f"另一个操作正在进行：{busy or 'busy'}",
                           {"reason": "BUSY", "busy": busy})
        self._ui_busy = kind

    def _end_write(self) -> None:
        self._ui_busy = None
        try:
            self._write_gate.release()
        except RuntimeError:  # pragma: no cover - defensive (double release)
            pass

    @contextmanager
    def _exclusive(self, kind: str):
        self._begin_write(kind)
        try:
            yield
        finally:
            self._end_write()

    def busy(self) -> str | None:
        """Current write kind (``build``/``apply``/``import``/...), or ``None``."""
        return self._ui_busy

    # ---- lifecycle / watchdog (R96) ----
    def start(self) -> dict:
        """Startup reaper + resident watchdog (idempotent)."""
        if self._started:
            return {"ok": True, "started": True, "recovery": self._startup_recovery}
        try:
            root, _, _ = self._paths()
            storage = self._storage()
            self._startup_recovery = startup_reap(root, storage=storage, cleanup=True)
            self._watchdog = WatchdogSupervisor(root).start()
            self._started = True
            atexit.register(self.close)
            return {"ok": True, "started": True, "recovery": self._startup_recovery,
                    "watchdog_pid": self._watchdog.pid}
        except Exception as exc:  # noqa: BLE001 - headless/dev boxes may restrict spawn
            self._started = True
            return {"ok": False, "started": False, "code": getattr(exc, "code", "F-001"),
                    "message": str(exc)}

    def ensure_started(self) -> None:
        if not self._started:
            self.start()

    def close(self) -> dict:
        """Normal shutdown (R96.2): cancel job -> interrupted -> cleanup -> stop watchdog."""
        with self._lock:
            guard = self._lifecycle
            running = self._job.get("status") == "running"
            flow_id = self._flow_id
        result = {"ok": True}
        # Wake a pending approval gate so the worker can exit on shutdown.
        with self._lock:
            if self._approval_event is not None:
                self._approval_decision = False
                self._approval_event.set()
        cleanup = None
        if guard is not None and running:
            result["lifecycle"] = guard.interrupt("normal shutdown")
            cleanup = (result["lifecycle"].get("cleanup") or {})
        elif guard is not None and not guard.finished:
            fin = guard.finish("failed", "service closed")
            cleanup = (fin.get("cleanup") or {})
        if cleanup:
            self._last_finalize = cleanup
        if self._watchdog is not None:
            self._watchdog.stop()
            self._watchdog = None
        self._started = False
        with self._lock:
            if self._job.get("status") == "running":
                self._mark_agents_failed("正常关闭：任务已中断")
                self._job.update(status="interrupted", phase="interrupted",
                                 message="interrupted by normal shutdown",
                                 rounds_remaining=0, flow_id=flow_id,
                                 cleanup=cleanup)
            self._lifecycle = None
            self._flow_id = None
        return result

    def lifecycle_status(self) -> dict:
        return {
            "started": self._started,
            "watchdog": self._watchdog is not None and self._watchdog.alive,
            "watchdog_pid": self._watchdog.pid if self._watchdog else None,
            "flow_id": self._flow_id,
            "job": self._lifecycle.job if self._lifecycle else None,
            "recovery": self._startup_recovery,
            "last_finalize": self._last_finalize,
        }

    # ---- lifecycle/cleanup reporting (R96; t11) ----
    def _finalized_records(self) -> list[dict]:
        root, _, _ = self._paths()
        rows: list[dict] = []
        seen: set[str] = set()
        for base in (root / "runs" / "flows", root / "runs"):
            if not base.is_dir():
                continue
            for d in sorted(base.iterdir()):
                if not d.is_dir() or d.name in seen:
                    continue
                flow_path = d / "flow.json"
                marker_path = d / "finalized.json"
                if not flow_path.is_file() and not marker_path.is_file():
                    continue
                flow = _read_json(flow_path, {}) or {}
                marker = _read_json(marker_path, {}) or {}
                interrupted = _read_json(d / "interrupted.json", {}) or {}
                flow_id = str(flow.get("flow_id") or marker.get("flow_id") or d.name)
                if flow_id in seen:
                    continue
                seen.add(flow_id)
                size, files = self._dir_size(d)
                rows.append({
                    "flow_id": flow_id,
                    "dir": str(d),
                    "phase": flow.get("phase"),
                    "finalized_status": marker.get("status"),
                    "finalized_at": marker.get("finalized_at") or interrupted.get("interrupted_at"),
                    "reason": marker.get("reason") or interrupted.get("reason"),
                    "actor": marker.get("actor") or interrupted.get("actor"),
                    "deleted_files": marker.get("deleted_files"),
                    "deleted_bytes": marker.get("deleted_bytes"),
                    "kept_exports": marker.get("kept_exports"),
                    "apply": marker.get("apply"),
                    "kept_files": marker.get("kept"),
                    "flow_dir_bytes": size,
                    "flow_dir_files": files,
                })
        return rows

    @staticmethod
    def _recovery_changed(recovery: dict | None) -> bool:
        """True only when the startup reaper actually deleted/reclaimed something."""
        if not recovery:
            return False
        reaped = recovery.get("reaped") or {}
        apply = recovery.get("apply") or {}
        recovered = recovery.get("recover") or {}
        buckets = [
            reaped.get("interrupted"), reaped.get("killed"),
            apply.get("deleted"), recovered.get("removed_tmp"),
            recovered.get("released_locks"), recovered.get("interrupted"),
            recovered.get("orphan_dirs"), recovered.get("reclaimed"),
        ]
        return any(bool(b) for b in buckets)

    def recovery_report(self) -> dict:
        """Startup reaper result + per-flow finalized/interrupted summaries."""
        try:
            storage = self._storage()
            rows = self._finalized_records()
            finalized = [r for r in rows if r.get("finalized_status")]
            interrupted = [r for r in rows if not r.get("finalized_status")
                           and r.get("phase") == "interrupted"]
            recovery = self._startup_recovery or {}
            return {
                "ok": True,
                "started": self._started,
                "watchdog": self._watchdog is not None and self._watchdog.alive,
                "watchdog_pid": self._watchdog.pid if self._watchdog else None,
                "recovery": recovery,
                "reaped": (recovery or {}).get("reaped") or {},
                "apply": (recovery or {}).get("apply") or {},
                "recover": (recovery or {}).get("recover") or {},
                "finalized": finalized,
                "interrupted": interrupted,
                "apply_outputs": storage.apply_outputs(),
                "last_finalize": self._last_finalize,
                "has_changes": self._recovery_changed(recovery) or bool(interrupted),
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"), "message": str(exc)}

    def list_flows(self) -> list[dict]:
        """Flows visible to the storage/reset UI (flow dirs with flow.json)."""
        try:
            storage = self._storage()
            return self._flow_rows(storage)
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _flow_export_rows(storage: StorageManager, flow_id: str) -> list[dict]:
        owned = [p.resolve() for p in storage._flow_owned_paths(flow_id)]
        dirs = [p.resolve() for p in storage.flow_dirs(flow_id)]
        rows = []
        for row in storage.exports.rows():
            if row.get("flow_id") == flow_id:
                rows.append(row)
                continue
            src = Path(str(row.get("source_path") or "")).expanduser()
            try:
                src = src.resolve()
            except OSError:
                continue
            if any(src == o or o in src.parents for o in owned + dirs):
                rows.append(row)
        return rows

    def _flow_rows(self, storage: StorageManager) -> list[dict]:
        rows = []
        seen = set()
        for rec in self._finalized_records():
            flow_id = rec["flow_id"]
            seen.add(flow_id)
            exports = self._flow_export_rows(storage, flow_id)
            rows.append({**rec,
                         "is_current": flow_id == self._flow_id,
                         "exports": len(exports),
                         "exported_sources": len(storage.exported_sources(flow_id=flow_id)),
                         "apply_outputs": [a for a in storage.apply_outputs()
                                           if a.get("flow_id") == flow_id]})
        return rows

    def reset_preview(self, req: dict) -> dict:
        """Show the reset archive/delete/keep manifest before confirmation (R96.5)."""
        req = req or {}
        flow_id = req.get("flow_id") or self._flow_id
        if not flow_id:
            return {"ok": False, "code": "F-001", "message": "flow_id is required"}
        try:
            storage = self._storage()
            flow_dirs = storage.flow_dirs(str(flow_id))
            owned = [p for p in storage._flow_owned_paths(str(flow_id)) if p.exists()]
            if not flow_dirs and not owned:
                return {"ok": False, "code": "F-001",
                        "message": f"flow not found or already reset: {flow_id}"}
            flow = next((rec for rec in self._finalized_records()
                         if rec["flow_id"] == flow_id), None)
            files, skipped, assets = storage._collect_archive(str(flow_id))
            archive_files = [{"path": name, "bytes": p.stat().st_size}
                             for name, p in sorted(files.items())]
            delete_rows = []
            for d in flow_dirs:
                size, count = self._dir_size(d)
                delete_rows.append({"kind": "flow_dir", "path": str(d),
                                    "bytes": size, "files": count})
            for p in owned:
                size, count = self._dir_size(p) if p.is_dir() else (p.stat().st_size, 1)
                delete_rows.append({"kind": "asset" if p.is_dir() else "path",
                                    "path": str(p), "bytes": size, "files": count})
            apply_rows = [a for a in storage.apply_outputs()
                          if a.get("flow_id") == flow_id]
            export_rows = self._flow_export_rows(storage, str(flow_id))
            keep_rows = [
                {"kind": "export", "path": r.get("export_path"),
                 "source": r.get("source_path"), "sha256": r.get("sha256")}
                for r in export_rows
            ]
            for a in apply_rows:
                if a.get("state") == "done":
                    keep_rows.append({"kind": "apply_output", "path": a["path"]})
            archive_path_hint = str(storage.history_dir / f"{flow_id}-<timestamp>.zip")
            total_bytes = sum(r["bytes"] for r in delete_rows)
            total_files = sum(r["files"] for r in delete_rows)
            return {
                "ok": True,
                "flow_id": str(flow_id),
                "flow": flow,
                "archive": {
                    "path_hint": archive_path_hint,
                    "schema": "asa.reset-archive/v1",
                    "files": len(archive_files),
                    "bytes": sum(f["bytes"] for f in archive_files),
                    "entries": archive_files,
                    "skipped": skipped,
                    "assets": assets,
                    "note": "先归档小文件（flow/日志/报告/工件 JSON + MANIFEST 哈希 + exported），再删除任务产物",
                },
                "delete": delete_rows,
                "delete_bytes": total_bytes,
                "delete_files": total_files,
                "keep": keep_rows,
                "shared_keep": ["cache", "knowledge", "imports", "history", "exports",
                                "watchdog", "toolenv", "数据根外的用户源文件"],
                "exports": export_rows,
                "apply_outputs": apply_rows,
                "warning": "重置会删除该 flow 的任务产物与该 flow 创建且未被导出的资产；"
                           "先写 history 归档。此操作不可撤销。",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"), "message": str(exc)}

    @_guarded("maintenance")
    def cleanup_apply_outputs(self, req: dict | None = None) -> dict:
        """Delete half-written apply outputs only (completed ones are kept)."""
        try:
            flow_id = (req or {}).get("flow_id") or self._flow_id
            storage = self._storage()
            res = finalize_apply_outputs(storage, flow_id=flow_id or None)
            return {"ok": True, "result": res, "apply_outputs": storage.apply_outputs()}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"), "message": str(exc)}

    # ---- settings ----
    def _migrate_plaintext_key(self) -> None:
        key = self.settings.pop("api_key", "")
        if not key:
            return
        try:
            self.settings["api_key_enc"] = encrypt_secret(key, self.config_path)
            self._write_settings()
        except Exception:  # noqa: BLE001 - keep key in memory if crypto unavailable
            self.settings["api_key_enc"] = ""

    def adopt_storage_max(self, req: dict | None = None) -> dict:
        """Persist the current dynamic maximum as the configured limit (R38/t20).

        Core decides the maximum from disk free × 90% and never writes the user
        config itself; this service supplies the save callback and returns the
        refreshed report (with ``adopted/saved/previous_config_limit_gb``).
        """
        try:
            storage = self._storage()
            def _save(value):
                self.settings["storage_limit_gb"] = value
                self._write_settings()
            res = storage.adopt_max(save=_save)
            report = self.storage_report()
            report.update({
                "adopted": True,
                "saved": True,
                "storage_limit_gb": res.get("storage_limit_gb"),
                "previous_config_limit_gb": res.get("previous_config_limit_gb"),
            })
            return report
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"),
                    "message": str(exc), "detail": getattr(exc, "detail", None) or {}}

    def _write_settings(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            self.config_path.chmod(0o600)
        except OSError:
            pass

    def _resolve_api_key(self, override: str | None = None) -> str:
        if override:
            return override
        for env in ("ASA_STUDIO_API_KEY", "DEEPSEEK_API_KEY"):
            if os.environ.get(env):
                return os.environ[env]
        blob = self.settings.get("api_key_enc") or ""
        if not blob:
            return ""
        try:
            return decrypt_secret(blob, self.config_path)
        except Exception:  # noqa: BLE001
            return ""

    def _load_settings(self) -> dict:
        s = dict(DEFAULT_SETTINGS)
        if self.config_path.exists():
            try:
                s.update(json.loads(self.config_path.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                pass
        return s

    def get_settings(self) -> dict:
        s = dict(self.settings)
        key = self._resolve_api_key()
        if key:
            source = "env" if (os.environ.get("ASA_STUDIO_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")) else "config"
            s["api_key_hint"] = "***" + key[-4:]
            s["api_key_source"] = source
        s.pop("api_key_enc", None)
        return s

    @_guarded("settings")
    def save_settings(self, patch: dict) -> dict:
        if isinstance(patch, dict):
            with self._lock:
                running = self._job.get("status") == "running"
            if running and "agent_max_output_tokens" in patch and int(
                    patch["agent_max_output_tokens"]) != int(
                    self.settings.get("agent_max_output_tokens") or 80_000):
                raise AsaError(
                    "F-001",
                    "单次输出 token 上限在构建运行中不可修改；请等任务结束后再改",
                    {"reason": "SETTINGS_LOCKED_WHILE_RUNNING"})
            if running and "agent_max_versions" in patch and int(
                    patch["agent_max_versions"]) != int(
                    self.settings.get("agent_max_versions") or 4):
                raise AsaError(
                    "F-001",
                    "审计轮数上限在构建运行中不可修改；请等任务结束后再改",
                    {"reason": "SETTINGS_LOCKED_WHILE_RUNNING"})
        new_key = patch.pop("api_key", None) if isinstance(patch, dict) else None
        if new_key:
            self.settings["api_key_enc"] = encrypt_secret(new_key, self.config_path)
        for k, v in patch.items():
            if k in DEFAULT_SETTINGS and v not in (None, ""):
                self.settings[k] = v
        self.settings.pop("api_key", None)
        self._write_settings()
        return self.get_settings()

    def _paths(self) -> tuple[Path, Path, Path]:
        root = Path(self.settings["data_root"])
        return root, root / "assets", root / "runs"

    def _knowledge_root(self) -> Path:
        """R25/R40: knowledge packs live next to assets under the data root."""
        root, _, _ = self._paths()
        return root / "knowledge"

    def _storage(self) -> StorageManager:
        """Configured limit (None = disk-derived recommendation, R38/t17)."""
        root, _, _ = self._paths()
        raw = self.settings.get("storage_limit_gb")
        return StorageManager(root, raw)

    @staticmethod
    def _dir_size(path: Path) -> tuple[int, int]:
        total = files = 0
        for f in path.rglob("*"):
            if f.is_file() and not f.is_symlink():
                try:
                    total += f.stat().st_size
                    files += 1
                except OSError:
                    continue
        return total, files

    def _asset_dir(self, ref: str) -> Path:
        """Resolve an asset name or path and refuse anything outside ``assets/``."""
        _, assets_dir, _ = self._paths()
        if not ref:
            raise AsaError("F-273", "asset is required")
        raw = Path(str(ref)).expanduser()
        cand = raw if raw.is_absolute() else assets_dir / raw
        if cand.name == "asset.json":
            cand = cand.parent
        cand = cand.resolve()
        root = assets_dir.resolve()
        if not str(cand).startswith(str(root) + os.sep):
            raise AsaError("F-001", f"asset path is outside the assets root: {cand}")
        if not (cand / "asset.json").exists():
            raise AsaError("F-273", f"asset not found: {cand}")
        return cand

    # ---- read-only ----
    def inspect(self, path: str) -> dict:
        try:
            ds = read_dataset(path)
            result = {
                "ok": True,
                "format": ds.source_format,
                "units": len(ds.units),
                "subjects": len({u.subject for u in ds.units}),
                "classes": sorted({str(u.label) for u in ds.units if u.label is not None}),
                "sfreq": ds.sfreq,
                "channels": ds.channels,
                "channel_counts": (getattr(ds, "alignment", None) or {}).get("raw_counts"),
                "alignment": getattr(ds, "alignment", None),
                "missing_labels": sum(1 for u in ds.units if u.label is None),
                "sample_units": [u.unit_id for u in ds.units[:5]],
            }
            warnings = []
            alignment = getattr(ds, "alignment", None) or {}
            if alignment.get("raw_counts") and len(alignment["raw_counts"]) > 1:
                counts = ", ".join(f"{k} 通道×{v}" for k, v in alignment["raw_counts"].items())
                warnings.append(
                    f"通道数不一致（{counts}）；已按共同通道对齐为 "
                    f"{alignment.get('n_channels')} 个，构建使用对齐后的通道")
            if result["missing_labels"]:
                warnings.append(
                    f"{result['missing_labels']} 个单元没有标签；构建前请提供标签表 "
                    f"（unit_id/file_name + label/true_label）")
            result["warnings"] = warnings
            # R63: the read entry point records the imports pointer manifest so a
            # later build can re-check the source instead of copying it.
            result["import"] = self._register_import_pointer(
                path,
                dims={"units": result["units"], "subjects": result["subjects"],
                      "classes": len(result["classes"]),
                      "channels": len(ds.channels or [])},
                unit=default_unit_kind(ds),
                subject_mapping=ds.unit_mapping,
            )
            return result
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-010"), "message": str(exc)}

    # ---- imports pointer manifest (R63) ----
    def _register_import_pointer(self, path: str | Path, *, kind: str = "dataset",
                                 dims: dict | None = None, unit: str | None = None,
                                 subject_mapping: dict | None = None,
                                 flow_id: str | None = None,
                                 compute_hash: bool | None = None) -> dict:
        """Register one pointer (idempotent per source path + flow).

        Imports never copy the source.  Registration is best-effort for read
        entry points: a failure returns ``{"error": ...}`` and never breaks
        inspect/build.
        """
        try:
            src = Path(path).expanduser()
            if not src.exists():
                raise AsaError("F-070", f"import source not found: {src}")
            target = str(src.resolve())
            storage = self._storage()
            for existing in storage.list_imports():
                if (existing.get("source_path") == target
                        and existing.get("flow_id") == flow_id):
                    return {**existing, "already_registered": True}
            if compute_hash is None:
                compute_hash = src.is_file() and src.stat().st_size <= 64 * 1024 * 1024
            return storage.register_import(
                None, src, kind=kind, dims=dims, unit=unit,
                subject_mapping=subject_mapping, flow_id=flow_id,
                compute_hash=bool(compute_hash),
            )
        except Exception as exc:  # noqa: BLE001 - pointer bookkeeping is not fatal
            return {"error": getattr(exc, "message", str(exc)),
                    "code": getattr(exc, "code", "F-070")}

    @_guarded("import")
    def import_data(self, req: dict) -> dict:
        """Import wizard entry point: record a pointer manifest (never copies)."""
        req = req or {}
        raw = str(req.get("src") or req.get("path") or "").strip()
        if not raw:
            return {"ok": False, "code": "F-001", "message": "import source path is required"}
        pointer = self._register_import_pointer(
            raw, kind=str(req.get("kind") or "dataset"),
            dims=req.get("dims"), unit=req.get("unit"),
            subject_mapping=req.get("subject_mapping"),
            flow_id=req.get("flow_id"),
        )
        if pointer.get("error"):
            return {"ok": False, "code": pointer.get("code", "F-070"),
                    "message": pointer["error"]}
        return {"ok": True, "import": pointer, "imports": self.list_imports()["imports"]}

    def list_imports(self) -> dict:
        """Read entry point for the imports pointer manifest (R63)."""
        try:
            storage = self._storage()
            rows = storage.list_imports()
            return {"ok": True, "imports": rows,
                    "index": str(storage.imports_index),
                    "index_exists": storage.imports_index.exists()}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": "F-001", "message": str(exc), "imports": []}

    def check_imports(self) -> dict:
        """Re-hash registered pointers; reports missing/changed sources (R63)."""
        try:
            return {"ok": True, **self._storage().check_imports()}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": "F-001", "message": str(exc)}

    def web_usage(self) -> dict:
        """Read the R27 Search/Fetch usage+cost ledger written by ``WebClient``."""
        root, _, _ = self._paths()
        path = root / "usage" / "web_usage.jsonl"
        rows = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001 - a torn line must not break the UI
                    continue
        charged = [r for r in rows if r.get("charged")]
        return {"ok": True, "path": str(path), "calls": len(rows),
                "charged": len(charged),
                "cost_cny": round(sum(float(r.get("cost_cny") or 0.0) for r in charged), 6),
                "events": rows[-200:]}

    def list_assets(self) -> list[dict]:
        _, assets_dir, _ = self._paths()
        rows = []
        if assets_dir.exists():
            for d in sorted(assets_dir.iterdir()):
                f = d / "asset.json"
                if not f.exists():
                    continue
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                metrics = (obj.get("validation") or {}).get("metrics") or {}
                adaptation = obj.get("adaptation") or {"kind": "none"}
                feature_scope = (obj.get("method") or {}).get("feature_scope") or "unit"
                batch_only = feature_scope == "batch" or                     bool(adaptation.get("requires_batch")) or \
                    adaptation.get("kind") in ("ea", "coral", "self_training") or \
                    bool(adaptation.get("kind", "none") not in ("none",))
                size, files = self._dir_size(d)
                rows.append({
                    "name": obj.get("name") or obj.get("asset_id") or d.name,
                    "version": obj.get("version"),
                    "asset_class": obj.get("asset_class") or "full",
                    "ba": metrics.get("balanced_accuracy"),
                    "auc": metrics.get("auc"),
                    "n": metrics.get("n"),
                    "license": obj.get("license"),
                    "adaptation": adaptation.get("kind") or "none",
                    "feature_scope": feature_scope,
                    "requires_batch": batch_only,
                    "apply_modes": ["batch"] if batch_only else ["batch", "single", "segment"],
                    "size_bytes": size,
                    "n_files": files,
                    "path": str(d),
                })
        return rows

    # ---- storage (R38/R57/R85) ----
    def storage_report(self) -> dict:
        try:
            storage = self._storage()
            usage = storage.report()
            usage["ok"] = True
            export_rows = storage.exports.rows()
            usage["exports"] = {
                "rows": export_rows,
                "check": storage.exports.check(),
                "current_flow": self._flow_id,
                "current": [r for r in export_rows if r.get("flow_id") == self._flow_id],
                "count": len(export_rows),
            }
            usage["apply_outputs"] = storage.apply_outputs()
            usage["flows"] = self._flow_rows(storage)
            usage["interrupted"] = storage.interrupted_flows()
            usage["last_finalize"] = self._last_finalize
            return usage
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-080"), "message": str(exc)}

    @_guarded("maintenance")
    def set_storage_limit(self, req: dict) -> dict:
        """Strict settings setter (R38/t17): invalid input returns F-001, never raises.

        The UI may send strings/NaN/Infinity/oversized numbers; validation and the
        dynamic disk maximum live in ``StorageManager.set_limit_gb``.
        """
        req = req or {}
        storage = self._storage()
        raw = req.get("storage_limit_gb")
        if "storage_limit_gb" in req and (raw is None or (isinstance(raw, str) and not raw.strip())):
            # Empty settings field means "use the dynamic maximum (90% free disk)".
            self.settings["storage_limit_gb"] = None
            self._write_settings()
            return self.storage_report()
        try:
            allow_over = bool(req.get("allow_over_max")
                              or req.get("allow_over_recommended"))
            usage = storage.set_limit_gb(
                req.get("storage_limit_gb"), allow_over_max=allow_over)
        except AsaError as exc:
            current = storage.usage()
            return {
                "ok": False, "code": exc.code, "message": exc.message,
                "detail": exc.detail or {},
                **_storage_limit_snapshot(current),
            }
        except Exception as exc:  # noqa: BLE001 - never crash the settings dialog
            current = storage.usage()
            return {
                "ok": False, "code": "F-001", "message": str(exc),
                "detail": {"reason": "INVALID_LIMIT"},
                **_storage_limit_snapshot(current),
            }
        # Store the effective (validated) value; report reflects the new manager.
        self.settings["storage_limit_gb"] = usage["limit_gb"]
        self._write_settings()
        return self.storage_report()

    @_guarded("maintenance")
    def adopt_storage_max(self, req: dict | None = None) -> dict:
        """Persist the current dynamic maximum as the configured limit (R38/t20).

        Core decides the maximum from disk free × 90% and never writes the user
        config itself; this service supplies the save callback and returns the
        refreshed report (with ``adopted/saved/previous_config_limit_gb``).
        """
        try:
            storage = self._storage()
            def _save(value):
                self.settings["storage_limit_gb"] = value
                self._write_settings()
            res = storage.adopt_max(save=_save)
            report = self.storage_report()
            report.update({
                "adopted": True,
                "saved": True,
                "storage_limit_gb": res.get("storage_limit_gb"),
                "previous_config_limit_gb": res.get("previous_config_limit_gb"),
            })
            return report
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"),
                    "message": str(exc), "detail": getattr(exc, "detail", None) or {}}

    def _write_settings(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(self.settings, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            self.config_path.chmod(0o600)
        except OSError:
            pass

    @_guarded("maintenance")
    def clear_storage(self, req: dict) -> dict:
        """Clear selected storage categories (default: generated runs only)."""
        req = req or {}
        parts = req.get("parts") or ["runs"]
        if isinstance(parts, str):
            parts = [parts]
        allowed = set(CATEGORIES) | {"runs_flows", "preprocess"}
        bad = [p for p in parts if p not in allowed]
        if bad:
            return {"ok": False, "code": "F-001", "message": f"unknown storage parts: {bad}"}
        try:
            storage = self._storage()
            res = storage.clear_all(parts=list(parts), flow_id=req.get("flow_id") or None,
                                    reason=req.get("reason") or "user_clear")
            usage = self.storage_report()
            return {"ok": True, "result": res, "usage": usage}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"), "message": str(exc)}

    # ---- file/directory pickers (R57/R70; pywebview native dialog) ----
    def choose_path(self, req: dict) -> dict:
        req = req or {}
        return dialogs.choose_path(
            req.get("kind") or "file",
            purpose=req.get("purpose") or "data",
            title=req.get("title"),
            window=self.dialog_window,
            backend=self.dialog_backend,
        )

    # ---- asset detail / export / delete (R70/R75) ----
    # R88: internal validation/split vocabulary must not reach the UI.
    _R88_HIDDEN_KEYS = ("protocol", "selection", "evaluation_kind", "n_folds",
                        "val_reuse", "val_ratio", "dev", "dev_cv_ba", "split",
                        "split_mode")

    @classmethod
    def _r88_view(cls, obj):
        """Deep copy with internal validation/split keys removed (R88.4)."""
        if isinstance(obj, list):
            return [cls._r88_view(v) for v in obj]
        if not isinstance(obj, dict):
            return obj
        out = {}
        for key, value in obj.items():
            if key in cls._R88_HIDDEN_KEYS:
                continue
            out[key] = cls._r88_view(value)
        return out

    @classmethod
    def _r88_raw(cls, raw: dict) -> dict:
        view = cls._r88_view(raw)
        if isinstance(raw.get("validation"), dict):
            view["validation"] = {"metrics": raw["validation"].get("metrics") or {}}
        return view

    def asset_detail(self, req: dict) -> dict:
        try:
            ref = (req or {}).get("path") or (req or {}).get("name") or (req or {}).get("asset")
            d = self._asset_dir(str(ref or ""))
            raw = json.loads((d / "asset.json").read_text(encoding="utf-8"))
            view = self._r88_raw(raw)
            size, files = self._dir_size(d)
            try:
                asset = load_asset(d, require_full=False)
                modes = asset.apply_modes
                requires_batch = asset.requires_batch
                valid = True
                error = None
            except Exception as exc:  # noqa: BLE001
                modes = ["batch"]
                requires_batch = True
                valid = False
                error = {"code": getattr(exc, "code", "F-273"), "message": str(exc)}
            files_list = []
            for f in sorted(d.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    files_list.append({"path": f.relative_to(d).as_posix(),
                                       "size": f.stat().st_size})
            return {
                "ok": True,
                "detail": {
                    "dir": str(d),
                    "path": str(d / "asset.json"),
                    "name": raw.get("name") or raw.get("asset_id") or d.name,
                    "version": str(raw.get("version", "0")),
                    "asset_class": raw.get("asset_class", "full"),
                    "license": raw.get("license"),
                    "labels": raw.get("task", {}).get("labels", {}),
                    "features": raw.get("method", {}).get("features"),
                    "adaptation": raw.get("adaptation") or {"kind": "none"},
                    "requires_batch": requires_batch,
                    "apply_modes": modes,
                    "validation": view.get("validation"),
                    "provenance": view.get("provenance"),
                    "hashes": raw.get("hashes"),
                    "imported_from": raw.get("imported_from"),
                    "compat": raw.get("compat"),
                    "size_bytes": size,
                    "n_files": files,
                    "files": files_list,
                    "valid": valid,
                    "error": error,
                    "raw": view,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-273"), "message": str(exc)}

    @_guarded("export")
    def export_asset(self, req: dict) -> dict:
        try:
            req = req or {}
            d = self._asset_dir(str(req.get("path") or req.get("name") or req.get("asset") or ""))
            dest = req.get("dest")
            if not dest:
                root, _, _ = self._paths()
                dest = root / "exports"
            dest = Path(str(dest)).expanduser()
            if not dest.exists() and dest.suffix == "":
                # A directory-style destination is created first so export_asset
                # writes ``<dest>/<asset>-<version>.zip`` rather than ``<dest>.zip``.
                dest.mkdir(parents=True, exist_ok=True)
            storage = self._storage()
            flow_id = req.get("flow_id") or self._flow_id
            storage.active_flow_id = flow_id
            try:
                res = export_asset_pack(
                    d, dest,
                    archive=bool(req.get("archive", True)),
                    license=req.get("license") or None,
                    storage=storage,
                )
            finally:
                storage.active_flow_id = None
            storage.record_export(
                kind="asset", source_path=d, export_path=res["path"],
                flow_id=flow_id,
                sha256=res.get("content_sha256"), size=res.get("total_bytes"),
                actor="user", meta={"manifest_sha256": res.get("manifest_sha256")},
            )
            return {"ok": True, "result": res, "path": res["path"]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-273"),
                    "message": str(getattr(exc, "message", exc))}

    @_guarded("import")
    def import_asset(self, req: dict) -> dict:
        try:
            req = req or {}
            src = str(req.get("src") or req.get("path") or "").strip()
            if not src:
                raise AsaError("F-001", "asset source path is required")
            _, assets_dir, _ = self._paths()
            storage = self._storage()
            res = import_asset_pack(
                Path(src).expanduser(), assets_dir,
                name=req.get("name") or None,
                license=req.get("license") or None,
                storage=storage,
            )
            return {"ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-070"),
                    "message": str(getattr(exc, "message", exc))}

    @_guarded("maintenance")
    def delete_asset(self, req: dict) -> dict:
        try:
            d = self._asset_dir(str((req or {}).get("path") or (req or {}).get("name") or ""))
            size, files = self._dir_size(d)
            shutil.rmtree(d)
            self._storage().mark_deleted(d, category="assets", size=size, files=files)
            return {"ok": True, "deleted": str(d), "bytes": size, "n_files": files}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"), "message": str(exc)}

    # ---- knowledge packs (R25/R40) ----
    def list_knowledge_packs(self) -> dict:
        """Read-only inventory of base/overlay packs (never takes the write gate)."""
        try:
            root = self._knowledge_root()
            res = list_knowledge_packs_core(root)
            res["exports_dir"] = str(root / "exports")
            return res
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-070"),
                    "message": str(getattr(exc, "message", exc)),
                    "packs": [], "exports_dir": str(self._knowledge_root() / "exports")}

    @_guarded("export")
    def export_knowledge_pack(self, req: dict) -> dict:
        """Export one base/overlay version as a zip through the core pack module."""
        try:
            req = req or {}
            layer = str(req.get("layer") or "").strip()
            pack_id = str(req.get("pack_id") or req.get("pack") or "").strip()
            if not layer or not pack_id:
                raise AsaError("F-001", "knowledge layer and pack id are required",
                               {"reason": "INPUT_INVALID"})
            raw_version = req.get("version")
            version = None if raw_version in (None, "") else int(raw_version)
            dest = req.get("dest")
            if not dest:
                dest = self._knowledge_root() / "exports"
            dest = Path(str(dest)).expanduser()
            if not dest.exists() and dest.suffix.lower() != ".zip":
                # Directory-style destination: the core appends <pack>-<version>.zip.
                dest.mkdir(parents=True, exist_ok=True)
            res = export_knowledge_pack_core(
                self._knowledge_root(), layer, pack_id, dest,
                version=version, archive=True,
                license=req.get("license") or None,
                storage=self._storage(),
            )
            return {"ok": True, "result": res, "path": res["path"]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"),
                    "message": str(getattr(exc, "message", exc)),
                    "detail": getattr(exc, "detail", None) or {}}

    @_guarded("import")
    def import_knowledge_pack(self, req: dict) -> dict:
        """Verify and install an exported knowledge pack (zip or directory)."""
        try:
            req = req or {}
            src = str(req.get("src") or req.get("path") or "").strip()
            if not src:
                raise AsaError("F-001", "knowledge pack source path is required",
                               {"reason": "INPUT_INVALID"})
            res = import_knowledge_pack_core(
                Path(src).expanduser(), self._knowledge_root(),
                layer=req.get("layer") or None,
                pack_id=req.get("pack_id") or None,
                license=req.get("license") or None,
                on_conflict=str(req.get("on_conflict") or "rename"),
                storage=self._storage(),
            )
            return {"ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-070"),
                    "message": str(getattr(exc, "message", exc)),
                    "detail": getattr(exc, "detail", None) or {}}

    def _apply_agent_progress(self, info: dict) -> None:
        """Maintain per-node states from one progress event (never ``agents()`` maps).

        The backend's ``agents`` map is aggregated and ends with ``closed`` for
        every session; the UI needs independent lane nodes.  We therefore use the
        event's explicit ``agent`` + message/round and only take terminal
        ``failed``/``done`` hints from the map.  ``closed`` is mapped to ``done``
        for the analysis/audit lanes, while Supervisor legitimately closes after
        handoff.
        """
        details = self._agent_details
        phase = str(info.get("phase") or self._job.get("phase") or "")
        active = info.get("agent")
        message = str(info.get("message") or "")
        rnd = int(info.get("round") or 0)
        total = int(info.get("rounds_total") or self._job.get("rounds_total") or 0)
        reported = info.get("agents") or {}
        for role in AGENT_ROLES:
            d = details[role]
            if d.get("state") == "working":
                d.update(state="waiting", activity="")
            if role == active:
                d.update(state="working", activity=message, round=rnd,
                         rounds_total=total, error=None)
        for role, state in reported.items():
            if role not in details or role == active:
                continue
            d = details[role]
            if state == "failed":
                d.update(state="failed", error=message or d.get("error"))
            elif state == "done":
                d.update(state="done")
            elif state == "closed":
                if role == "supervisor":
                    d.update(state="closed", activity=d.get("activity") or "交接后关闭")
                elif phase == "done":
                    d.update(state="done")
                else:
                    d.update(state="waiting")
        if phase in ("analysis", "build", "done", "awaiting_approval", "error", "interrupted"):
            details["supervisor"].update(state="closed",
                                         activity="交接后关闭")
        if phase in ("analysis", "build", "awaiting_approval"):
            for role in ("analyst", "evidence", "method"):
                if details[role]["state"] in ("idle", "closed"):
                    details[role]["state"] = "waiting"
        build = details["build"]
        lowered = message.lower()
        building = (phase == "build" or lowered.startswith("build round")
                    or "ba=" in lowered)
        if phase == "done":
            for role in ("coordinator", "analyst", "evidence", "method"):
                details[role].update(state="done", error=None,
                                     activity=details[role].get("activity") or "完成")
            details["supervisor"].update(state="closed", activity="交接后关闭")
            build.update(state="done", round=total, rounds_total=total,
                         activity=f"构建完成（{total} 轮）")
            details["result"].update(
                state="done", ba=info.get("ba") if info.get("ba") is not None
                else self._job.get("ba"),
                rounds_total=total, activity="构建完成")
        elif phase in ("error", "interrupted"):
            self._mark_agents_failed(message or ("失败" if phase == "error" else "已中断"))
        else:
            if building:
                build.update(state="working", activity=message, round=rnd,
                             rounds_total=total)
            elif phase in ("supervisor", "analysis", "awaiting_approval"):
                build.update(state="waiting", rounds_total=total)
            details["result"].update(state="waiting", rounds_total=total)

    def state(self) -> dict:
        with self._lock:
            out = dict(self._job)
            details = copy.deepcopy(self._agent_details)
            status = out.get("status")
            phase = out.get("phase")
            if phase == "awaiting_approval":
                details["supervisor"].update(state="waiting", activity="等待用户批准")
                details["coordinator"].update(state="idle", activity="等待 Supervisor 交接")
            result = details["result"]
            asset = out.get("asset")
            result["asset"] = asset
            result["asset_name"] = Path(str(asset)).name if asset else None
            result["ba"] = out.get("ba")
            if status == "done":
                result.update(state="done", activity="构建完成")
            elif status == "error":
                result.update(state="failed", activity=out.get("error") or "失败")
            elif status == "interrupted":
                result.update(state="failed", activity=out.get("message") or "已中断")
            elif status == "running":
                result.update(state="waiting")
            else:
                result.update(state="idle")
            out["agent_details"] = details
            out["result"] = result
            # D6: let every tab see the same write lock and cancel availability.
            out["ui"] = {"busy": self._ui_busy,
                         "can_cancel": status == "running" and self._lifecycle is not None,
                         "approval_timeout_s": self.approval_timeout_s}
            # R7: questions/abandon decisions stay visible to the UI and logs.
            out["approvals"] = list(self._approval_log[-20:])
            out["apply_progress"] = (dict(self._apply_progress)
                                     if self._apply_progress else None)
            return out

    def _mark_agents_failed(self, reason: str) -> None:
        for role in AGENT_ROLES:
            d = self._agent_details[role]
            if d["state"] in ("working", "waiting"):
                if role == "supervisor":
                    d.update(state="closed", error=reason)
                else:
                    d.update(state="failed", error=reason)
        self._agent_details["build"].update(state="failed", error=reason)
        self._agent_details["result"].update(state="failed", error=reason, activity=reason)

    @_guarded("maintenance")
    def reset_flow(self, req: dict) -> dict:
        """Reset: archive flow/logs/reports then delete products (R46/R96.5).

        ``confirmed`` must be the boolean ``True`` from the confirmed modal; a
        preview alone or the old UI is not enough to delete data.
        """
        req = req or {}
        flow_id = req.get("flow_id") or self._flow_id
        if not flow_id:
            return {"ok": False, "code": "F-001", "message": "flow_id is required"}
        if req.get("confirmed") is not True:
            return {"ok": False, "code": "F-001",
                    "message": "reset requires explicit confirmation",
                    "detail": {"reason": "RESET_NOT_CONFIRMED",
                               "requires_confirmation": True}}
        try:
            with self._lock:
                guard = self._lifecycle
                running = self._job.get("status") == "running" and self._flow_id == flow_id
            if running and guard is not None:
                # Reset must archive the full flow/logs/report before deletion:
                # mark interrupted without the interrupted cleanup, then reset.
                guard.interrupt("reset", cleanup=False)
                with self._lock:
                    self._job.update(status="interrupted", phase="interrupted",
                                     message="interrupted for reset")
            finalizer = FlowFinalizer(self._storage(), flow_id, actor="user")
            res = finalizer.finalize(
                "reset", reason=req.get("reason") or "user_reset",
                exported=req.get("exported") or [],
            )
            self._last_finalize = res
            with self._lock:
                if self._flow_id == flow_id or self._job.get("flow_id") == flow_id:
                    self._job.update(status="idle", phase="idle", cleanup=res,
                                     flow_id=flow_id, message="flow reset",
                                     pending_approval=None)
                    self._agent_details = _default_agent_details()
            return {"ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"), "message": str(exc)}

    @_guarded("maintenance")
    def export_preprocess_and_reset(self, req: dict) -> dict:
        """R41/R44: export the flow's preprocess bundle, then reset (move semantics).

        The export is a copy into the user directory; the subsequent reset deletes
        the flow products (including the source bundle), so the net effect is a
        cut.  Only terminal flows are eligible: a running build holds the write
        token and is rejected with ``F-323`` by ``_guarded``.
        """
        req = req or {}
        flow_id = str(req.get("flow_id") or self._flow_id or "")
        if not flow_id:
            return {"ok": False, "code": "F-001", "message": "flow_id is required"}
        if req.get("confirmed") is not True:
            return {"ok": False, "code": "F-001",
                    "message": "export+reset requires explicit confirmation",
                    "detail": {"reason": "RESET_NOT_CONFIRMED",
                               "requires_confirmation": True}}
        dest = str(req.get("dest") or "").strip()
        if not dest:
            return {"ok": False, "code": "F-001",
                    "message": "请选择预处理产物导出目录",
                    "detail": {"reason": "EXPORT_DEST_MISSING"}}
        try:
            from ..core.only_preprocess import export_preprocessed

            storage = self._storage()
            with self._lock:
                if self._flow_id == flow_id and self._job.get("status") == "running":
                    return {"ok": False, "code": "F-323",
                            "message": "flow is running; finish or cancel before export+reset",
                            "detail": {"reason": "BUSY"}}
            source = None
            for d in storage.flow_dirs(flow_id):
                candidate = d / "preprocess"
                if (candidate / "manifest.csv").exists() and (candidate / "report.json").exists():
                    source = candidate
                    break
            if source is None:
                return {"ok": False, "code": "F-070",
                        "message": "this flow has no preprocessing products to export",
                        "detail": {"reason": "PREPROCESSED_INPUT_INVALID",
                                   "flow_id": flow_id}}
            target = Path(dest).expanduser() / f"{flow_id}-preprocess"
            export = export_preprocessed(source, target)
            storage.record_export(
                kind="preprocess", source_path=source, export_path=export["path"],
                flow_id=flow_id, sha256=export.get("report_sha256"), actor="user",
            )
            finalizer = FlowFinalizer(storage, flow_id, actor="user")
            res = finalizer.finalize(
                "reset", reason=req.get("reason") or "export_and_reset",
                exported=[{"kind": "preprocess", "path": export["path"],
                           "source": str(source),
                           "sha256": export.get("manifest_sha256")}],
            )
            self._last_finalize = res
            with self._lock:
                if self._flow_id == flow_id or self._job.get("flow_id") == flow_id:
                    self._job.update(status="idle", phase="idle", cleanup=res,
                                     flow_id=flow_id, message="preprocess exported; flow reset",
                                     pending_approval=None)
                    self._agent_details = _default_agent_details()
            return {"ok": True, "export": export, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-001"),
                    "message": str(getattr(exc, "message", exc)),
                    "detail": getattr(exc, "detail", None)}

    # ---- build / split protocols (R10/R14/R37) ----
    # ---- labels / profile (R1) ----
    @staticmethod
    def _read_labels_table(path) -> dict:
        """Read a user-selected ``unit_id,label`` CSV/TSV (R1/R55.4)."""
        raw = str(path or "").strip()
        if not raw:
            return {}
        from ..core.preprocessed_input import read_label_table
        table = read_label_table(raw)
        return table["labels"]

    def _prepare_build_inputs(self, req: dict):
        """Read inputs according to ``split_mode``; returns (train,val,choice,mode,summary).

        manual: two roots -> ``manual_train_val`` (existing behaviour).
        kfold/LOSO: one root -> one Dataset passed as train with an empty val
        Dataset; the frozen split_plan/OOF path uses the whole dataset.
        Feasibility (k<=subjects, class coverage) is checked here via the core
        ``validate_split_choice`` before any job/thread starts.

        R1 wiring: the user-selected label table and Profile-derived unit
        mapping are passed straight into the unified readers (no semantics
        changes in ``core``).
        """
        mode = str((req or {}).get("split_mode") or "manual").lower()
        if mode not in ("manual", "kfold", "loso"):
            raise AsaError("F-001", f"unknown split_mode: {mode}",
                           {"reason": "SPLIT_PARAMS_INVALID",
                            "allowed": ["manual", "kfold", "loso"]})
        labels = self._read_labels_table(req.get("labels"))
        mapping = req.get("unit_mapping") or None
        if mode == "manual":
            train_path = str(req.get("train") or "").strip()
            val_path = str(req.get("val") or "").strip()
            if not train_path or not val_path:
                raise AsaError("F-001", "manual split requires both train and val paths",
                               {"reason": "SPLIT_PARAMS_INVALID"})
            # R63: build input paths are recorded as imports pointers (no copy).
            for p in (train_path, val_path):
                self._register_import_pointer(p)
            train, val = manual_train_val(train_path, val_path, labels=labels,
                                          unit_mapping=mapping)
            if labels:
                # R1: array/BIDS readers keep their own labels; a user table wins.
                apply_unit_labels(train, labels)
                apply_unit_labels(val, labels)
            choice = {"mode": "manual"}
            return train, val, choice, mode, {"mode": "manual", "evaluation_kind": "holdout"}
        data_path = str(req.get("data") or req.get("root") or "").strip()
        if not data_path:
            raise AsaError("F-001", f"{mode} split requires a single dataset path",
                           {"reason": "SPLIT_PARAMS_INVALID"})
        self._register_import_pointer(data_path)
        dataset = read_dataset(data_path, labels=labels, unit_mapping=mapping)
        if labels:
            apply_unit_labels(dataset, labels)
        if not dataset.units:
            raise AsaError("F-030", f"dataset is empty: {data_path}",
                           {"reason": "SPLIT_INFEASIBLE"})
        seed = _coerce_int(req.get("seed"), "seed", 0)
        if mode == "kfold":
            k = _coerce_int(req.get("k"), "k")
            if k < 2:
                raise AsaError("F-001", f"k must be >= 2 for kfold, got {k}",
                               {"reason": "SPLIT_PARAMS_INVALID"})
            choice = {"mode": "kfold", "k": k, "seed": seed}
        else:
            choice = {"mode": "loso", "seed": seed}
        summary = validate_split_choice(choice, records_from_dataset(dataset))
        return dataset, _empty_like(dataset), choice, mode, summary

    # ---- build ----
    def build(self, req: dict) -> dict:
        with self._lock:
            if self._job["status"] == "running":
                return {"ok": False, "code": "F-001", "message": "a build is already running"}
        try:
            self._begin_write("build")
        except AsaError as exc:
            return {"ok": False, "code": exc.code, "message": exc.message,
                    "detail": exc.detail}
        return self._start_build(req or {})

    def _start_build(self, req: dict) -> dict:
        """Start the agent pipeline build; the worker owns the F-323 token."""
        with self._lock:
            self._job = {"status": "running", "phase": "starting", "round": 0,
                         "rounds_total": int(req.get("auto_rounds", 0)) + 1,
                         "rounds_remaining": int(req.get("auto_rounds", 0)),
                         "message": "starting", "ba": None, "error": None, "asset": None,
                         "agents": {}, "votes": {}, "pending_approval": None,
                         "flow_id": None, "cleanup": None,
                         "split_mode": str(req.get("split_mode") or "manual")}
            self._agent_details = _default_agent_details()
            self._agent_details["result"]["rounds_total"] = self._job["rounds_total"]
            self._approval_log = []
        api_key = self._resolve_api_key(req.get("api_key"))
        if not api_key:
            with self._lock:
                self._job.update(status="error", error="缺少 API Key，请在设置中填写", phase="error")
            self._end_write()
            return {"ok": False, "code": "F-001", "message": "missing API key"}
        try:
            self._storage().ensure_capacity()
        except AsaError as exc:
            with self._lock:
                self._job.update(status="error", error=str(exc.message), phase="error")
            self._end_write()
            return {"ok": False, "code": exc.code, "message": exc.message}
        try:
            train, val, split_choice, split_mode, split_summary = \
                self._prepare_build_inputs(req)
        except AsaError as exc:
            with self._lock:
                self._job.update(status="error", phase="error", error=exc.message)
            self._end_write()
            return {"ok": False, "code": exc.code, "message": exc.message,
                    "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - bad path must not crash the UI
            with self._lock:
                self._job.update(status="error", phase="error", error=str(exc))
            self._end_write()
            return {"ok": False, "code": "F-030", "message": str(exc),
                    "detail": {"reason": "READ_FAILED"}}
        with self._lock:
            self._job.update(split_mode=split_mode, split_summary=split_summary)
        self.ensure_started()
        guard = FlowLifecycle(self._storage(), kind="build")
        with self._lock:
            self._lifecycle = guard
            self._flow_id = guard.flow_id
            self._job["flow_id"] = guard.flow_id
        thread = threading.Thread(target=self._build_worker,
                                  args=(req, api_key, guard, train, val, split_choice),
                                  daemon=True)
        thread.start()
        return {"ok": True, "message": "started", "flow_id": guard.flow_id,
                "split_mode": split_mode, "split_choice": split_choice,
                "split_summary": split_summary}


    def _build_tools(self, kb: KnowledgeBase, web) -> AgentTools:
        """Build the per-flow tool executor with budgeted retrieval injected.

        This is the AppService side of R24/R32: the same ``RetrievalService`` is
        shared by Supervisor/Analyst/Evidence budgets and writes external results
        as ``X-*`` overlay drafts; the orchestrator attaches the Evidence Auditor
        session that must approve them before they can be cited (R26).
        """
        overlay = getattr(kb, "overlay", None)
        provenance = {}
        try:
            bases = (kb.provenance() or {}).get("base") or []
            if len(bases) == 1:
                provenance = bases[0]
        except Exception:  # noqa: BLE001 - provenance is best-effort
            provenance = {}
        retrieval = RetrievalService(
            knowledge=kb, web=web, overlay=overlay,
            budget=SearchBudget(role="analyst", space_version=1),
            overlay_pack="runtime", actor="analyst",
            base_pack_id=provenance.get("pack_id"),
            base_version=provenance.get("version"),
        )
        return AgentTools(knowledge=kb, web=web, retrieval=retrieval)

    def _build_worker(self, req: dict, api_key: str, guard: FlowLifecycle,
                      train, val, split_choice: dict) -> None:
        status = "failed"
        try:
            root, assets_dir, runs_dir = self._paths()
            from ..core.requirements import normalize_requirements
            profile = normalize_requirements(req.get("profile"))
            provider = self.provider_factory(api_key, self.settings.get("base_url"), self.settings.get("model"))
            kb_dir = root / "knowledge"
            kb = KnowledgeBase.from_dir(kb_dir)
            # R27: every Search/Fetch call is traced with cost to a JSONL ledger
            # under <data_root>/usage/ (5 CNY / 1000 charged requests).
            web = WebClient(api_key, self.settings.get("base_url"),
                            ledger_path=root / "usage" / "web_usage.jsonl")
            tools = self._build_tools(kb, web)
            auto_approve = req.get("auto_approve", self.settings.get("auto_approve", True))
            cfg = RunConfig(
                name=req["name"], workdir=runs_dir, asset_out=assets_dir / req["name"],
                auto_rounds=int(req.get("auto_rounds", 0)),
                improvement=float(req.get("improvement", 0.01)),
                approve_mode="auto" if auto_approve else "user",
                split_choice=split_choice,
                # R38/R42/R60: the UI sends keep_preprocess for preprocessed
                # inputs; raw builds default to keeping the flow bundle (the
                # same "keep by default" contract as the wizard checkbox).
                keep_preprocess=bool(req.get("keep_preprocess", True)),
                max_output_tokens=int(self.settings.get("agent_max_output_tokens") or 80_000),
                max_versions=int(self.settings.get("agent_max_versions") or 4),
            )

            def approver(proposal, meta):
                event = threading.Event()
                with self._lock:
                    self._job["pending_approval"] = {"proposal": proposal,
                                                     "artifacts": meta["artifacts"]}
                    self._job["phase"] = "awaiting_approval"
                    self._job["message"] = "等待用户批准"
                    self._approval_event = event
                    self._approval_decision = None
                timed_out = not event.wait(timeout=self.approval_timeout_s)
                with self._lock:
                    decision = self._approval_decision
                    self._job["pending_approval"] = None
                    self._approval_event = None
                    self._approval_decision = None
                    if timed_out and decision is None:
                        # D5: 900s timeout -> the UI closes the modal and the
                        # backend treats it exactly like an abandon (F-092).
                        self._job["message"] = "审批超时，任务已按放弃处理"
                        self._approval_log.append({
                            "approved": False, "question": None, "abandon": True,
                            "timeout": True, "at": datetime.now().isoformat(),
                            "flow_id": self._flow_id})
                if decision is None:
                    return {"approved": False, "question": None, "abandon": True}
                if decision.get("approved"):
                    from ..core.proposal import approve
                    with self._lock:
                        self._job["phase"] = "starting"
                        self._job["message"] = "已批准，继续"
                    return approve(proposal, meta["artifacts"], mode="user")
                with self._lock:
                    self._job["phase"] = "supervisor"
                    self._job["message"] = "已拒绝：Supervisor 新会话重新检查"
                return {"approved": False, "question": decision.get("question"),
                        "abandon": bool(decision.get("abandon"))}

            def progress(info: dict) -> None:
                with self._lock:
                    self._job.update({
                        "status": "running",
                        "phase": info.get("phase", self._job["phase"]),
                        "round": info.get("round", self._job["round"]),
                        "rounds_total": info.get("rounds_total", self._job["rounds_total"]),
                        "rounds_remaining": info.get("rounds_remaining", self._job["rounds_remaining"]),
                        "message": info.get("message", self._job["message"]),
                        "ba": info.get("ba", self._job["ba"]),
                        "agents": info.get("agents", self._job.get("agents", {})),
                        "votes": info.get("votes", self._job.get("votes", {})),
                    })
                    self._apply_agent_progress(info)

            res = run_pipeline(train, val, cfg, provider, approver=approver, knowledge=kb,
                               progress=progress, tools=tools, flow_id=guard.flow_id,
                               lifecycle=guard, storage=self._storage(), web=web,
                               profile=profile)
            status = "done"
            outcome = {"status": "done", "phase": "done", "asset": res["asset"],
                       "ba": res["ba"], "rounds_remaining": 0, "message": "build finished"}
            failed_message = None
        except Exception as exc:  # noqa: BLE001
            marker = None
            if guard.finished and guard.status == "interrupted":
                try:
                    marker = FlowFinalizer(self._storage(), guard.flow_id).marker()
                except Exception:  # noqa: BLE001
                    marker = None
            if guard.finished and guard.status == "interrupted":
                if marker:
                    self._last_finalize = marker
                outcome = {"status": "interrupted", "phase": "interrupted",
                           "message": "interrupted", "error": None, "cleanup": marker,
                           "flow_id": guard.flow_id}
                failed_message = None
            else:
                outcome = {"status": "error", "phase": "error", "error": str(exc)}
                failed_message = str(exc)
        finally:
            fin = None
            if not guard.finished:
                fin = guard.finish(status, "build failed" if status == "failed" else None)
                if fin and fin.get("cleanup"):
                    self._last_finalize = fin["cleanup"]
            with self._lock:
                if self._lifecycle is guard:
                    self._lifecycle = None
            # D6: publish the terminal job state only *after* the write token is
            # released; otherwise a poller that sees ``done`` and immediately
            # starts the next write can hit a transient ``F-323 BUSY`` (t8 fix).
            self._end_write()
            with self._lock:
                if outcome:
                    self._job.update(**outcome)
                if self._job.get("status") == "running":
                    self._job.update(status="interrupted", phase="interrupted",
                                     message="job interrupted")
            if failed_message is not None:
                self._mark_agents_failed(failed_message)
            # No watchdog restart here: the resident watchdog reloads the
            # ledger on every poll (t30).  Restarting it raced with heartbeats
            # and could kill the app process group.

    def decide_approval(self, approved: bool, question: str | None = None,
                        abandon: bool = False) -> dict:
        """Resolve the blocking approval gate (R7).

        ``question`` is the user's re-check request; the Supervisor opens a new
        session and feeds the question into its next proposal prompt.  A
        rejection is never silently treated as approval.
        """
        with self._lock:
            if self._job.get("pending_approval") is None or self._approval_event is None:
                return {"ok": False, "code": "F-003", "message": "no pending approval"}
            decision = {"approved": bool(approved) and not abandon,
                        "question": (str(question).strip() or None) if question else None,
                        "abandon": bool(abandon)}
            self._approval_decision = decision
            self._approval_log.append({**decision,
                                       "at": datetime.now().isoformat(),
                                       "flow_id": self._flow_id})
            self._job["last_approval"] = decision
            # Close the gate in the same critical section so a polling UI never
            # sees the just-decided (stale) proposal again.
            self._job["pending_approval"] = None
            self._approval_event.set()
        return {"ok": True, "decision": decision}

    def cancel_build(self, req: dict | None = None) -> dict:
        """D3: interrupt the running build (interrupted semantics, R96).

        Un-exported products are cleaned by ``FlowLifecycle.interrupt`` ->
        ``FlowFinalizer``; already-exported files are kept.  A pending approval
        gate is released as an abandon so the worker can exit.
        """
        with self._lock:
            guard = self._lifecycle
            running = self._job.get("status") == "running"
            if self._approval_event is not None:
                self._approval_decision = {"approved": False, "question": None,
                                           "abandon": True}
                self._approval_event.set()
        if not running or guard is None:
            return {"ok": False, "code": "F-001", "message": "no running build to cancel"}
        res = guard.interrupt("user cancelled")
        cleanup = (res or {}).get("cleanup")
        with self._lock:
            self._last_finalize = cleanup or self._last_finalize
            self._job.update(status="interrupted", phase="interrupted",
                             message="cancelled by user", error=None,
                             pending_approval=None, cleanup=cleanup,
                             flow_id=guard.flow_id, rounds_remaining=0)
            self._mark_agents_failed("用户取消：任务已中断")
        return {"ok": True, "interrupted": True, "flow_id": guard.flow_id,
                "cleanup": cleanup}

    # ---- import wizard: external data -> three-piece bundle (R59/R60) ----
    def _default_preprocess_dir(self) -> Path:
        root, _, _ = self._paths()
        return root / "runs" / "import-preprocess" / datetime.now().strftime("%Y%m%d-%H%M%S")

    @staticmethod
    def _spec_from_request(req: dict) -> PreprocessSpec:
        nested = dict(req.get("spec") or {})
        bandpass = nested.get("bandpass")
        if isinstance(bandpass, str):
            parts = [p.strip() for p in bandpass.replace("–", "-").replace(",", "-")
                     .replace("~", "-").split("-") if p.strip()]
            nested["bandpass"] = [float(p) for p in parts] if len(parts) == 2 else None
        spec = PreprocessSpec.from_dict(nested)
        # The wizard may send flat fields as well as a nested ``spec`` object.
        if req.get("bandpass") not in (None, "", []):
            bandpass = req["bandpass"]
            if isinstance(bandpass, str):
                parts = [p.strip() for p in bandpass.replace("–", "-").split("-") if p.strip()]
                bandpass = [float(p) for p in parts] if len(parts) == 2 else None
            if bandpass:
                spec.bandpass = tuple(float(v) for v in bandpass)
        for key in ("notch", "resample_hz", "window_s", "step_s"):
            value = req.get(key)
            if value in (None, ""):
                continue
            setattr(spec, key, float(value))
        if req.get("unit_mapping") is not None:
            spec.unit_mapping = req.get("unit_mapping")
        return spec

    @staticmethod
    def _write_bundle_labels(out_dir: Path, dataset) -> str | None:
        """Write the labels found in the source as ``<bundle>/labels.csv`` (R55.4).

        The three-piece bundle itself never assumes labels; when the source has
        them the wizard materialises a user-label table so the deterministic
        build can consume it without guessing.
        """
        rows = [(u.unit_id, u.label, u.subject) for u in dataset.units
                if u.label not in (None, "")]
        if not rows:
            return None
        path = Path(out_dir) / "labels.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["unit_id", "label", "subject"])
            writer.writerows(rows)
        return str(path)

    def _import_labels(self, req: dict) -> dict:
        labels_path = str((req or {}).get("labels") or "").strip()
        if not labels_path:
            return {}
        return self._read_labels_table(labels_path)

    @_guarded("import")
    def preprocess_import(self, req: dict) -> dict:
        """R59/R60: read external npz/npy/set/BIDS, write the preprocessed bundle.

        The source is never copied (R63 pointer registration); the generated
        three-piece bundle (``preprocessed/*.npz`` + ``manifest.csv`` +
        ``report.json``) is written under the data root and registered in the
        storage ledger so the existing cleanup/lifecycle APIs can remove it.
        """
        try:
            req = req or {}
            src = str(req.get("src") or req.get("path") or "").strip()
            if not src:
                return {"ok": False, "code": "F-001", "message": "import source path is required"}
            labels = self._import_labels(req)
            dataset = read_dataset(src, labels=labels,
                                   unit_mapping=req.get("unit_mapping") or None)
            if labels:
                # R59 step 2: the user label table overrides npz/bundled labels.
                apply_unit_labels(dataset, labels)
            if not dataset.units:
                raise AsaError("F-030", f"dataset is empty: {src}",
                               {"reason": "IMPORT_EMPTY"})
            spec = self._spec_from_request(req)
            root, _, _ = self._paths()
            raw_out = str(req.get("out_dir") or "").strip()
            out_dir = Path(raw_out).expanduser() if raw_out else self._default_preprocess_dir()
            out_r = out_dir.resolve()
            root_r = root.resolve()
            if not (str(out_r) == str(root_r) or str(out_r).startswith(str(root_r) + os.sep)):
                return {"ok": False, "code": "F-001",
                        "message": "预处理产物必须写在数据根目录内（存储/清理需要）",
                        "detail": {"reason": "OUTPUT_OUTSIDE_DATA_ROOT", "data_root": str(root_r)}}
            storage = self._storage()
            storage.ensure_capacity()
            # R63: record the external source before any product is written.
            pointer = self._register_import_pointer(
                src, kind="dataset",
                dims={"units": len(dataset.units),
                      "subjects": len({u.subject for u in dataset.units})},
                unit=default_unit_kind(dataset),
            )
            result = preprocess_dataset(dataset, spec, out_dir, ledger=storage)
            try:
                storage.register(out_dir, note="import wizard preprocessed bundle")
            except Exception:  # noqa: BLE001 - ledger bookkeeping is best-effort
                pass
            report = result.get("report") or {}
            labels_csv = self._write_bundle_labels(out_dir, dataset)
            return {
                "ok": True,
                "result": {
                    "out_dir": result["out_dir"],
                    "manifest": result["manifest"],
                    "report": report,
                    "manifest_sha256": result["manifest_sha256"],
                    "report_sha256": result["report_sha256"],
                    "spec": spec.to_dict(),
                    "spec_sha256": result.get("spec_sha256"),
                    "status": result.get("status"),
                    "n_units": result.get("n_ok"),
                    "n_windows": report.get("n_windows"),
                    "n_errors": result.get("n_errors"),
                    "dims": result.get("dims"),
                    "sfreq": result.get("sfreq"),
                },
                "summary": {
                    "src": src,
                    "out_dir": result["out_dir"],
                    "n_units": result.get("n_ok"),
                    "n_windows": report.get("n_windows"),
                    "dims": result.get("dims"),
                    "sfreq": result.get("sfreq"),
                    "labels_from_table": len(labels),
                    "labels_path": labels_csv,
                    "n_labels": len(labels),
                },
                "labels_path": labels_csv,
                "import": pointer,
                "keep_default": True,
            }
        except AsaError as exc:
            return {"ok": False, "code": exc.code, "message": exc.message,
                    "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - never crash the wizard
            return {"ok": False, "code": getattr(exc, "code", "F-060"),
                    "message": str(getattr(exc, "message", exc)),
                    "detail": getattr(exc, "detail", None)}

    def validate_preprocessed(self, req: dict | None = None) -> dict:
        """R59 step 3: validate shape/labels/units of a three-piece bundle."""
        req = req or {}
        path = str(req.get("path") or req.get("src") or "").strip()
        if not path:
            return {"ok": False, "code": "F-001", "message": "bundle path is required",
                    "valid": False}
        try:
            summary = validate_preprocessed_bundle(path)
            req = dict(req)
            if not str(req.get("labels") or "").strip():
                auto = Path(path) / "labels.csv"
                if auto.exists():
                    req["labels"] = str(auto)
            labels = self._import_labels(req)
            manifest = Path(path) / "manifest.csv"
            rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
            ids = [str(r.get("unit_id") or "").strip() for r in rows]
            missing = [str(r.get("unit_id")) for r in rows
                       if not str(r.get("label") or "").strip()
                       and str(r.get("unit_id")) not in labels]
            checks = {
                "shape": True,          # dims vs every npz checked by the bundle validator
                "units": bool(ids) and len(ids) == len(set(ids)),
                "labels": not missing,
            }
            valid = all(checks.values()) and summary["n_units"] == len(ids)
            if not valid and missing:
                message = (f"缺 {len(missing)} 个标签（共 {len(ids)} 个单元）；"
                           "请在第 2 步选择 labels.csv（unit_id,label）后重新校验")
            elif not valid:
                message = "三件套形状/单位不一致，请检查预处理产物"
            else:
                message = "校验通过"
            return {
                "ok": True,
                "valid": valid,
                "message": message,
                "summary": {
                    "path": summary["path"],
                    "schema": (summary.get("report") or {}).get("schema"),
                    "n_units": summary["n_units"],
                    "n_windows": summary["n_windows"],
                    "dims": summary.get("dims"),
                    "sfreq": summary.get("sfreq"),
                    "channels": summary.get("channels"),
                    "manifest_sha256": summary["manifest_sha256"],
                    "report_sha256": summary["report_sha256"],
                    "spec": summary.get("spec"),
                    "spec_sha256": summary.get("spec_sha256"),
                },
                "labels": {"table_labels": len(labels), "n_missing": len(missing),
                           "missing": missing[:50]},
                "checks": checks,
            }
        except AsaError as exc:
            return {"ok": False, "code": exc.code, "message": exc.message,
                    "detail": exc.detail, "valid": False,
                    "checks": {"shape": False, "units": False, "labels": False}}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-070"),
                    "message": str(exc), "valid": False,
                    "checks": {"shape": False, "units": False, "labels": False}}

    def build_preprocessed(self, req: dict) -> dict:
        """R59/R70: deterministic build from preprocessed bundles (R55)."""
        req = req or {}
        with self._lock:
            if self._job["status"] == "running":
                return {"ok": False, "code": "F-001", "message": "a build is already running"}
        try:
            self._begin_write("build")
        except AsaError as exc:
            return {"ok": False, "code": exc.code, "message": exc.message,
                    "detail": exc.detail}
        return self._start_preprocessed_build(req)

    def _start_preprocessed_build(self, req: dict) -> dict:
        def fail(code, message, detail=None):
            with self._lock:
                self._job.update(status="error", phase="error", error=message)
            self._end_write()
            return {"ok": False, "code": code, "message": message, "detail": detail}

        mode = str(req.get("split_mode") or "manual").lower()
        if mode not in ("manual", "kfold", "loso"):
            return fail("F-001", f"unknown split_mode: {mode}")
        name = str(req.get("name") or "").strip()
        if not name:
            return fail("F-001", "请填写资产名称")
        if len(name) > 64 or any(ch in name for ch in ("/", "\\", "..")):
            return fail("F-001", "资产名称不合法（≤64 字符，不含路径分隔符）")
        train = str(req.get("train") or req.get("data") or "").strip()
        if not train:
            return fail("F-001", "预处理产物构建需要三件套目录路径")
        val = None
        if mode == "manual":
            val = str(req.get("val") or "").strip()
            if not val:
                return fail("F-001", "manual 协议需要 train 与 val 两个三件套目录")
        labels = str(req.get("labels") or "").strip() or None
        if not labels:
            auto = Path(train).expanduser() / "labels.csv"
            if auto.exists():
                labels = str(auto)
        if labels and not Path(labels).expanduser().exists():
            return fail("F-070", f"标签表不存在：{labels}")
        try:
            validate_preprocessed_bundle(train)
            if val:
                validate_preprocessed_bundle(val)
        except AsaError as exc:
            return fail(exc.code, exc.message, exc.detail)
        except Exception as exc:  # noqa: BLE001
            return fail("F-070", str(exc))
        self._register_import_pointer(train, kind="preprocessed")
        if val:
            self._register_import_pointer(val, kind="preprocessed")
        if labels:
            self._register_import_pointer(labels, kind="labels")
        try:
            self._storage().ensure_capacity()
        except AsaError as exc:
            return fail(exc.code, exc.message, exc.detail)
        choice = {"mode": mode, "seed": int(req.get("seed") or 0)}
        if mode == "kfold":
            try:
                choice["k"] = int(req.get("k"))
            except (TypeError, ValueError):
                return fail("F-001", "kfold 的 k 必须是 ≥ 2 的整数")
            if choice["k"] < 2:
                return fail("F-001", "kfold 的 k 必须是 ≥ 2 的整数")
        if mode == "manual":
            choice = {"mode": "manual"}
        with self._lock:
            self._job = {"status": "running", "phase": "build", "round": 0,
                         "rounds_total": 1, "rounds_remaining": 0,
                         "message": "preprocessed build starting", "ba": None,
                         "error": None, "asset": None, "agents": {}, "votes": {},
                         "pending_approval": None, "flow_id": None, "cleanup": None,
                         "split_mode": mode, "input_type": "preprocessed"}
            self._agent_details = _default_agent_details()
            self._approval_log = []
        self.ensure_started()
        guard = FlowLifecycle(self._storage(), kind="build")
        with self._lock:
            self._lifecycle = guard
            self._flow_id = guard.flow_id
            self._job["flow_id"] = guard.flow_id
        thread = threading.Thread(
            target=self._preprocessed_worker,
            args=(req, guard, train, val, labels, choice, name), daemon=True)
        thread.start()
        return {"ok": True, "message": "started", "flow_id": guard.flow_id,
                "split_mode": mode, "input_type": "preprocessed",
                "split_choice": choice}

    def _preprocessed_worker(self, req: dict, guard: FlowLifecycle, train: str,
                             val: str | None, labels: str | None, choice: dict,
                             name: str) -> None:
        status = "failed"
        cleanup = None
        try:
            _, assets_dir, _ = self._paths()
            out_dir = assets_dir / name
            if out_dir.exists():
                raise AsaError("F-001", f"资产已存在：{out_dir.name}",
                               {"reason": "ASSET_EXISTS"})
            res = build_from_preprocessed(
                train, val, out_dir, None,
                labels_path=labels, split_choice=choice,
                unit_mapping=req.get("unit_mapping") or None,
                label_names=req.get("label_names") or None,
            )
            if guard.finished and guard.status == "interrupted":
                raise AsaError("F-001", "build was interrupted",
                               {"reason": "INTERRUPTED"})
            metrics = ((res.get("metrics") or {}) if isinstance(res, dict) else {}) or {}
            ba = metrics.get("balanced_accuracy")
            if ba is None:
                ba = res.get("dev_cv_ba")
            # R60: the wizard may discard the generated bundle after a build.
            if req.get("keep_preprocess") is False:
                cleanup = self._cleanup_generated_bundle(req, train, val)
            status = "done"
            outcome = {"status": "done", "phase": "done",
                       "asset": str(res.get("asset_path") or out_dir),
                       "ba": ba, "rounds_remaining": 0,
                       "message": "build finished", "cleanup": cleanup}
            failed_message = None
        except Exception as exc:  # noqa: BLE001
            interrupted = bool(guard.finished and guard.status == "interrupted")
            marker = None
            if interrupted:
                try:
                    marker = FlowFinalizer(self._storage(), guard.flow_id).marker()
                except Exception:  # noqa: BLE001
                    marker = None
            if interrupted or getattr(exc, "detail", {}).get("reason") == "INTERRUPTED":
                if marker:
                    self._last_finalize = marker
                outcome = {"status": "interrupted", "phase": "interrupted",
                           "message": "interrupted", "error": None,
                           "cleanup": marker, "flow_id": guard.flow_id}
                failed_message = None
            else:
                code = getattr(exc, "code", None)
                message = str(getattr(exc, "message", exc))
                error = f"{code}: {message}" if code else message
                outcome = {"status": "error", "phase": "error", "error": error}
                failed_message = error
        finally:
            if not guard.finished:
                fin = guard.finish(status, "build failed" if status == "failed" else None)
                if fin and fin.get("cleanup"):
                    self._last_finalize = fin["cleanup"]
            with self._lock:
                if self._lifecycle is guard:
                    self._lifecycle = None
            # D6: release first, publish terminal state second (t8 F-323 race).
            self._end_write()
            with self._lock:
                if outcome:
                    self._job.update(**outcome)
                if self._job.get("status") == "running":
                    self._job.update(status="interrupted", phase="interrupted",
                                     message="job interrupted")
            if failed_message is not None:
                self._mark_agents_failed(failed_message)

    def _cleanup_generated_bundle(self, req: dict, train: str, val: str | None) -> dict:
        """R60: remove wizard-generated bundles, keep user sources and exports.

        Only bundles under ``<data_root>/runs/import-preprocess`` are ever
        removed; a user-selected preprocessed bundle is always kept.
        """
        root, _, _ = self._paths()
        generated_root = (root / "runs" / "import-preprocess").resolve()
        storage = self._storage()
        removed = []
        for candidate in [train, val, req.get("preprocess_dir")]:
            raw = str(candidate or "").strip()
            if not raw:
                continue
            path = Path(raw).expanduser().resolve()
            inside = str(path).startswith(str(generated_root) + os.sep)
            if not inside or not (path / "manifest.csv").exists():
                continue
            res = cleanup_preprocess(path, ledger=storage, reason="user_discard_after_build")
            removed.append({"path": str(path), "cleaned": res.get("cleaned")})
        if not removed:
            return None
        return {"cleaned": [r for r in removed if r["cleaned"]], "kept": []}

    # ---- apply ----
    @_guarded("apply")
    def apply(self, req: dict) -> dict:
        storage = None
        out = None
        flow_id = None
        try:
            req = req or {}
            _, assets_dir, runs_dir = self._paths()
            asset = req.get("asset") or ""
            asset_path = Path(asset) if Path(asset).exists() else assets_dir / asset
            out = req.get("out") or str(runs_dir / "apply" / datetime.now().strftime("%Y%m%d-%H%M%S"))
            storage = self._storage()
            flow_id = req.get("flow_id") or self._flow_id
            # R38: apply must also pass the storage gate before writing anything.
            storage.ensure_capacity()
            # Register before work starts so a crash leaves a ledger entry that
            # the finalizer can use to delete the half-written output (R96.4).
            storage.record_apply(out, "start", flow_id=flow_id, mode=req.get("mode", "batch"))
            with self._lock:
                self._apply_progress = {"active": True, "done": 0, "total": None,
                                        "unit_id": None, "percent": 0.0}

            def _progress(done, total, unit_id=None):
                with self._lock:
                    self._apply_progress = {
                        "active": True, "done": int(done), "total": int(total),
                        "unit_id": str(unit_id) if unit_id else None,
                        "percent": (float(done) * 100.0 / float(total)) if total else 0.0,
                    }

            rep = apply_path(
                asset_path, req["input"], out,
                mode=req.get("mode", "batch"),
                unit_id=req.get("unit_id") or None,
                window_index=int(req["window_index"]) if req.get("window_index") not in (None, "") else None,
                labels_path=req.get("labels_path") or None,
                progress=_progress,
            )
            with self._lock:
                if self._apply_progress:
                    self._apply_progress.update(active=False, done=self._apply_progress.get("total") or 0,
                                                percent=100.0)
            storage.record_apply(out, "done", flow_id=flow_id, mode=req.get("mode", "batch"))
            return {"ok": True, "report": rep, "out": out}
        except Exception as exc:  # noqa: BLE001
            if storage is not None and out is not None:
                storage.record_apply(out, "failed", flow_id=flow_id, mode=(req or {}).get("mode", "batch"))
                try:
                    # Half-written apply outputs are removed; completed ones stay.
                    # Scope to this apply's flow (flow-scoped ledger rows must not
                    # be skipped by the global sweep).
                    finalize_apply_outputs(storage, flow_id=flow_id)
                except Exception:  # noqa: BLE001 - cleanup is best effort
                    pass
            with self._lock:
                if self._apply_progress:
                    self._apply_progress.update(active=False)
            return {"ok": False, "code": getattr(exc, "code", "F-270"),
                    "message": str(getattr(exc, "message", exc)),
                    "detail": getattr(exc, "detail", None)}

    # ---- preprocessing only (R51-R53) ----
    @_guarded("apply")
    def only_preprocess(self, req: dict) -> dict:
        try:
            req = req or {}
            _, assets_dir, runs_dir = self._paths()
            asset = req.get("asset") or ""
            asset_path = Path(asset) if str(asset) and Path(asset).exists() else assets_dir / asset
            out = req.get("out") or str(
                runs_dir / "preprocess" / datetime.now().strftime("%Y%m%d-%H%M%S"))
            self._storage().ensure_capacity()
            storage = self._storage()
            rep = apply_preprocessing_only(
                asset_path, req["input"], out,
                mode=req.get("mode", "batch"),
                unit_id=req.get("unit_id") or None,
                window_index=int(req["window_index"]) if req.get("window_index") not in (None, "") else None,
                export_dir=req.get("export_dir") or None,
                storage=storage,
            )
            export = rep.get("export") or {}
            if export.get("path"):
                storage.record_export(
                    kind="preprocess", source_path=rep["out_dir"],
                    export_path=export["path"],
                    flow_id=req.get("flow_id") or self._flow_id,
                    sha256=export.get("report_sha256"), actor="user",
                )
            return {"ok": True, "report": rep, "out": rep["out_dir"]}
        except Exception as exc:  # noqa: BLE001
            detail = getattr(exc, "detail", None) or {}
            return {"ok": False, "code": getattr(exc, "code", "F-060"),
                    "message": str(getattr(exc, "message", exc)),
                    "detail": detail,
                    "out": detail.get("out_dir")}

    def inspect_windows(self, req: dict) -> dict:
        try:
            req = req or {}
            _, assets_dir, _ = self._paths()
            asset = req.get("asset") or ""
            asset_path = Path(asset) if str(asset) and Path(asset).exists() else assets_dir / asset
            res = inspect_windows(asset_path, req["input"], unit_id=req.get("unit_id") or None)
            return {"ok": True, "result": res}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "code": getattr(exc, "code", "F-272"), "message": str(exc)}
