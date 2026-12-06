"""Storage lifecycle: ledger, limit gate, cleanup, reset/archive, crash recovery, imports (R38/R46/R49/R63).

All writes stay under ``<data_root>`` (R49.6); temp files use ``<data_root>/.tmp``
and are removed on recovery.  A reset never deletes user source files: it only
touches paths that resolve *inside* the data root.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import socket
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .errors import AsaError
from .process import process_exists, process_group, process_start_token
from .overlay import atomic_write_text, load_json, now_iso, read_jsonl, sha256_file

CATEGORIES = ("runs", "assets", "cache", "knowledge", "history", "imports", "exports")
GB = 1024 ** 3
#: Fraction of the data-root disk's *free* space used as the recommended limit.
RECOMMENDED_FRACTION = 0.90
#: Conservative fallback when the filesystem cannot be inspected.
FALLBACK_LIMIT_GB = 5.0
#: Legacy name kept for callers/tests; new code should use the recommended limit.
DEFAULT_LIMIT_GB = FALLBACK_LIMIT_GB
#: Upper bound that still converts to a safe Python int byte count.
MAX_LIMIT_GB = 8_000_000_000.0
EXPORT_SCHEMA = "asa.exports/v1"
TERMINAL_PHASES = {"done", "failed", "aborted", "interrupted"}
ARCHIVE_SKIP_EXT = {".npz", ".npy", ".joblib", ".pkl", ".pickle", ".bin", ".pt", ".pth",
                    ".h5", ".hdf5", ".mat", ".edf", ".bdf", ".set", ".fif", ".gdf",
                    ".zip", ".7z", ".tar", ".gz", ".parquet", ".feather", ".onnx"}
KEEP_ON_SUCCESS = {"flow.json", "telemetry.json", "report.json", "metrics.json", "failure.json", "provenance.json",
                   "approval.json", "proposal.json", "task_card.json", "preprocessing.json",
                   "split_plan.json", "MANIFEST.json", "asset.json", "summary.md", "README.md"}
KEEP_DIRS_ON_SUCCESS = {"sessions", "proposal", "logs", "reports", "split", "space"}
KEEP_ON_FAILURE = {"flow.json", "telemetry.json", "report.json", "failure.json", "proposal.json",
                   "task_card.json", "preprocessing.json", "MANIFEST.json"}
KEEP_DIRS_ON_FAILURE = {"proposal", "logs", "reports"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _coerce_limit_gb(value) -> float:
    """Strictly parse a storage limit; raises ``F-001`` with a clear reason."""
    if isinstance(value, bool) or value is None:
        raise AsaError("F-001", f"storage limit must be a number, got {value!r}",
                       {"reason": "INVALID_LIMIT", "value": str(value)[:64]})
    if isinstance(value, int):
        # Huge Python ints raise OverflowError in float(); classify before conversion
        # so a persisted 10**400 can never crash construction/report (R38/t17).
        if value <= 0:
            raise AsaError("F-001", f"storage limit must be positive, got {value!r}",
                           {"reason": "NON_POSITIVE_LIMIT", "value": str(value)[:64]})
        if value > MAX_LIMIT_GB:
            raise AsaError("F-001",
                           f"storage limit is too large; max supported is {MAX_LIMIT_GB:g} GB",
                           {"reason": "LIMIT_TOO_LARGE", "value": str(value)[:64],
                            "max_limit_gb": MAX_LIMIT_GB})
        limit = float(value)
    else:
        try:
            limit = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AsaError("F-001", f"storage limit must be a number, got {value!r}",
                           {"reason": "INVALID_LIMIT", "value": str(value)[:64]}) from exc
    if not math.isfinite(limit):
        raise AsaError("F-001", f"storage limit must be finite, got {value!r}",
                       {"reason": "NON_FINITE_LIMIT", "value": str(value)[:64]})
    if limit <= 0:
        raise AsaError("F-001", f"storage limit must be positive, got {limit:g}",
                       {"reason": "NON_POSITIVE_LIMIT", "limit_gb": limit})
    if limit > MAX_LIMIT_GB:
        raise AsaError("F-001",
                       f"storage limit is too large ({limit:g} GB); max supported is {MAX_LIMIT_GB:g} GB",
                       {"reason": "LIMIT_TOO_LARGE", "limit_gb": limit,
                        "max_limit_gb": MAX_LIMIT_GB})
    return limit


def _coerce_need_bytes(value) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        raise AsaError("F-001", "need_bytes must be a non-negative number",
                       {"reason": "INVALID_NEED_BYTES"})
    if isinstance(value, int):
        if value < 0:
            raise AsaError("F-001", f"need_bytes must be non-negative, got {value!r}",
                           {"reason": "INVALID_NEED_BYTES"})
        return value
    try:
        need = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AsaError("F-001", f"need_bytes must be a number, got {value!r}",
                       {"reason": "INVALID_NEED_BYTES"}) from exc
    if not math.isfinite(need) or need < 0:
        raise AsaError("F-001", f"need_bytes must be finite and non-negative, got {value!r}",
                       {"reason": "INVALID_NEED_BYTES"})
    return int(need)


class ExportLedger:
    """Which data-root artifacts were exported outside the data root (R96).

    Every row records the data-root ``source_path`` and the outside
    ``export_path`` (+ sha256/size when available).  The finalizer keeps exported
    sources during interrupted cleanup and stamps them into reset archives.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.path = self.root / "exports" / "exports.jsonl"

    def rows(self, flow_id: str | None = None, kind: str | None = None) -> list[dict]:
        rows = read_jsonl(self.path)
        if flow_id is not None:
            rows = [r for r in rows if r.get("flow_id") in (None, flow_id)]
        if kind is not None:
            rows = [r for r in rows if r.get("kind") == kind]
        return rows

    def record(self, *, kind: str, source_path: str | Path | None = None,
               export_path: str | Path | None = None, flow_id: str | None = None,
               sha256: str | None = None, size: int | None = None,
               actor: str = "user", note: str | None = None,
               meta: dict | None = None) -> dict:
        """Record one export; idempotent for the same (kind, source, export)."""
        src = Path(source_path).expanduser().resolve() if source_path else None
        dst = Path(export_path).expanduser().resolve() if export_path else None
        if dst is not None and dst.exists() and dst.is_file():
            if not sha256:
                try:
                    sha256 = sha256_file(dst)
                except OSError:
                    sha256 = None
            if size is None:
                try:
                    size = dst.stat().st_size
                except OSError:
                    size = None
        row = {
            "schema": EXPORT_SCHEMA,
            "ts": _now(),
            "kind": kind,
            "flow_id": flow_id,
            "source_path": str(src) if src else None,
            "export_path": str(dst) if dst else None,
            "sha256": sha256,
            "size": int(size) if size is not None else None,
            "external": bool(dst is not None and not self._is_inside(dst)),
            "actor": actor,
            "note": note,
            "meta": dict(meta or {}),
        }
        for existing in self.rows():
            if (existing.get("kind"), existing.get("source_path"),
                    existing.get("export_path")) == (row["kind"], row["source_path"], row["export_path"]):
                out = dict(existing)
                out["deduped"] = True
                return out
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return row

    def _is_inside(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.root.resolve())
            return True
        except ValueError:
            return False

    def sources(self, flow_id: str | None = None) -> set[str]:
        out = set()
        for row in self.rows(flow_id=flow_id):
            if row.get("source_path"):
                out.add(str(Path(row["source_path"]).expanduser().resolve()))
        return out

    def is_exported(self, path: str | Path, flow_id: str | None = None) -> bool:
        """True when *path* (or a parent directory) was exported to the outside."""
        p = Path(path).expanduser().resolve()
        for raw in self.sources(flow_id=flow_id):
            src = Path(raw)
            if p == src or src in p.parents:
                return True
        return False

    def check(self) -> dict:
        ok, missing, changed = [], [], []
        for row in self.rows():
            dest = row.get("export_path")
            if not dest:
                continue
            p = Path(dest)
            if not p.exists():
                missing.append({"kind": row.get("kind"), "path": dest,
                                "source": row.get("source_path")})
                continue
            if row.get("sha256") and p.is_file():
                try:
                    actual = sha256_file(p)
                except OSError:
                    actual = None
                if actual and actual != row["sha256"]:
                    changed.append({"kind": row.get("kind"), "path": dest,
                                    "expected": row["sha256"], "actual": actual})
                    continue
            ok.append({"kind": row.get("kind"), "path": dest, "source": row.get("source_path")})
        return {"ok": ok, "missing": missing, "changed": changed,
                "all_ok": not missing and not changed}


class StorageManager:
    """Storage bookkeeping with a dynamic, disk-derived **maximum** limit (R38/t20).

    ``max_limit_gb`` is recomputed from the data-root filesystem on construction
    and on every ``usage()`` / ``report()`` / ``ensure_capacity()`` call as
    ``disk_free_gb × RECOMMENDED_FRACTION`` (90%).  The configured limit is kept
    separately: ``effective_limit_gb = min(config_limit_gb, max_limit_gb)``.  A
    configuration above the current maximum is clamped for enforcement **without
    silently rewriting it**; ``limit_warning`` explains it and ``adopt_max()``
    returns the value a settings UI may persist.

    Invalid/oversized configuration never crashes construction or reporting: it
    falls back to the maximum and reports ``limit_source="fallback_invalid"``.
    ``set_limit_gb`` is the strict setter: invalid input or a value above the
    dynamic maximum raises a structured ``F-001`` (``reason="EXCEEDS_MAX"``).
    When the filesystem cannot be inspected, a documented fallback maximum
    (``FALLBACK_LIMIT_GB``) is used with a warning.

    ``disk_usage_fn`` can be injected in tests (``shutil.disk_usage`` by default).
    """

    def __init__(self, data_root: str | Path, limit_gb: float | None = None, *,
                 disk_usage_fn=None, recommended_fraction: float = RECOMMENDED_FRACTION,
                 allow_over_recommended: bool = False):
        self.root = Path(data_root).expanduser()
        self._disk_usage_fn = disk_usage_fn or shutil.disk_usage
        self.recommended_fraction = float(recommended_fraction)
        #: legacy alias for allowing a configured value above the dynamic max
        self.allow_over_max = bool(allow_over_recommended)
        self._allow_over = self.allow_over_max
        #: optional flow association for ledger rows appended by helpers that do
        #: not know the flow (asset export, preprocessing tools, ...)
        self.active_flow_id: str | None = None
        self.disk = self._read_disk()
        self.max_limit_gb = self._max_from_disk()
        self.config_limit_gb = None if limit_gb is None else limit_gb
        self.requested_limit_gb = limit_gb
        self._limit_gb = self.max_limit_gb
        self.limit_source = "recommended_default"
        self.limit_warning = None
        self._adopted = False
        self._apply_config(limit_gb)

    # ---- disk / dynamic max -------------------------------------------
    def _disk_target(self) -> Path:
        """The data root itself, or its nearest existing parent for disk stats."""
        p = self.root.expanduser()
        try:
            p = p.resolve(strict=False)
        except OSError:
            p = p.absolute()
        while not p.exists() and p.parent != p:
            p = p.parent
        return p

    def _read_disk(self) -> dict:
        try:
            usage = self._disk_usage_fn(self._disk_target())
            total, used, free = int(usage.total), int(usage.used), int(usage.free)
        except (OSError, ValueError, TypeError, AttributeError):
            return {"available": False, "total_bytes": None, "used_bytes": None,
                    "free_bytes": None}
        return {"available": True, "total_bytes": max(0, total),
                "used_bytes": max(0, used), "free_bytes": max(0, free)}

    def _max_from_disk(self) -> float:
        if not self.disk["available"]:
            return FALLBACK_LIMIT_GB
        return max(0.0, (self.disk["free_bytes"] / GB) * self.recommended_fraction)

    def refresh_limits(self) -> float:
        """Re-read the filesystem and re-derive max/effective limits (R38)."""
        self.disk = self._read_disk()
        self.max_limit_gb = self._max_from_disk()
        self._apply_config(self.config_limit_gb)
        return self.max_limit_gb

    @property
    def recommended_limit_gb(self) -> float:
        """Backward-compatible alias of the dynamic maximum (t17 name)."""
        return self.max_limit_gb

    def _apply_config(self, raw) -> None:
        """Resolve config -> effective limit; never raises (reports warnings)."""
        self.requested_limit_gb = raw
        if not self.disk["available"]:
            effective = FALLBACK_LIMIT_GB
            if raw is not None:
                try:
                    effective = min(_coerce_limit_gb(raw), FALLBACK_LIMIT_GB)
                except AsaError:
                    effective = FALLBACK_LIMIT_GB
            self._limit_gb = effective
            self.limit_source = "fallback_disk_unknown"
            self.limit_warning = ("disk free space is unavailable; using the fallback "
                                  f"maximum {FALLBACK_LIMIT_GB:g} GB")
            return
        max_gb = self.max_limit_gb
        if raw is None:
            self._limit_gb = max_gb
            self.limit_source = "recommended_default"
            self.limit_warning = (None if max_gb > 0 else
                                  "the data-root disk reports no free space; effective limit is 0 GB")
            return
        try:
            limit = _coerce_limit_gb(raw)
        except AsaError as exc:
            self._limit_gb = max_gb
            self.limit_source = "fallback_invalid"
            self.limit_warning = f"{exc.message}; using the maximum {max_gb:g} GB"
            return
        if limit > max_gb + 1e-9:
            if self._allow_over:
                self._limit_gb = limit
                self.limit_source = "explicit_over_max"
                self.limit_warning = (f"configured {limit:g} GB exceeds the dynamic maximum "
                                      f"{max_gb:g} GB; using the configured value because "
                                      "allow_over_recommended=True")
                return
            self._limit_gb = max_gb
            self.limit_source = "clamped_to_max"
            self.limit_warning = (
                f"configured {limit:g} GB exceeds the dynamic maximum {max_gb:g} GB "
                f"({self.recommended_fraction:.0%} of free disk); effective limit clamped "
                f"to {max_gb:g} GB; call adopt_max() to save the new value")
            return
        self._limit_gb = limit
        self.limit_source = "adopted_max" if (self._adopted and abs(limit - max_gb) <= 1e-9) else "explicit"
        self.limit_warning = None

    # ---- limit API -----------------------------------------------------
    @property
    def limit_gb(self) -> float:
        """Effective limit actually enforced (``min(config, max)``)."""
        return self._limit_gb

    @limit_gb.setter
    def limit_gb(self, value) -> None:
        # Direct assignment updates the configured value; invalid values raise.
        limit = _coerce_limit_gb(value)
        self.refresh_limits()
        if limit > self.max_limit_gb + 1e-9 and not self._allow_over:
            self.config_limit_gb = limit
            self._limit_gb = self.max_limit_gb
            self.limit_source = "clamped_to_max"
            self.limit_warning = (f"configured {limit:g} GB exceeds the dynamic maximum "
                                  f"{self.max_limit_gb:g} GB; effective limit clamped")
            return
        self.config_limit_gb = limit
        self._apply_config(limit)

    def limit_bytes(self) -> int:
        return int(self._limit_gb * GB)

    def max_limit_bytes(self) -> int:
        return int(self.max_limit_gb * GB)

    def adopt_max(self, save=None) -> dict:
        """Adopt the current dynamic maximum as the configured limit (R38/t20).

        Core never writes the settings file itself (no silent config change): pass
        ``save`` (e.g. ``lambda v: service.save_settings({"storage_limit_gb": v})``)
        to persist, or use the returned ``storage_limit_gb``.  The current config
        remains untouched until this call.
        """
        self.refresh_limits()
        previous = self.config_limit_gb
        max_gb = self.max_limit_gb
        if save is not None:
            save(max_gb)
        self.config_limit_gb = max_gb
        self._adopted = True
        self._allow_over = False
        self._apply_config(max_gb)
        report = self.usage()
        report.update({
            "ok": True,
            "adopted": True,
            "saved": save is not None,
            "storage_limit_gb": max_gb,
            "previous_config_limit_gb": previous,
            "max_limit_gb": max_gb,
        })
        return report

    def disk_stats(self, *, refresh: bool = True) -> dict:
        """Data-root filesystem facts used by ``storage_report``."""
        if refresh:
            self.refresh_limits()
        d = self.disk
        return {
            "disk_available": bool(d["available"]),
            "disk_total_gb": round(d["total_bytes"] / GB, 3) if d["available"] else None,
            "disk_used_gb": round(d["used_bytes"] / GB, 3) if d["available"] else None,
            "disk_free_gb": round(d["free_bytes"] / GB, 3) if d["available"] else None,
            "recommended_fraction": self.recommended_fraction,
            "max_limit_gb": round(self.max_limit_gb, 6),
            "recommended_limit_gb": round(self.max_limit_gb, 3),
        }

    # ---- paths ---------------------------------------------------------
    @property
    def ledger_path(self) -> Path:
        return self.root / "ledger.jsonl"

    @property
    def history_dir(self) -> Path:
        return self.root / "history"

    @property
    def resets_path(self) -> Path:
        return self.history_dir / "resets.jsonl"

    @property
    def tmp_dir(self) -> Path:
        return self.root / ".tmp"

    @property
    def imports_dir(self) -> Path:
        return self.root / "imports"

    def flow_dirs(self, flow_id: str) -> list[Path]:
        safe = self._safe_name(flow_id)
        out = []
        for cand in (self.root / "runs" / "flows" / safe, self.root / "runs" / safe):
            if cand.is_dir():
                out.append(cand)
        return out

    def preprocess_dirs(self, flow_id: str | None = None) -> list[Path]:
        """R42: preprocessing-product directories only (never model/space outputs).

        Layouts covered: ``runs/import-preprocess`` (wizard bundles),
        ``runs/preprocess`` (preprocessing-only runs) and per-flow
        ``<flow>/preprocess`` / ``<flow>/import-preprocess``.
        """
        candidates: list[Path] = [self.root / "runs" / "import-preprocess",
                                  self.root / "runs" / "preprocess"]
        if flow_id:
            dirs = self.flow_dirs(flow_id)
        else:
            flows = self.root / "runs" / "flows"
            dirs = sorted(p for p in flows.iterdir() if p.is_dir()) if flows.is_dir() else []
            dirs += [p for p in (self.root / "runs").iterdir()
                     if p.is_dir() and p.name not in ("flows", "import-preprocess",
                                                      "preprocess", "apply")] \
                if (self.root / "runs").is_dir() else []
        for d in dirs:
            candidates.extend([d / "preprocess", d / "import-preprocess"])
        out: list[Path] = []
        for path in candidates:
            if path.is_dir() and not path.is_symlink():
                out.append(path)
        return out

    def flow_json(self, flow_id: str) -> Path | None:
        for d in self.flow_dirs(flow_id):
            p = d / "flow.json"
            if p.exists():
                return p
        return None

    # ---- safety --------------------------------------------------------
    @staticmethod
    def _safe_name(name: str) -> str:
        name = str(name or "").strip()
        if not name or name in {".", ".."} or "/" in name or "\\" in name or name.startswith("."):
            raise AsaError("F-001", f"invalid name: {name!r}")
        return name

    def resolve(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.root / p
        return p.resolve()

    def _assert_deletable(self, path: str | Path) -> Path:
        rp = self.resolve(path)
        root = self.root.resolve()
        if rp == root:
            raise AsaError("F-001", "refusing to delete the data root")
        if not str(rp).startswith(str(root) + os.sep):
            raise AsaError("F-001", f"refusing to delete outside data root: {rp}")
        return rp

    # ---- usage / limit (R38) ------------------------------------------
    def usage(self) -> dict:
        """Usage report with dynamically recomputed max limit (R38/t20).

        Required keys: ``disk_total_gb``, ``disk_free_gb``, ``recommended_limit_gb``
        (alias of the dynamic maximum), ``max_limit_gb``.  ``config_limit_gb`` is
        the stored setting; ``limit_gb``/``effective_limit_gb`` is what is enforced
        (``min(config, max)``).  ``limit_source``/``limit_warning`` explain clamps
        and fallbacks; a clamped config is **not** rewritten by core.
        """
        self.refresh_limits()
        cats = {}
        for name in CATEGORIES:
            p = self.root / name
            size, files = _dir_size(p) if p.exists() else (0, 0)
            cats[name] = {"bytes": size, "files": files}
        used = sum(c["bytes"] for c in cats.values())
        limit_bytes = self.limit_bytes()
        max_bytes = self.max_limit_bytes()
        disk = self.disk_stats(refresh=False)
        config = self.config_limit_gb
        over_max = bool(isinstance(config, (int, float)) and not isinstance(config, bool)
                        and config > self.max_limit_gb + 1e-9)
        report = {
            "schema": "asa.storage/v1",
            "data_root": str(self.root),
            "limit_gb": self._limit_gb,
            "effective_limit_gb": self._limit_gb,
            "config_limit_gb": config,
            "max_limit_gb": round(self.max_limit_gb, 6),
            "limit_bytes": limit_bytes,
            "max_limit_bytes": max_bytes,
            "limit_source": self.limit_source,
            "limit_warning": self.limit_warning,
            "requested_limit_gb": self.requested_limit_gb,
            "used_bytes": used,
            "used_gb": round(used / GB, 3),
            "over_limit": used > limit_bytes,
            "over_max": over_max,
            "adopt_available": over_max,
            # kept for t17 callers: effective never exceeds the dynamic max
            "over_recommended": bool(self.max_limit_gb > 0
                                     and self._limit_gb > self.max_limit_gb + 1e-9),
            "categories": cats,
            "ledger_lines": len(read_jsonl(self.ledger_path)),
        }
        report.update(disk)
        return report

    def set_limit_gb(self, limit_gb: float, *, allow_over_max: bool | None = None,
                     allow_over_recommended: bool | None = None) -> dict:
        """Strictly set the configured limit; returns the updated usage report.

        Invalid / NaN / infinite / non-positive / oversized values and values above
        the **dynamic maximum** raise ``F-001`` (``reason="EXCEEDS_MAX"``), so a
        settings UI can show a message instead of crashing.  The maximum is
        re-read before the comparison.  Passing ``allow_over_max=True`` (or the
        t17 alias ``allow_over_recommended``) permits a value above the max and
        records ``limit_source="explicit_over_max"``.
        """
        limit = _coerce_limit_gb(limit_gb)
        self.refresh_limits()
        allow = self._allow_over
        if allow_over_max is not None:
            allow = bool(allow_over_max)
        elif allow_over_recommended is not None:
            allow = bool(allow_over_recommended)
        self._allow_over = allow
        if not allow and limit > self.max_limit_gb + 1e-9:
            disk = self.disk_stats(refresh=False)
            raise AsaError(
                "F-001",
                f"storage limit {limit:g} GB exceeds the dynamic maximum "
                f"{self.max_limit_gb:g} GB "
                f"({self.recommended_fraction:.0%} of free disk "
                f"{disk.get('disk_free_gb')} GB)",
                {"reason": "EXCEEDS_MAX", "limit_gb": limit,
                 "max_limit_gb": self.max_limit_gb,
                 "recommended_limit_gb": self.max_limit_gb,
                 "recommended_fraction": self.recommended_fraction,
                 "disk_free_gb": disk.get("disk_free_gb")})
        self.config_limit_gb = limit
        self._adopted = False
        if allow and limit > self.max_limit_gb + 1e-9:
            self._limit_gb = limit
            self.limit_source = "explicit_over_max"
            self.limit_warning = (f"configured {limit:g} GB exceeds the dynamic maximum "
                                  f"{self.max_limit_gb:g} GB")
        else:
            self._apply_config(limit)
        self.requested_limit_gb = limit
        return self.usage()

    def ensure_capacity(self, need_bytes: int = 0) -> dict:
        """Block generation when used > dynamic max or over the effective limit."""
        need = _coerce_need_bytes(need_bytes)
        u = self.usage()  # recomputes max_limit_gb from the filesystem
        used = u["used_bytes"]
        if used > u["max_limit_bytes"]:
            raise AsaError(
                "F-080",
                f"used space {u['used_gb']:.2f} GB exceeds the dynamic maximum "
                f"{u['max_limit_gb']:.3f} GB ({self.recommended_fraction:.0%} of free disk); "
                "clean up before generating more",
                {**u, "reason": "USED_EXCEEDS_MAX"})
        if used > u["limit_bytes"]:
            raise AsaError("F-080",
                           f"storage limit exceeded: {u['used_gb']:.2f} GB > {self._limit_gb:g} GB; "
                           "clean up before generating more",
                           {**u, "reason": "USED_EXCEEDS_LIMIT"})
        if need and used + need > u["limit_bytes"]:
            needed = used + need
            try:
                measured = f"{needed / GB:.2f} GB"
            except (OverflowError, ValueError):
                measured = f"{needed} bytes"
            reason = ("PROJECTED_EXCEEDS_MAX" if used + need > u["max_limit_bytes"]
                      else "PROJECTED_EXCEEDS_LIMIT")
            raise AsaError("F-080",
                           f"storage limit would be exceeded: {measured} "
                           f"> {self._limit_gb:g} GB",
                           {**u, "need_bytes": need, "reason": reason})
        return u

    # ---- file ledger ---------------------------------------------------
    def append(self, entry: dict) -> dict:
        """Append a caller-formatted ledger row (``asa.ledger/v1``).

        ``core.preprocess``/``core.build`` accept a ledger object exposing
        ``register(entry)``; passing a :class:`StorageManager` therefore lands
        their create/cleanup/keep records in ``ledger.jsonl`` here.
        """
        row = dict(entry)
        row.setdefault("schema", "asa.ledger/v1")
        row.setdefault("ts", _now())
        row.setdefault("action", "event")
        if row.get("flow_id") is None and self.active_flow_id:
            row["flow_id"] = self.active_flow_id
        if row.get("path") and not row.get("category"):
            try:
                row["category"] = self._category(Path(str(row["path"])))
            except (OSError, ValueError):
                row["category"] = "external"
        self._append_ledger(row)
        if row.get("action") == "export" and row.get("source"):
            try:
                self.exports.record(
                    kind=str(row.get("kind") or "asset"),
                    source_path=row.get("source"),
                    export_path=row.get("path"),
                    flow_id=row.get("flow_id"),
                    sha256=row.get("sha256"),
                    size=row.get("size"),
                    actor=str(row.get("actor") or "user"),
                    note=row.get("note"),
                )
            except (OSError, ValueError):
                pass
        return row

    def register(self, path: str | Path | dict, category: str | None = None,
                 flow_id: str | None = None, note: str | None = None) -> dict:
        if isinstance(path, dict):
            return self.append(path)
        rp = self.resolve(path)
        if not rp.exists():
            raise AsaError("F-070", f"path does not exist: {rp}")
        if not str(rp).startswith(str(self.root.resolve()) + os.sep):
            raise AsaError("F-001", f"path is outside data root: {rp}")
        if rp.is_dir():
            size, files = _dir_size(rp)
            digest = None
        else:
            size, files = rp.stat().st_size, 1
            digest = sha256_file(rp)
        entry = {"ts": _now(), "action": "register", "path": str(rp),
                 "category": category or self._category(rp), "flow_id": flow_id,
                 "size": size, "files": files, "sha256": digest, "note": note}
        self._append_ledger(entry)
        return entry

    def mark_deleted(self, path: str | Path, category: str | None = None,
                     flow_id: str | None = None, size: int | None = None,
                     files: int | None = None) -> dict:
        entry = {"ts": _now(), "action": "delete", "path": str(Path(path)),
                 "category": category or self._category(Path(path)), "flow_id": flow_id,
                 "size": int(size or 0), "files": int(files or 0)}
        self._append_ledger(entry)
        return entry

    def _category(self, path: Path) -> str:
        try:
            rel = path.resolve().relative_to(self.root.resolve())
        except ValueError:
            return "external"
        return rel.parts[0] if rel.parts else "root"

    def _append_ledger(self, entry: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

    def ledger(self, flow_id: str | None = None, category: str | None = None) -> list[dict]:
        rows = read_jsonl(self.ledger_path)
        if flow_id is not None:
            rows = [r for r in rows if r.get("flow_id") == flow_id]
        if category is not None:
            rows = [r for r in rows if r.get("category") == category]
        return rows

    # ---- exports ledger (R96) ------------------------------------------
    @property
    def exports(self) -> ExportLedger:
        return ExportLedger(self.root)

    def record_export(self, *, kind: str, source_path: str | Path,
                      export_path: str | Path, flow_id: str | None = None,
                      sha256: str | None = None, size: int | None = None,
                      actor: str = "user", note: str | None = None,
                      meta: dict | None = None) -> dict:
        """Record an export in both the file ledger and ``exports/exports.jsonl``."""
        src = self.resolve(source_path)
        dst = self.resolve(export_path) if export_path else None
        row = {"ts": _now(), "action": "export", "kind": kind,
               "path": str(dst) if dst else None, "source": str(src),
               "flow_id": flow_id, "sha256": sha256, "content_sha256": sha256,
               "size": size, "actor": actor, "note": note}
        if dst is not None and dst.exists() and dst.is_file() and size is None:
            row["size"] = dst.stat().st_size
        self.append(row)
        # ``append`` mirrors the row into the export ledger; return that row so
        # callers see the idempotent ``deduped`` flag.
        return self.exports.record(kind=kind, source_path=src, export_path=dst,
                                   flow_id=flow_id, sha256=sha256,
                                   size=row.get("size"), actor=actor,
                                   note=note, meta=meta)

    def exported_sources(self, flow_id: str | None = None) -> set[str]:
        return self.exports.sources(flow_id=flow_id)

    def is_exported(self, path: str | Path, flow_id: str | None = None) -> bool:
        return self.exports.is_exported(path, flow_id=flow_id)

    # ---- product tracking (ledger-only cleanup, R96.4/R96.7) ----------
    def track(self, path: str | Path, flow_id: str | None = None,
              kind: str | None = None) -> dict:
        rp = self.resolve(path)
        if not str(rp).startswith(str(self.root.resolve()) + os.sep):
            raise AsaError("F-001", f"path is outside data root: {rp}")
        for row in self.ledger(flow_id=flow_id):
            if row.get("action") == "track" and row.get("path") == str(rp):
                return dict(row, deduped=True)
        entry = {"ts": _now(), "action": "track", "path": str(rp),
                 "category": self._category(rp), "flow_id": flow_id, "kind": kind}
        self._append_ledger(entry)
        return entry

    def track_many(self, paths, flow_id: str | None = None,
                   kind: str | None = None) -> list[dict]:
        existing = {row.get("path") for row in self.ledger(flow_id=flow_id)
                    if row.get("action") == "track"}
        out = []
        for path in paths:
            rp = self.resolve(path)
            if str(rp) in existing:
                continue
            entry = {"ts": _now(), "action": "track", "path": str(rp),
                     "category": self._category(rp), "flow_id": flow_id, "kind": kind}
            self._append_ledger(entry)
            existing.add(str(rp))
            out.append(entry)
        return out

    def tracked(self, flow_id: str | None = None) -> list[Path]:
        paths = []
        for row in self.ledger(flow_id=flow_id):
            if row.get("action") in ("register", "track") and row.get("path"):
                paths.append(Path(row["path"]).expanduser())
        # de-duplicate, keep order
        seen, out = set(), []
        for p in paths:
            key = str(p)
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    # ---- apply output ledger (R96.4) -----------------------------------
    def record_apply(self, path: str | Path, state: str, *,
                     flow_id: str | None = None, mode: str | None = None,
                     detail: dict | None = None) -> dict:
        if state not in ("start", "done", "failed", "cancelled"):
            raise AsaError("F-001", f"invalid apply state: {state}")
        return self.append({"action": f"apply_{state}", "path": str(self.resolve(path)),
                            "flow_id": flow_id, "mode": mode, "detail": detail or {}})

    def apply_outputs(self) -> list[dict]:
        """Latest ledger state per apply output directory."""
        rows = read_jsonl(self.ledger_path)
        out: dict[str, dict] = {}
        for row in rows:
            action = str(row.get("action") or "")
            if not action.startswith("apply_") or not row.get("path"):
                continue
            p = str(Path(row["path"]).expanduser())
            state = action[len("apply_"):]
            rec = out.setdefault(p, {"path": p, "flow_id": row.get("flow_id"),
                                     "state": None, "records": []})
            rec["records"].append({"ts": row.get("ts"), "state": state})
            if row.get("flow_id"):
                rec["flow_id"] = row.get("flow_id")
            if state in ("done", "kept"):
                rec["state"] = "done"
            elif state in ("failed", "cancelled"):
                if rec.get("state") != "done":
                    rec["state"] = "failed"
            elif rec.get("state") is None:
                rec["state"] = "start"
        return sorted(out.values(), key=lambda r: r["path"])

    # ---- delete helper -------------------------------------------------
    def _delete(self, path: Path, *, category: str | None = None,
                flow_id: str | None = None) -> dict:
        rp = self._assert_deletable(path)
        if not rp.exists():
            return {"path": str(rp), "bytes": 0, "files": 0, "missing": True}
        if rp.is_dir():
            size, files = _dir_size(rp)
            shutil.rmtree(rp)
        else:
            size, files = rp.stat().st_size, 1
            rp.unlink()
        self.mark_deleted(rp, category=category, flow_id=flow_id, size=size, files=files)
        return {"path": str(rp), "bytes": size, "files": files, "missing": False}

    # ---- flow.json helpers --------------------------------------------
    def _load_flow(self, flow_id: str) -> tuple[Path | None, dict]:
        p = self.flow_json(flow_id)
        if p is None:
            return None, {}
        return p, load_json(p, {}) or {}

    def _save_flow(self, path: Path, data: dict) -> None:
        atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    def flow_event(self, flow_id: str, kind: str, **payload) -> None:
        path, data = self._load_flow(flow_id)
        if path is None:
            return
        data.setdefault("events", []).append({"ts": _now(), "kind": kind, **payload})
        self._save_flow(path, data)

    # ---- cleanup (R38.4/R38.5) ----------------------------------------
    def _prune(self, flow_id: str, *, keep_files: set[str], keep_dirs: set[str],
               keep_preprocess_data: bool) -> dict:
        dirs = self.flow_dirs(flow_id)
        kept, deleted = [], []
        total_bytes = total_files = 0
        for base in dirs:
            for f in sorted(base.rglob("*")):
                if f.is_dir() or f.is_symlink() or not f.is_file():
                    continue
                rel = f.relative_to(base).as_posix()
                parts = rel.split("/")
                suffix = f.suffix.lower()
                remove = False
                if suffix == ".tmp":
                    remove = True
                elif parts[0] == "rounds":
                    remove = True
                elif parts[0] == "preprocess" and suffix in {".npz", ".npy"}:
                    remove = not keep_preprocess_data
                elif parts[0] in {"sessions", "logs"} and parts[0] not in keep_dirs:
                    remove = True
                elif f.name in keep_files:
                    remove = False
                elif parts[0] in keep_dirs:
                    remove = False
                elif suffix in ARCHIVE_SKIP_EXT:
                    remove = True
                elif f.stat().st_size > 1_000_000 and suffix not in {".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".yaml", ".yml"}:
                    remove = True
                else:
                    remove = False
                if remove:
                    try:
                        size = f.stat().st_size
                        f.unlink()
                        total_bytes += size
                        total_files += 1
                        deleted.append(str(f))
                    except OSError:
                        continue
                else:
                    kept.append(str(f))
        return {"kept": kept, "deleted": deleted, "deleted_bytes": total_bytes,
                "deleted_files": total_files, "dirs": [str(d) for d in dirs]}

    def cleanup_success(self, flow_id: str, *, keep_preprocess_data: bool = False) -> dict:
        res = self._prune(flow_id, keep_files=KEEP_ON_SUCCESS,
                          keep_dirs=KEEP_DIRS_ON_SUCCESS,
                          keep_preprocess_data=keep_preprocess_data)
        self.flow_event(flow_id, "cleanup", mode="success",
                        deleted_files=res["deleted_files"], deleted_bytes=res["deleted_bytes"],
                        keep_preprocess_data=bool(keep_preprocess_data))
        res["mode"] = "success"
        return res

    def cleanup_failure(self, flow_id: str, *, keep_logs: bool = True) -> dict:
        keep_dirs = set(KEEP_DIRS_ON_FAILURE)
        if keep_logs:
            keep_dirs |= {"sessions"}
        res = self._prune(flow_id, keep_files=KEEP_ON_FAILURE, keep_dirs=keep_dirs,
                          keep_preprocess_data=False)
        path, data = self._load_flow(flow_id)
        if path is not None:
            record = {"schema": "asa.failure/v1", "flow_id": flow_id, "failed_at": _now(),
                      "phase": data.get("phase"), "deleted_files": res["deleted_files"],
                      "deleted_bytes": res["deleted_bytes"], "keep_logs": bool(keep_logs)}
            atomic_write_text(path.parent / "failure.json",
                              json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        self.flow_event(flow_id, "cleanup", mode="failure",
                        deleted_files=res["deleted_files"], deleted_bytes=res["deleted_bytes"],
                        keep_logs=bool(keep_logs))
        res["mode"] = "failure"
        return res

    # ---- interrupted lifecycle (R96) ----------------------------------
    def mark_interrupted(self, flow_id: str, *, reason: str = "interrupted",
                         actor: str = "watchdog") -> dict:
        """Idempotently mark a running flow ``interrupted`` (R96.2/R96.3)."""
        flow_id = self._safe_name(flow_id)
        path, data = self._load_flow(flow_id)
        if path is None:
            d = self.root / "runs" / "flows" / flow_id
            d.mkdir(parents=True, exist_ok=True)
            path = d / "flow.json"
            data = {
                "schema": "asa.flow/v1", "flow_id": flow_id, "phase": "interrupted",
                "created_at": _now(), "counters": {}, "events": [],
            }
        phase = data.get("phase")
        if phase in ("done", "failed", "aborted"):
            return {"flow_id": flow_id, "phase": phase, "changed": False}
        data["phase"] = "interrupted"
        data["interrupted_at"] = _now()
        data.setdefault("events", []).append({
            "ts": _now(), "kind": "interrupted", "reason": reason, "actor": actor,
        })
        self._save_flow(path, data)
        record = {"schema": "asa.interrupted/v1", "flow_id": flow_id,
                  "interrupted_at": data["interrupted_at"], "reason": reason,
                  "actor": actor}
        atomic_write_text(path.parent / "interrupted.json",
                          json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        self.release_lock(flow_id)
        return {"flow_id": flow_id, "phase": "interrupted", "changed": True}

    def cleanup_interrupted(self, flow_id: str) -> dict:
        """Delete this run's unexported products, keeping the interrupted record (R96.4)."""
        flow_id = self._safe_name(flow_id)
        keep = {"flow.json", "interrupted.json"}
        deleted = []
        total_bytes = total_files = 0
        for base in self.flow_dirs(flow_id):
            for f in sorted(base.rglob("*")):
                if f.is_symlink():
                    continue
                if f.is_file():
                    rel = f.relative_to(base).as_posix()
                    if rel in keep:
                        continue
                    try:
                        size = f.stat().st_size
                        f.unlink()
                        total_bytes += size
                        total_files += 1
                        deleted.append(str(f))
                    except OSError:
                        continue
            for d in sorted((p for p in base.rglob("*") if p.is_dir()),
                            key=lambda p: len(str(p)), reverse=True):
                try:
                    d.rmdir()
                except OSError:
                    pass
        for owned in self._flow_owned_paths(flow_id):
            if not owned.exists() or owned.is_symlink():
                continue
            if any(str(owned).startswith(str(base) + os.sep) or str(owned) == str(base)
                   for base in self.flow_dirs(flow_id)):
                continue
            r = self._delete(owned, category="assets", flow_id=flow_id)
            if not r["missing"]:
                total_bytes += r["bytes"]
                total_files += r["files"]
                deleted.extend([r["path"]])
        self.flow_event(flow_id, "cleanup", mode="interrupted",
                        deleted_files=total_files, deleted_bytes=total_bytes)
        return {"mode": "interrupted", "flow_id": flow_id, "deleted": deleted,
                "deleted_files": total_files, "deleted_bytes": total_bytes}

    def interrupted_flows(self) -> list[str]:
        out = []
        flows_dir = self.root / "runs" / "flows"
        if not flows_dir.exists():
            return out
        for d in sorted(flows_dir.iterdir()):
            p = d / "flow.json"
            if p.is_file():
                data = load_json(p, {}) or {}
                if data.get("phase") == "interrupted":
                    out.append(data.get("flow_id") or d.name)
        return out

    # ---- reset + archive (R46/R63) ------------------------------------
    def _flow_owned_paths(self, flow_id: str) -> list[Path]:
        """Paths referenced by flow.json that this flow created (assets/runs only)."""
        _, data = self._load_flow(flow_id)
        found: set[Path] = set()
        root = self.root.resolve()
        allowed = [(root / "assets"), (root / "runs")]
        stack = [data]
        while stack:
            obj = stack.pop()
            if isinstance(obj, dict):
                stack.extend(obj.values())
            elif isinstance(obj, list):
                stack.extend(obj)
            elif isinstance(obj, str):
                raw = obj.strip()
                if not raw or len(raw) > 4096:
                    continue
                try:
                    p = Path(raw).expanduser()
                    rp = p.resolve() if p.is_absolute() else (self.root / p).resolve()
                except (OSError, ValueError):
                    continue
                if rp == root:
                    continue
                if any(str(rp).startswith(str(a) + os.sep) for a in allowed):
                    found.add(rp)
        return sorted(found)

    def _collect_archive(self, flow_id: str, max_file_bytes: int = 20 * 1024 * 1024) -> tuple[dict[str, Path], list[dict], list[dict]]:
        files: dict[str, Path] = {}
        skipped: list[dict] = []
        assets: list[dict] = []
        dirs = self.flow_dirs(flow_id)
        for base in dirs:
            for f in sorted(base.rglob("*")):
                if not f.is_file() or f.is_symlink():
                    continue
                rel = f.relative_to(base).as_posix()
                suffix = f.suffix.lower()
                try:
                    size = f.stat().st_size
                except OSError:
                    continue
                if suffix in ARCHIVE_SKIP_EXT:
                    skipped.append({"path": rel, "reason": "binary", "size": size})
                    continue
                if size > max_file_bytes:
                    skipped.append({"path": rel, "reason": "too_large", "size": size})
                    continue
                arc = f"{base.name}/{rel}"
                files[arc] = f
        for owned in self._flow_owned_paths(flow_id):
            if owned.is_file() and owned.suffix.lower() == ".json":
                rel = owned.relative_to(self.root.resolve()).as_posix()
                files.setdefault(rel, owned)
            if owned.is_dir():
                listing = []
                for f in sorted(owned.rglob("*")):
                    if f.is_file() and not f.is_symlink():
                        item = {"name": f.relative_to(owned).as_posix(), "size": f.stat().st_size}
                        try:
                            item["sha256"] = sha256_file(f)
                        except OSError:
                            item["sha256"] = None
                        listing.append(item)
                post = owned / "asset.json"
                if post.exists():
                    rel = post.relative_to(self.root.resolve()).as_posix()
                    files.setdefault(rel, post)
                assets.append({"path": owned.relative_to(self.root.resolve()).as_posix(),
                               "files": listing})
        return files, skipped, assets

    def _write_archive(self, flow_id: str, files: dict[str, Path], skipped: list[dict],
                       assets: list[dict], exported: list[dict]) -> dict:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = self.history_dir / f"{flow_id}-{ts}.zip"
        n = 2
        while target.exists():
            target = self.history_dir / f"{flow_id}-{ts}-{n}.zip"
            n += 1
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.tmp_dir / (target.name + ".tmp")
        manifest = {
            "schema": "asa.reset-archive/v1",
            "flow_id": flow_id,
            "created_at": now_iso(),
            "note": "flow/logs/reports/metrics/artifact JSON + hashes; no npz/models/cache",
            "files": [{"name": name, "bytes": p.stat().st_size} for name, p in sorted(files.items())],
            "skipped": skipped,
            "assets": assets,
            "exported": exported,
        }
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for name, p in sorted(files.items()):
                zf.write(p, name)
        tmp.replace(target)
        digest = sha256_file(target)
        return {"path": str(target), "sha256": digest,
                "bytes": target.stat().st_size,
                "files": len(files), "skipped": skipped, "assets": assets}

    def _append_reset(self, row: dict) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        with open(self.resets_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def reset(self, flow_id: str, *, reason: str = "user_reset", archive: bool = True,
              keep_preprocess_data: bool = False, actor: str = "user",
              exported: list[dict] | None = None) -> dict:
        """Reset one flow: archive small trace, delete task products, log resets.jsonl."""
        flow_id = self._safe_name(flow_id)
        exported = list(exported or [])
        for exp in exported:
            p = Path(str(exp.get("path") or ""))
            if p.is_file():
                exp.setdefault("sha256", sha256_file(p))
                exp["bytes"] = p.stat().st_size
        owned_paths = self._flow_owned_paths(flow_id)
        archive_info = None
        if archive:
            files, skipped, assets = self._collect_archive(flow_id)
            archive_info = self._write_archive(flow_id, files, skipped, assets, exported)
        deleted = []
        total_bytes = total_files = 0
        if not keep_preprocess_data:
            for d in self.flow_dirs(flow_id):
                r = self._delete(d, category="runs", flow_id=flow_id)
                if not r["missing"]:
                    deleted.append(r)
                    total_bytes += r["bytes"]
                    total_files += r["files"]
        else:
            self.cleanup_success(flow_id, keep_preprocess_data=True)
        for owned in owned_paths:
            if not owned.exists() or owned.is_symlink():
                continue
            r = self._delete(owned, category="assets", flow_id=flow_id)
            if not r["missing"]:
                deleted.append(r)
                total_bytes += r["bytes"]
                total_files += r["files"]
        imports_dropped = self.drop_imports_index()
        row = {
            "ts": _now(), "action": "reset", "flow_id": flow_id, "reason": reason,
            "actor": actor, "deleted_paths": len(deleted), "deleted_bytes": total_bytes,
            "deleted_files": total_files,
            "archive": (archive_info or {}).get("path"),
            "archive_sha256": (archive_info or {}).get("sha256"),
            "archive_files": (archive_info or {}).get("files"),
            "imports_manifests_dropped": imports_dropped["manifests"],
            "exported": exported,
            "deleted": [d["path"] for d in deleted],
        }
        self._append_reset(row)
        return {"schema": "asa.reset/v1", "flow_id": flow_id, "reason": reason,
                "archive": archive_info, "deleted": deleted,
                "deleted_bytes": total_bytes, "deleted_files": total_files,
                "imports_dropped": imports_dropped}

    def resets(self) -> list[dict]:
        return read_jsonl(self.resets_path)

    # ---- one-click clear (R38.3) -------------------------------------
    def clear_all(self, parts: list[str] | None = None, *, flow_id: str | None = None,
                  reason: str = "user_clear", actor: str = "user") -> dict:
        parts = list(parts or ["runs"])
        valid = set(CATEGORIES) | {"runs_flows", "preprocess"}
        bad = [p for p in parts if p not in valid]
        if bad:
            raise AsaError("F-001", f"unknown storage parts: {bad}")
        deleted = []
        total_bytes = total_files = 0
        if flow_id:
            targets = self.flow_dirs(self._safe_name(flow_id))
            if "preprocess" in parts:
                targets = self.preprocess_dirs(flow_id)
        else:
            targets = []
            for part in parts:
                if part == "preprocess":
                    targets.extend(self.preprocess_dirs())
                    continue
                p = self.root / part
                if p.exists():
                    targets.append(p)
                if part in {"runs", "runs_flows"}:
                    flows = self.root / "runs" / "flows"
                    if flows.exists():
                        targets.extend(sorted(flows.iterdir()))
            # de-duplicate parents/children
            uniq: list[Path] = []
            for t in sorted(set(targets), key=lambda p: len(str(p))):
                if not any(str(t).startswith(str(u) + os.sep) for u in uniq):
                    uniq.append(t)
            targets = uniq
        for t in targets:
            if t.exists():
                r = self._delete(t, category=self._category(t), flow_id=flow_id)
                if not r["missing"]:
                    deleted.append(r)
                    total_bytes += r["bytes"]
                    total_files += r["files"]
        row = {"ts": _now(), "action": "clear", "flow_id": flow_id, "reason": reason,
               "actor": actor, "parts": parts, "deleted_paths": len(deleted),
               "deleted_bytes": total_bytes, "deleted_files": total_files,
               "deleted": [d["path"] for d in deleted]}
        self._append_reset(row)
        return {"schema": "asa.clear/v1", "parts": parts, "deleted": deleted,
                "deleted_bytes": total_bytes, "deleted_files": total_files}

    # ---- imports pointer manifest (R63) -------------------------------
    @property
    def imports_index(self) -> Path:
        return self.imports_dir / "index.jsonl"

    def register_import(self, name: str | None, source_path: str | Path, *,
                        kind: str = "dataset", copied: bool = False,
                        snapshot_path: str | Path | None = None,
                        dims: dict | None = None, unit: str | None = None,
                        subject_mapping: dict | None = None, flow_id: str | None = None,
                        compute_hash: bool = True) -> dict:
        src = Path(source_path).expanduser()
        if not src.exists():
            raise AsaError("F-070", f"import source not found: {src}")
        base_name = self._safe_name(name or (src.name if src.is_file() else src.name))
        target_dir = self.imports_dir / base_name
        n = 2
        while target_dir.exists():
            base_name = f"{self._safe_name(name or src.name)}-{n}"
            target_dir = self.imports_dir / base_name
            n += 1
        if src.is_file():
            size = src.stat().st_size
            digest = sha256_file(src) if compute_hash else None
        else:
            size, _ = _dir_size(src)
            digest = None
        manifest = {
            "schema": "asa.imports/v1",
            "name": base_name,
            "kind": kind,
            "source_path": str(src.resolve()),
            "size": size,
            "sha256": digest,
            "copied": bool(copied or snapshot_path is not None),
            "snapshot_path": str(Path(snapshot_path).resolve()) if snapshot_path else None,
            "dims": dims,
            "unit": unit,
            "subject_mapping": subject_mapping,
            "flow_id": flow_id,
            "created_at": now_iso(),
            "note": "pointer only; source file is never moved/deleted",
        }
        target_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = target_dir / "manifest.json"
        atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        self.imports_dir.mkdir(parents=True, exist_ok=True)
        with open(self.imports_index, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n")
        return {**manifest, "manifest_path": str(manifest_path)}

    def list_imports(self) -> list[dict]:
        if not self.imports_dir.exists():
            return []
        out = []
        for d in sorted(self.imports_dir.iterdir()):
            if d.is_dir():
                m = load_json(d / "manifest.json")
                if m:
                    out.append(m)
        return out

    def check_imports(self) -> dict:
        ok, missing, changed = [], [], []
        for m in self.list_imports():
            src = Path(m.get("source_path") or "")
            if not src.exists():
                missing.append({"name": m.get("name"), "path": str(src)})
                continue
            if m.get("sha256") and src.is_file():
                actual = sha256_file(src)
                if actual != m["sha256"]:
                    changed.append({"name": m.get("name"), "path": str(src),
                                    "expected": m["sha256"], "actual": actual})
                    continue
            ok.append({"name": m.get("name"), "path": str(src)})
        return {"ok": ok, "missing": missing, "changed": changed,
                "all_ok": not missing and not changed}

    def drop_imports_index(self) -> dict:
        """Reset drops pointer manifests only; snapshot payloads stay (R63)."""
        dropped = 0
        if self.imports_dir.exists():
            if self.imports_index.exists():
                self.imports_index.unlink()
                dropped += 1
            for d in sorted(self.imports_dir.iterdir()):
                if d.is_dir():
                    m = d / "manifest.json"
                    if m.exists():
                        m.unlink()
                        dropped += 1
        return {"manifests": dropped}

    # ---- crash recovery / orphan reclamation (R49.3) ------------------
    def _proc_start_ticks(self, pid: int) -> int | None:
        return process_start_token(pid)

    def _process_alive(self, lock: dict) -> bool:
        pid = lock.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            return False
        if pid == os.getpid():
            return True
        if not process_exists(pid):
            return False
        ticks = lock.get("proc_start_ticks")
        if ticks is not None:
            actual = self._proc_start_ticks(pid)
            if actual is not None and int(actual) != int(ticks):
                return False
        return True

    def write_lock(self, flow_id: str, *, pid: int | None = None, extra: dict | None = None) -> dict:
        flow_id = self._safe_name(flow_id)
        d = self.root / "runs" / "flows" / flow_id
        d.mkdir(parents=True, exist_ok=True)
        pid = int(pid or os.getpid())
        pgid = process_group(pid)
        lock = {"schema": "asa.lock/v1", "flow_id": flow_id, "pid": pid, "pgid": pgid,
                "host": socket.gethostname(), "started_at": _now(),
                "heartbeat_at": _now(),
                "proc_start_ticks": self._proc_start_ticks(pid)}
        if extra:
            lock.update(extra)
        atomic_write_text(d / "lock.json", json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
        return lock

    def heartbeat(self, flow_id: str) -> dict | None:
        for d in self.flow_dirs(flow_id):
            p = d / "lock.json"
            if p.exists():
                lock = load_json(p, {}) or {}
                lock["heartbeat_at"] = _now()
                atomic_write_text(p, json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
                return lock
        return None

    def release_lock(self, flow_id: str) -> list[str]:
        removed = []
        for d in self.flow_dirs(flow_id):
            p = d / "lock.json"
            if p.exists():
                p.unlink()
                removed.append(str(p))
        return removed

    def recover(self, *, delete_orphans: bool = False) -> dict:
        """Startup recovery: drop stale tmp files, reclaim dead locks, mark interrupted."""
        summary = {"removed_tmp": [], "interrupted": [], "released_locks": [],
                   "orphan_dirs": [], "reclaimed": []}
        if not self.root.exists():
            return summary
        for p in sorted(self.root.rglob("*.tmp")):
            try:
                if p.is_dir():
                    shutil.rmtree(p)
                    summary["removed_tmp"].append(str(p))
                elif p.is_file():
                    p.unlink()
                    summary["removed_tmp"].append(str(p))
            except OSError:
                continue
        runs = self.root / "runs"
        lock_paths = sorted(runs.rglob("lock.json")) if runs.exists() else []
        for lock_path in lock_paths:
            lock = load_json(lock_path, {}) or {}
            if self._process_alive(lock):
                continue
            flow_id = lock.get("flow_id") or lock_path.parent.name
            flow_path = lock_path.parent / "flow.json"
            if flow_path.exists():
                data = load_json(flow_path, {}) or {}
                if data.get("phase") not in TERMINAL_PHASES:
                    data["phase"] = "interrupted"
                    data["interrupted_at"] = _now()
                    data.setdefault("events", []).append({
                        "ts": _now(), "kind": "interrupted",
                        "reason": "startup recovery: lock owner is gone",
                        "pid": lock.get("pid")})
                    self._save_flow(flow_path, data)
                    summary["interrupted"].append(flow_id)
            else:
                summary["orphan_dirs"].append(str(lock_path.parent))
            try:
                lock_path.unlink()
                summary["released_locks"].append(str(lock_path))
            except OSError:
                pass
        flows_dir = self.root / "runs" / "flows"
        if flows_dir.exists():
            for d in sorted(flows_dir.iterdir()):
                if d.is_dir() and not (d / "flow.json").exists():
                    if str(d) not in summary["orphan_dirs"]:
                        summary["orphan_dirs"].append(str(d))
                    if delete_orphans:
                        r = self._delete(d, category="runs")
                        summary["reclaimed"].append(r["path"])
        summary["orphan_dirs"] = sorted(set(summary["orphan_dirs"]))
        return summary

    # ---- report --------------------------------------------------------
    def report(self) -> dict:
        u = self.usage()
        u["imports"] = {"count": len(self.list_imports())}
        u["history"] = {"archives": len(list(self.history_dir.glob("*.zip"))) if self.history_dir.exists() else 0,
                        "resets": len(self.resets())}
        u["locks"] = [str(p) for p in (self.root / "runs").rglob("lock.json")] if (self.root / "runs").exists() else []
        return u
