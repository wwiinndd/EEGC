"""Tool pack: declarative + authored tools (R2.3/R32/R65/R72/R79/R80).

Two registration paths share one registry:

* **legacy declarative request** — ``request_new_tool`` writes
  ``<flow>/tools/<name>.json`` (``asa.tool/v1``) so the Supervisor can retry a
  missing preprocessing tool (R2.3/R32);
* **authored package** — ``tools/<tool_id>/`` with
  ``tool.yaml/tool.py/schema.json/test_tool.py/README.md``
  (``docs/tool-requirements.md``, R72).  ``submit()`` runs the Method Auditor
  (max 3 rounds), executes ``test_tool.py`` twice in the sandbox and only
  registers a passing package.  Registration is immutable: re-submitting the
  same package is a no-op, changed content registers a new version and the
  previous version is archived under ``.versions/<tool_id>/<version>/``.

``registry.json`` (``asa.tool_registry/v1``) records ``{id, kind, version,
sha256, entrypoint, path, versions[]}``; ``build_asset`` records the same
``{id, version, sha256, params}`` entries in ``asset.json.method.tools``
(R73).  Per-tool counts/latency are derived from transcripts by
``core.telemetry`` (R79) — the tool pack itself never writes global metrics.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..core.errors import AsaError
from ..core.hashing import sha256_canonical, write_json_atomic
from . import sandbox

#: Tools implemented by ``asa.tools.preprocess`` (no authoring needed).
BUILTIN_PREPROCESSING = ("bandpass", "notch", "resample", "window")

TOOL_SCHEMA = "asa.tool/v1"
TOOL_REGISTRY_SCHEMA = "asa.tool_registry/v1"
REGISTRY_FILE = "registry.json"
REQUIRED_TOOL_FILES = ("tool.yaml", "tool.py", "schema.json", "test_tool.py", "README.md")
ALLOWED_TOOL_KINDS = ("feature", "classifier", "preprocessing", "metric")
DEFAULT_TOOL_VERSION = "1.0.0"

#: Audit rounds (Method Auditor) before a submitted package is rejected.
MAX_AUDIT_ROUNDS = 3

#: Patterns rejected by the Method Auditor (tool-requirements §1/§4).
_FORBIDDEN_PATTERNS = (
    (re.compile(r"^\s*(?:import|from)\s+(socket|ssl|http|urllib|requests|httpx|ftplib|telnetlib)\b", re.M),
     "network module import is not allowed"),
    (re.compile(r"^\s*(?:import|from)\s+(subprocess|multiprocessing|pty)\b", re.M),
     "subprocess/multiprocessing is not allowed"),
    (re.compile(r"^\s*(?:import|from)\s+(torch|tensorflow|jax|keras)\b", re.M),
     "deep-learning frameworks are not allowed"),
    (re.compile(r"\b(?:os\.system|os\.popen|os\.exec\w*|os\.spawn\w*|ctypes)\b"),
     "process/file escape primitives are not allowed"),
    (re.compile(r"\b(?:eval|exec)\s*\("),
     "eval/exec of external content is not allowed"),
    (re.compile(r"\b(?:joblib\.load|pickle\.load|torch\.load|keras\.models\.load_model)\b"),
     "loading pre-trained asset weights is not allowed (R77 cold build)"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _semver(version: str) -> tuple[int, int, int]:
    parts = str(version or DEFAULT_TOOL_VERSION).split(".")
    out = []
    for part in parts[:3]:
        try:
            out.append(int(part))
        except ValueError:
            out.append(0)
    while len(out) < 3:
        out.append(0)
    return tuple(out)  # type: ignore[return-value]


def _bump(version: str) -> str:
    major, minor, patch = _semver(version)
    return f"{major}.{minor}.{patch + 1}"


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:80]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_sha256(root: str | Path) -> str:
    """Content hash over every file in a tool package (names + bytes)."""
    root = Path(root)
    files: dict[str, str] = {}
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                files[path.relative_to(root).as_posix()] = file_sha256(path)
    return sha256_canonical(files)


def _load_yaml(text: str) -> dict:
    try:
        import yaml  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-140", "tool.yaml requires PyYAML", {"reason": "TOOL_YAML"}) from exc
    try:
        obj = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-140", f"invalid tool.yaml: {exc}", {"reason": "TOOL_YAML"}) from exc
    if not isinstance(obj, dict):
        raise AsaError("F-140", "tool.yaml must be a mapping", {"reason": "TOOL_YAML"})
    return obj


def read_tool_package(src: str | Path) -> dict:
    """Read a ``tools/<tool_id>/`` directory into an in-memory package."""
    root = Path(src)
    if root.is_file():
        root = root.parent
    if not root.is_dir():
        raise AsaError("F-140", f"tool package not found: {root}")
    files: dict[str, str] = {}
    for name in REQUIRED_TOOL_FILES:
        path = root / name
        if path.is_file():
            files[name] = path.read_text(encoding="utf-8")
    meta: dict = {}
    if "tool.yaml" in files:
        try:
            meta = _load_yaml(files["tool.yaml"])
        except AsaError:
            meta = {}
    return {
        "id": str(meta.get("id") or root.name),
        "meta": meta,
        "files": files,
        "root": root,
    }


class MethodAuditor:
    """Deterministic Method Auditor for authored tools (R72).

    Checks safety (no network/subprocess/weights), package completeness,
    interface/schema compliance, reproducibility (test twice) and the cold-build
    constraint (no loading existing weights).  It returns structured findings;
    any finding rejects the package.
    """

    def __init__(self, *, timeout: float = 30.0, data_root=None, run_tests: bool = True):
        self.timeout = float(timeout)
        self.data_root = data_root
        self.run_tests = run_tests

    # -- findings ------------------------------------------------
    @staticmethod
    def _finding(fid: str, severity: str, problem: str, fix: str, file: str | None = None) -> dict:
        row = {"id": fid, "severity": severity, "problem": problem, "requiredFix": fix}
        if file:
            row["file"] = file
        return row

    def _check_meta(self, pkg: dict) -> list[dict]:
        findings: list[dict] = []
        meta = pkg.get("meta") or {}
        files = pkg.get("files") or {}
        if not meta:
            findings.append(self._finding("T-001", "blocker",
                                          "tool.yaml missing or not a mapping",
                                          "add tool.yaml with id/version/kind/entrypoint", "tool.yaml"))
        for name in REQUIRED_TOOL_FILES:
            if name not in files:
                findings.append(self._finding("T-002", "blocker",
                                              f"required file missing: {name}",
                                              f"add {name} per docs/tool-requirements.md", name))
        if meta:
            tool_id = str(meta.get("id") or "").strip()
            if not tool_id:
                findings.append(self._finding("T-003", "blocker", "tool.yaml id is required",
                                              "set id: <tool_id>", "tool.yaml"))
            root = pkg.get("root")
            if root is not None and tool_id and Path(root).name != tool_id:
                findings.append(self._finding(
                    "T-004", "high",
                    f"tool id {tool_id!r} does not match directory {Path(root).name!r}",
                    "name the directory exactly like tool.yaml id", "tool.yaml"))
            kind = str(meta.get("kind") or "")
            if kind not in ALLOWED_TOOL_KINDS:
                findings.append(self._finding(
                    "T-005", "blocker", f"unsupported tool kind: {kind!r}",
                    f"use one of {', '.join(ALLOWED_TOOL_KINDS)}", "tool.yaml"))
            if not str(meta.get("version") or "").strip():
                findings.append(self._finding("T-006", "high", "tool.yaml version is required",
                                              "set version: 1.0.0", "tool.yaml"))
            entrypoint = str(meta.get("entrypoint") or "tool.py")
            if entrypoint not in ("tool.py", "./tool.py"):
                findings.append(self._finding("T-007", "high",
                                              f"entrypoint must be tool.py: {entrypoint!r}",
                                              "set entrypoint: tool.py", "tool.yaml"))
            if not meta.get("license"):
                findings.append(self._finding("T-008", "high", "tool.yaml license is required",
                                              "declare license (e.g. MIT/Proprietary)", "tool.yaml"))
            if not meta.get("provenance"):
                findings.append(self._finding("T-009", "high", "tool.yaml provenance is required",
                                              "declare provenance (author/source/created_at)",
                                              "tool.yaml"))
            dependencies = meta.get("dependencies") or []
            if isinstance(dependencies, str):
                dependencies = [dependencies]
            if dependencies:
                allowed = ("numpy", "scipy", "scikit-learn")
                for dep in dependencies:
                    base = re.split(r"[<>=!~ ]", str(dep))[0].lower()
                    if base and base not in allowed:
                        findings.append(self._finding(
                            "T-010", "blocker", f"dependency not allowed: {dep}",
                            f"only {', '.join(allowed)} are allowed", "tool.yaml"))
        return findings

    def _check_schema(self, pkg: dict) -> list[dict]:
        files = pkg.get("files") or {}
        if "schema.json" not in files:
            return []
        try:
            obj = json.loads(files["schema.json"])
        except json.JSONDecodeError as exc:
            return [self._finding("T-011", "blocker", f"invalid schema.json: {exc}",
                                  "fix JSON syntax", "schema.json")]
        if not isinstance(obj, dict):
            return [self._finding("T-012", "blocker", "schema.json must be an object",
                                  "declare input/output JSON Schema", "schema.json")]
        if not any(k in obj for k in ("input", "inputs", "output", "outputs")):
            return [self._finding("T-013", "high", "schema.json declares no input/output",
                                  "add input and output JSON Schema", "schema.json")]
        return []

    def _check_code(self, pkg: dict) -> list[dict]:
        findings: list[dict] = []
        files = pkg.get("files") or {}
        for name in ("tool.py", "test_tool.py"):
            code = files.get(name)
            if not code:
                continue
            for pattern, reason in _FORBIDDEN_PATTERNS:
                match = pattern.search(code)
                if match:
                    findings.append(self._finding(
                        "T-014", "blocker", f"{name}: {reason}: {match.group(0).strip()!r}",
                        "remove the forbidden construct; tools run in the sandbox", name))
        return findings

    def _run_test(self, pkg: dict) -> dict:
        files = pkg.get("files") or {}
        code = files.get("test_tool.py") or ""
        root = pkg.get("root")
        tmp = None
        if root is None:
            tmp = tempfile.TemporaryDirectory()
            root = Path(tmp.name)
            for name, text in files.items():
                (root / name).write_text(text, encoding="utf-8")
        try:
            return sandbox.run_python(code, data_root=self.data_root,
                                      timeout=self.timeout, cwd=root, guard=True)
        finally:
            if tmp is not None:
                tmp.cleanup()

    def _check_tests(self, pkg: dict) -> list[dict]:
        if not self.run_tests or "test_tool.py" not in (pkg.get("files") or {}):
            return []
        findings: list[dict] = []
        try:
            first = self._run_test(pkg)
            second = self._run_test(pkg)
        except AsaError as exc:
            return [self._finding("T-015", "blocker", f"test_tool.py sandbox error: {exc.message}",
                                  "keep test_tool.py fast, deterministic and offline",
                                  "test_tool.py")]
        if not first.get("ok"):
            findings.append(self._finding(
                "T-016", "high",
                f"test_tool.py failed (rc={first.get('returncode')}): "
                f"{(first.get('stderr') or '').strip()[-400:]}",
                "make test_tool.py pass on the fixture data", "test_tool.py"))
        if first.get("ok") and second.get("ok") and first.get("stdout") != second.get("stdout"):
            findings.append(self._finding(
                "T-017", "high", "test_tool.py is not reproducible (stdout differs between runs)",
                "fix the random seed; same input must produce the same output", "test_tool.py"))
        return findings

    def audit(self, pkg: dict) -> dict:
        findings: list[dict] = []
        findings.extend(self._check_meta(pkg))
        findings.extend(self._check_schema(pkg))
        findings.extend(self._check_code(pkg))
        findings.extend(self._check_tests(pkg))
        verdict = "pass" if not findings else "reject"
        return {
            "schema": "asa.tool_audit/v1",
            "verdict": verdict,
            "tool": pkg.get("id"),
            "findings": findings,
        }


class ToolPack:
    def __init__(self, root: str | Path, *, data_root=None,
                 auditor: MethodAuditor | None = None, sandbox_timeout: float = 30.0):
        self.root = Path(root)
        self.data_root = data_root
        self.auditor = auditor or MethodAuditor(timeout=sandbox_timeout, data_root=data_root)
        self.tools: dict[str, dict] = {}
        self.registry: dict[str, dict] = {}
        self._load()

    # -- persistence ---------------------------------------------
    def _registry_path(self) -> Path:
        return self.root / REGISTRY_FILE

    def _load(self) -> None:
        if not self.root.exists():
            return
        registry_path = self._registry_path()
        if registry_path.exists():
            try:
                obj = json.loads(registry_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    self.registry = dict(obj.get("tools") or {})
                    for tool_id, rec in self.registry.items():
                        self.tools[tool_id] = rec
            except Exception:  # noqa: BLE001
                self.registry = {}
        # Scan authored packages even without registry.json (recovery).
        for child in sorted(self.root.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name == "__pycache__":
                continue
            meta_path = child / "tool.yaml"
            if not meta_path.is_file():
                continue
            try:
                meta = _load_yaml(meta_path.read_text(encoding="utf-8"))
            except AsaError:
                continue
            tool_id = str(meta.get("id") or child.name)
            if tool_id in self.tools:
                continue
            rec = {
                "id": tool_id, "name": tool_id,
                "kind": str(meta.get("kind") or "preprocessing"),
                "version": str(meta.get("version") or DEFAULT_TOOL_VERSION),
                "sha256": package_sha256(child),
                "entrypoint": "tool.py", "path": str(child),
                "license": meta.get("license"),
                "provenance": meta.get("provenance"),
                "versions": [{"version": str(meta.get("version") or DEFAULT_TOOL_VERSION),
                              "sha256": package_sha256(child), "path": str(child)}],
            }
            self.tools[tool_id] = rec
            self.registry[tool_id] = rec
        # Legacy declarative specs (R2.3/R32).
        for path in sorted(self.root.glob("*.json")):
            if path.name == REGISTRY_FILE:
                continue
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if obj.get("name") and obj["name"] not in self.tools:
                self.tools[obj["name"]] = obj

    def _save_registry(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self._registry_path(), {
            "schema": TOOL_REGISTRY_SCHEMA,
            "updated_at": _now(),
            "tools": dict(sorted(self.registry.items())),
        })

    # -- queries -------------------------------------------------
    def has(self, name: str) -> bool:
        return name in BUILTIN_PREPROCESSING or name in self.tools

    def list(self) -> list[dict]:
        rows = [{"name": n, "kind": "preprocessing", "builtin": True}
                for n in BUILTIN_PREPROCESSING]
        for name, tool in self.tools.items():
            row = {k: v for k, v in tool.items() if k not in ("files", "meta")}
            row.setdefault("name", name)
            rows.append(row)
        return rows

    def get(self, name: str) -> dict:
        if name in self.tools:
            return self.tools[name]
        if name in BUILTIN_PREPROCESSING:
            return {"name": name, "kind": "preprocessing", "builtin": True}
        raise AsaError("F-140", f"unknown tool: {name}")

    def registry_snapshot(self) -> dict:
        return {"schema": TOOL_REGISTRY_SCHEMA,
                "tools": dict(sorted(self.registry.items()))}

    # -- legacy declarative request ------------------------------
    def request(self, name: str, reason: str = "", spec: dict | None = None,
                created_by: str = "supervisor") -> dict:
        """Create/register a declarative tool; idempotent by name."""
        if not name:
            raise AsaError("F-140", "tool name required")
        if self.has(name):
            return {"status": "exists", "tool": name}
        obj = {
            "schema": TOOL_SCHEMA,
            "name": name,
            "kind": "preprocessing",
            "reason": reason,
            "spec": spec or {},
            "created_by": created_by,
            "created_at": _now(),
        }
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{_safe(name)}.json"
        write_json_atomic(path, obj)
        self.tools[name] = obj
        return {"status": "registered", "tool": name, "path": str(path)}

    # -- authored package submission (R72) -----------------------
    def submit(self, src: str | Path, *, max_rounds: int = MAX_AUDIT_ROUNDS,
               revise=None, auditor: MethodAuditor | None = None,
               data_root=None) -> dict:
        """Audit and register an authored tool package.

        ``revise(package, findings, round_no) -> path|None`` may return a fixed
        package for the next audit round (at most ``max_rounds`` audits).  A
        package is registered only when the Method Auditor passes; otherwise
        ``status="rejected"`` with findings and nothing is registered.
        """
        rounds = max(1, min(int(max_rounds), MAX_AUDIT_ROUNDS))
        if auditor is None and data_root is not None:
            aud = MethodAuditor(timeout=self.auditor.timeout, data_root=data_root)
        else:
            aud = auditor or self.auditor
        current = Path(src)
        last = {"verdict": "reject", "findings": [], "tool": None}
        performed = 0
        for round_no in range(1, rounds + 1):
            pkg = read_tool_package(current)
            last = aud.audit(pkg)
            performed = round_no
            if last.get("verdict") == "pass":
                registered = self._register(current, pkg)
                registered["rounds"] = performed
                registered["audit"] = last
                return registered
            if revise is None:
                break
            try:
                nxt = revise(pkg, last.get("findings") or [], round_no)
            except Exception as exc:  # noqa: BLE001
                last.setdefault("findings", []).append(
                    MethodAuditor._finding("T-018", "blocker",
                                           f"revision failed: {type(exc).__name__}: {exc}",
                                           "fix the revision callback"))
                break
            if nxt is None:
                break
            current = Path(nxt)
        try:
            rejected_id = read_tool_package(current).get("id")
        except AsaError:
            rejected_id = None
        return {
            "status": "rejected",
            "tool": last.get("tool") or rejected_id,
            "rounds": performed,
            "findings": last.get("findings") or [],
            "audit": last,
            "registered": False,
        }

    def _archive(self, tool_id: str, record: dict) -> str:
        current = self.root / _safe(tool_id)
        if not current.exists():
            return ""
        version = str(record.get("version") or DEFAULT_TOOL_VERSION)
        dest = self.root / ".versions" / _safe(tool_id) / version
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(current, dest)
        return str(dest)

    def _register(self, src: Path, pkg: dict) -> dict:
        tool_id = str(pkg.get("meta", {}).get("id") or pkg.get("id") or "").strip()
        if not tool_id:
            raise AsaError("F-140", "tool id required")
        sha = package_sha256(src)
        meta = pkg.get("meta") or {}
        existing = self.registry.get(tool_id)
        if existing:
            if existing.get("sha256") == sha:
                return {"status": "exists", "tool": tool_id,
                        "version": existing.get("version"), "sha256": sha,
                        "path": existing.get("path"), "registered": False}
            archive = self._archive(tool_id, existing)
            version = _bump(max([str(existing.get("version") or DEFAULT_TOOL_VERSION),
                                 str(meta.get("version") or DEFAULT_TOOL_VERSION)],
                                key=_semver))
            versions = [dict(v) for v in (existing.get("versions") or [])]
            if archive and versions:
                versions[-1]["path"] = archive
        else:
            archive = ""
            version = str(meta.get("version") or DEFAULT_TOOL_VERSION)
            versions = []
        dest = self.root / _safe(tool_id)
        if Path(src).resolve() == dest.resolve():
            raise AsaError("F-140",
                           "submit a staging package, not the installed tool directory",
                           {"reason": "TOOL_PACKAGE_IN_PLACE"})
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest)
        record = {
            "id": tool_id, "name": tool_id,
            "kind": str(meta.get("kind") or "preprocessing"),
            "version": version,
            "sha256": sha,
            "entrypoint": str(meta.get("entrypoint") or "tool.py"),
            "path": str(dest),
            "license": meta.get("license"),
            "provenance": meta.get("provenance"),
            "frozen": True,
            "registered_at": _now(),
            "archived_from": archive or None,
            "versions": versions + [{"version": version, "sha256": sha,
                                     "path": str(dest), "registered_at": _now()}],
        }
        if existing:
            record["previous_version"] = existing.get("version")
            record["previous_sha256"] = existing.get("sha256")
        self.tools[tool_id] = record
        self.registry[tool_id] = record
        self._save_registry()
        return {"status": "registered" if not existing else "versioned",
                "tool": tool_id, "version": version, "sha256": sha,
                "path": str(dest), "archive": archive or None,
                "registered": True}

    # -- execution -----------------------------------------------
    def run_tool(self, name: str, args: dict | None = None, *,
                 timeout: float | None = None, data_root=None) -> dict:
        """Execute a registered authored tool in the R72 sandbox.

        ``tool.py`` receives ``ARGS`` (dict) and must print one JSON object on
        stdout; the parsed object is returned under ``result``.
        """
        tool = self.tools.get(name)
        if not tool or not tool.get("path"):
            raise AsaError("F-140", f"unknown authored tool: {name}")
        root = Path(tool["path"])
        code_path = root / "tool.py"
        if not code_path.is_file():
            raise AsaError("F-140", f"tool.py not found for {name}")
        code = f"import json\nARGS = json.loads({json.dumps(json.dumps(args or {}))})\n"
        code += code_path.read_text(encoding="utf-8")
        result = sandbox.run_python(code, data_root=data_root or self.data_root,
                                    timeout=float(timeout or self.auditor.timeout),
                                    cwd=root, guard=True)
        payload = None
        for line in reversed((result.get("stdout") or "").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
        return {**result, "result": payload}
