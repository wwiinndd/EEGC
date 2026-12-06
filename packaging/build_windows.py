#!/usr/bin/env python3
"""Build the Windows one-dir package: embedded CPython + app + pywebview (R95).

The package is *not* a PyInstaller one-file bundle.  It mirrors the design:
an embeddable CPython distribution (``runtime/``) with all dependencies, the
``asa`` package next to it (``app/``), a launcher, and an Inno Setup installer
that checks the WebView2 runtime.  End users need no Python installation.

Typical Windows build (from ``studio-v2``)::

    py packaging\\build_windows.py --clean --download-python --install-deps --smoke --iss

Linux/CI verification (no downloads, no GUI; validates layout/launcher/audit)::

    python packaging/build_windows.py --dry-run --smoke

Build-time network is only needed for ``--download-python``/``--install-deps``
(and the get-pip bootstrap).  Outputs stay inside ``studio-v2/dist`` plus a
download cache under ``packaging/.cache``; the build never writes to the data
root or the user config.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE_DEFAULT = ROOT / "dist" / "ASAStudio"
CACHE_DIR = HERE / ".cache"
REQUIREMENTS = HERE / "requirements-windows.txt"
INNO_SCRIPT = HERE / "asa-studio.iss"
LAUNCHER = HERE / "launcher.py"
PACKAGE_SCHEMA = "asa.package/v1"

DEFAULT_PYTHON_VERSION = "3.13.5"
PYTHON_URL = "https://www.python.org/ftp/python/{version}/python-{version}-embed-{arch}.zip"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".git"}
IGNORE_SUFFIXES = {".pyc", ".pyo"}

#: Option A slim runtime (2026-12-02): the app never draws figures, but mne
#: pulls matplotlib/Pillow/fontTools in.  Build-only tooling (setuptools/wheel)
#: is not needed at run time either; pip stays because ``asa toolenv`` uses it.
PRUNE_PACKAGES = (
    "matplotlib", "mpl_toolkits", "PIL", "fontTools",
    "contourpy", "kiwisolver", "pyparsing", "cycler",
    "setuptools", "wheel",
)
PRUNE_TEST_DIRS = {"tests", "test"}
#: Import smoke after pruning: these are the runtime wheels the app relies on.
RUNTIME_IMPORTS = ("numpy", "scipy", "sklearn", "mne", "edfio", "joblib", "yaml", "webview")


class BuildError(RuntimeError):
    """A packaging step failed with a user-actionable message."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _clean_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"})
    env.pop("PYTHONPATH", None)
    if extra:
        env.update(extra)
    return env


def _run(cmd, *, timeout=3600, cwd=None, env=None) -> subprocess.CompletedProcess:
    printable = " ".join(str(c) for c in cmd)
    print(f"  $ {printable}")
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                         timeout=timeout, cwd=str(cwd) if cwd else None,
                         env=env or _clean_env())
    if (res.stdout or "").strip():
        print("    " + res.stdout.strip().replace("\n", "\n    ")[:4000])
    if (res.stderr or "").strip():
        print("    [stderr] " + res.stderr.strip().replace("\n", "\n    ")[:4000])
    return res


def _copy_app(source: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def ignore(_dir, names):
        return [n for n in names if n in IGNORE_NAMES or Path(n).suffix in IGNORE_SUFFIXES]

    shutil.copytree(source, dest, ignore=ignore)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# embedded CPython
# ---------------------------------------------------------------------------
def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  cache hit: {dest}")
        return dest
    print(f"  download {url}")
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(dest)
    return dest


def install_embedded_python(runtime: Path, *, version: str = DEFAULT_PYTHON_VERSION,
                            arch: str = "amd64", archive: Path | None = None,
                            sha256: str | None = None,
                            allow_unverified: bool = False) -> dict:
    """Extract the embeddable CPython into ``runtime`` and enable site-packages."""
    runtime = Path(runtime)
    if runtime.exists():
        shutil.rmtree(runtime)
    runtime.mkdir(parents=True)
    if archive is None:
        url = PYTHON_URL.format(version=version, arch=arch)
        archive = download(url, CACHE_DIR / Path(url).name)
        if sha256 is None:
            sha256 = os.environ.get("ASA_PYTHON_SHA256")
        actual = _sha256(archive)
        if sha256 and actual.lower() != sha256.lower():
            raise BuildError(f"Python archive sha256 mismatch: expected {sha256}, got {actual}")
        if not sha256 and not allow_unverified:
            raise BuildError(
                f"refusing unverified download ({archive.name}).\n"
                f"  computed sha256: {actual}\n"
                "  pin it with --python-sha256 <hex> (or set ASA_PYTHON_SHA256), "
                "or pass --allow-unverified for an internal build.")
    else:
        archive = Path(archive)
        if not archive.exists():
            raise BuildError(f"python archive not found: {archive}")
        actual = _sha256(archive)
        if sha256 and actual.lower() != sha256.lower():
            raise BuildError(f"Python archive sha256 mismatch: expected {sha256}, got {actual}")

    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            target = (runtime / member).resolve()
            if not str(target).startswith(str(runtime.resolve()) + os.sep) and target != runtime.resolve():
                raise BuildError(f"unsafe path in python archive: {member}")
        zf.extractall(runtime)

    pth_files = sorted(runtime.glob("python*._pth"))
    if not pth_files:
        raise BuildError(f"no python*._pth in embeddable archive ({runtime})")
    pth = pth_files[0]
    lines = [ln.strip() for ln in pth.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = [ln for ln in lines if ln.lower() not in ("import site", "lib\\site-packages",
                                                     "lib/site-packages", "..\\app", "../app")]
    additions = ["Lib\\site-packages", "..\\app", "import site"]
    _write_text(pth, "\n".join(keep + additions) + "\n")

    exe = runtime / "python.exe"
    if not exe.exists():
        raise BuildError(f"python.exe missing after extraction: {runtime}")
    version_res = _run([exe, "-B", "-c", "import sys; print(sys.version.split()[0])"], timeout=120)
    if version_res.returncode != 0:
        raise BuildError("embedded python cannot run on this machine (run the build on Windows)")
    return {
        "runtime": str(runtime),
        "python": str(exe),
        "version": version_res.stdout.strip(),
        "pth": str(pth),
        "archive_sha256": _sha256(archive),
        "archive": str(archive),
    }


def _tree_bytes(path: Path) -> int:
    total = 0
    for f in Path(path).rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total


def prune_runtime(runtime: Path) -> dict:
    """Slim the installed runtime (option A): no plotting, tests, stubs, build tools.

    Safe for the app's actual features (EDF/SET reading, preprocessing, cold
    build/apply, WebView2 UI); verified by an import smoke right afterwards.
    """
    site = Path(runtime) / "Lib" / "site-packages"
    removed_packages: list[str] = []
    freed = 0
    for name in PRUNE_PACKAGES:
        path = site / name
        if path.exists():
            freed += _tree_bytes(path)
            shutil.rmtree(path, ignore_errors=True)
            removed_packages.append(name)
    removed_tests = 0
    for test_dir in sorted((d for d in site.rglob("*")
                            if d.is_dir() and d.name in PRUNE_TEST_DIRS),
                           key=lambda p: len(p.parts), reverse=True):
        if not test_dir.exists():
            continue
        freed += _tree_bytes(test_dir)
        shutil.rmtree(test_dir, ignore_errors=True)
        removed_tests += 1
    # Keep *.pyi: packages using lazy_loader (mne) read ``__init__.pyi`` at
    # import time, so stubs are runtime data, not just typing metadata.
    return {"removed_packages": removed_packages, "removed_tests": removed_tests,
            "removed_pyi": 0, "freed_mb": round(freed / 1024 / 1024, 1)}


def verify_runtime_imports(runtime: Path) -> str:
    """Fail the build if pruning removed something the runtime actually needs."""
    code = "import " + ", ".join(RUNTIME_IMPORTS) + "; print('runtime imports ok')"
    res = _run([Path(runtime) / "python.exe", "-B", "-c", code], timeout=300)
    if res.returncode != 0:
        raise BuildError(
            "pruned runtime cannot import its runtime wheels; "
            f"adjust PRUNE_PACKAGES: {(res.stderr or res.stdout).strip()[:800]}")
    return res.stdout.strip()


def install_dependencies(runtime: Path, *, requirements: Path = REQUIREMENTS,
                         get_pip: Path | None = None, timeout: int = 3600) -> dict:
    """Bootstrap pip (embeddable lacks ensurepip) and install runtime deps."""
    runtime = Path(runtime)
    py = runtime / "python.exe"
    if not py.exists():
        raise BuildError(f"no embedded python at {py}")
    probe = _run([py, "-B", "-m", "pip", "--version"], timeout=120)
    bootstrapped = False
    if probe.returncode != 0:
        get_pip = Path(get_pip) if get_pip else download(GET_PIP_URL, CACHE_DIR / "get-pip.py")
        res = _run([py, "-B", str(get_pip), "--no-warn-script-location"], timeout=timeout)
        if res.returncode != 0:
            raise BuildError("get-pip bootstrap failed; see output above")
        bootstrapped = True
    # The embeddable distribution ships neither ensurepip nor setuptools; pip's
    # build isolation for source distributions (e.g. proxy_tools) needs a
    # working ``setuptools.build_meta`` backend inside the runtime too.
    res = _run([py, "-B", "-m", "pip", "install", "--no-warn-script-location",
                "--disable-pip-version-check", "--no-compile",
                "setuptools", "wheel"], timeout=timeout)
    if res.returncode != 0:
        raise BuildError("pip install setuptools/wheel failed; see output above")
    req = Path(requirements)
    if not req.exists():
        raise BuildError(f"requirements file not found: {req}")
    res = _run([py, "-B", "-m", "pip", "install", "--no-warn-script-location",
                "--disable-pip-version-check", "--no-compile", "-r", str(req)], timeout=timeout)
    if res.returncode != 0:
        raise BuildError("pip install failed; see output above")
    freeze = _run([py, "-B", "-m", "pip", "freeze"], timeout=300)
    # Option A slim runtime: drop plotting/tests/stubs/build-only tools, then
    # verify the remaining wheels still import (EDF read + filters + sklearn).
    prune = prune_runtime(runtime)
    verify = verify_runtime_imports(runtime)
    # get-pip/--no-compile still leaves pip's own bytecode behind; the smoke
    # step asserts that *it* writes no bytecode into the install, so strip the
    # build-time cache first.
    for cache in runtime.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    return {
        "bootstrapped_pip": bootstrapped,
        "requirements": str(req),
        "packages": [ln for ln in freeze.stdout.splitlines() if ln.strip()],
        "pruned": prune,
        "verify": verify,
    }


def stage_fake_runtime(runtime: Path) -> dict:
    """Dry-run runtime: a POSIX wrapper around the host interpreter.

    A symlink/copy would make CPython treat ``runtime/`` as the prefix and drop
    the venv's site-packages; a wrapper keeps the host prefix intact.
    """
    runtime = Path(runtime)
    if runtime.exists():
        shutil.rmtree(runtime)
    runtime.mkdir(parents=True)
    if os.name == "nt":
        raise BuildError(
            "dry-run is only supported on POSIX (use --download-python on Windows); "
            "the layout can still be inspected with a pre-staged runtime")
    py = runtime / "python"
    _write_text(py, f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    _write_text(runtime / ".dry-run", "dry-run runtime: host interpreter wrapper, no embedded CPython\n")
    return {"runtime": str(runtime), "python": str(py), "version": sys.version.split()[0],
            "dry_run": True}


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------
def _write_cmd(stage: Path, version: str) -> Path:
    path = stage / "asa-studio.cmd"
    text = (
        "@echo off\r\n"
        "setlocal\r\n"
        "set \"ASA_HOME=%~dp0\"\r\n"
        "set \"PYTHONDONTWRITEBYTECODE=1\"\r\n"
        "set \"PYTHONNOUSERSITE=1\"\r\n"
        "set \"PYTHONUTF8=1\"\r\n"
        "set \"ASA_RUNTIME_PYTHON=%ASA_HOME%runtime\\python.exe\"\r\n"
        "set \"ASA_VERSION=" + version + "\"\r\n"
        "\"%ASA_HOME%runtime\\python.exe\" -B \"%ASA_HOME%app\\launcher.py\" %*\r\n"
    )
    _write_text(path, text)
    return path


def _scan_files(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        rows.append({"path": rel, "size": path.stat().st_size, "sha256": _sha256(path)})
    return rows


def write_manifest(stage: Path, *, version: str, python_info: dict | None,
                   app_version: str) -> dict:
    files = _scan_files(stage / "app")
    manifest = {
        "schema": PACKAGE_SCHEMA,
        "app_version": app_version,
        "stage_version": version,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "platform": sys.platform,
        "python": python_info or {},
        "entry": "app/launcher.py",
        "console_entry": "asa-studio.cmd",
        "app_files": files,
        "app_content_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "runtime_top_level": sorted(p.name for p in (stage / "runtime").iterdir())
        if (stage / "runtime").exists() else [],
        "notes": "embedded CPython one-dir + ASA app; WebView2 runtime is checked by the installer",
    }
    _write_text(stage / "version.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def stage_app(stage: Path, *, source: Path = ROOT, version: str = "0.1.0",
              python_info: dict | None = None, dry_run: bool = False) -> dict:
    """Create the installable one-dir layout under ``stage``."""
    stage = Path(stage)
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / "app").exists():
        shutil.rmtree(stage / "app")
    (stage / "app").mkdir(parents=True)
    _copy_app(Path(source) / "src" / "asa", stage / "app" / "asa")
    shutil.copyfile(LAUNCHER, stage / "app" / "launcher.py")
    _write_text(stage / "app" / "PYTHONPATH.README.txt",
                "The embedded runtime's ._pth adds '..\\app' and 'Lib\\site-packages'.\n"
                "Do not write __pycache__ or logs here; user data lives in the data root (R49/R95).\n")
    if dry_run:
        python_info = python_info or stage_fake_runtime(stage / "runtime")
    if not (stage / "runtime").exists():
        raise BuildError("runtime missing: pass --dry-run, --python-archive, or --download-python")
    _write_cmd(stage, version)
    app_version = _read_app_version(Path(source))
    manifest = write_manifest(stage, version=version, python_info=python_info,
                              app_version=app_version)
    return {"stage": str(stage), "manifest": manifest, "python": python_info}


def _read_app_version(source: Path) -> str:
    init = Path(source) / "src" / "asa" / "__init__.py"
    for line in init.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split("=", 1)[1].strip().strip("\"'")
    return "0.0.0"


def check_no_bytecode(stage: Path) -> list[str]:
    """Return violations: caches/bytecode inside the installation (R49/R86)."""
    bad = []
    for path in Path(stage).rglob("*"):
        if path.name in ("__pycache__", ".pytest_cache"):
            bad.append(path.relative_to(stage).as_posix())
        elif path.is_file() and path.suffix in (".pyc", ".pyo"):
            bad.append(path.relative_to(stage).as_posix())
    return sorted(bad)


def audit_stage(stage: Path) -> dict:
    """Self-check the staged package; returns ``{ok, errors, checks}``."""
    stage = Path(stage)
    errors: list[str] = []
    checks: dict = {}

    def need(rel: str, kind="file"):
        path = stage / rel
        ok = path.exists() if kind == "any" else (path.is_file() if kind == "file" else path.is_dir())
        checks[rel] = ok
        if not ok:
            errors.append(f"missing {kind}: {rel}")

    need("app/launcher.py")
    need("app/asa/__init__.py")
    need("app/asa/ui/web/index.html")
    need("app/asa/ui/web/app.js")
    need("runtime", "dir")
    need("version.json")
    need("asa-studio.cmd")
    checks["runtime_python"] = any((stage / "runtime" / name).exists()
                                   for name in ("python.exe", "python"))
    if not checks["runtime_python"]:
        errors.append("runtime has no python interpreter (python.exe/python)")
    bad = check_no_bytecode(stage)
    checks["no_bytecode"] = not bad
    if bad:
        errors.append(f"bytecode/cache files inside the install: {bad[:5]}")
    checks["launcher_no_bytecode"] = "dont_write_bytecode" in (stage / "app" / "launcher.py").read_text(
        encoding="utf-8") if (stage / "app" / "launcher.py").exists() else False
    if not checks["launcher_no_bytecode"]:
        errors.append("launcher does not disable bytecode writes")
    manifest_path = stage / "version.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"version.json is not valid JSON: {exc}")
            manifest = {}
        checks["manifest_schema"] = manifest.get("schema") == PACKAGE_SCHEMA
        if not checks["manifest_schema"]:
            errors.append("version.json has an unexpected schema")
        mismatched = []
        for entry in manifest.get("app_files", []):
            path = stage / "app" / entry["path"]
            if not path.exists() or _sha256(path) != entry.get("sha256"):
                mismatched.append(entry.get("path"))
        checks["manifest_hashes"] = not mismatched
        if mismatched:
            errors.append(f"manifest hash mismatch: {mismatched[:5]}")
    checks["inno_script"] = INNO_SCRIPT.exists()
    if not checks["inno_script"]:
        errors.append("packaging/asa-studio.iss is missing")
    checks["requirements"] = REQUIREMENTS.exists()
    if not checks["requirements"]:
        errors.append("packaging/requirements-windows.txt is missing")
    return {"ok": not errors, "errors": errors, "checks": checks}


def run_smoke(stage: Path, *, timeout: int = 120) -> dict:
    """Run ``launcher.py --smoke`` with the staged runtime (no GUI, no network)."""
    stage = Path(stage)
    candidates = [stage / "runtime" / "python.exe", stage / "runtime" / "python"]
    python = next((p for p in candidates if p.exists()), None)
    if python is None:
        raise BuildError(f"no staged interpreter under {stage / 'runtime'} (dry-run creates one on POSIX)")
    app_dir = stage / "app"
    res = _run([python, "-B", str(app_dir / "launcher.py"), "--smoke"],
               timeout=timeout, cwd=app_dir,
               env=_clean_env({"ASA_RUNTIME_PYTHON": str(python)}))
    if res.returncode != 0:
        raise BuildError(f"smoke failed (exit {res.returncode}); see output above")
    payload = None
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if not payload or payload.get("schema") != "asa.smoke/v1" or not payload.get("ok"):
        raise BuildError(f"smoke did not return asa.smoke/v1 ok payload: {payload!r}")
    bad = check_no_bytecode(stage)
    if bad:
        raise BuildError(f"smoke wrote bytecode inside the install: {bad[:5]}")
    return payload


# ---------------------------------------------------------------------------
# installer
# ---------------------------------------------------------------------------
def find_iscc(explicit: str | None = None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    names = ["ISCC.exe"]
    roots = [os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
             # Inno Setup's per-user install (winget --scope user / "install for
             # me only") lands under LOCALAPPDATA, not Program Files.
             str(Path(os.environ.get("LOCALAPPDATA") or "") / "Programs")
             if os.environ.get("LOCALAPPDATA") else None]
    for root in roots:
        if root:
            base = Path(root) / "Inno Setup 6"
            for name in names:
                if (base / name).exists():
                    return base / name
    found = shutil.which("ISCC")
    return Path(found) if found else None


def build_installer(stage: Path, *, iscc: str | None = None,
                    output_dir: Path | None = None) -> dict:
    exe = find_iscc(iscc)
    if exe is None:
        raise BuildError(
            "ISCC.exe (Inno Setup 6) not found. Install it from "
            "https://jrsoftware.org/isinfo.php or pass --iscc <path>. "
            "The stage is complete; only the .exe installer is missing.")
    out = Path(output_dir or (ROOT / "dist"))
    out.mkdir(parents=True, exist_ok=True)
    res = _run([exe, f"/DStageDir={Path(stage).resolve()}",
                f"/DOutputDir={out.resolve()}", str(INNO_SCRIPT)], timeout=1800)
    if res.returncode != 0:
        raise BuildError("Inno Setup failed; see output above")
    installers = sorted(out.glob("*.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {"iscc": str(exe), "installer": str(installers[0]) if installers else None}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build the ASA Studio Windows one-dir package (R95)")
    p.add_argument("--stage", default=str(STAGE_DEFAULT), help="output stage directory")
    p.add_argument("--source", default=str(ROOT), help="studio-v2 source root")
    p.add_argument("--clean", action="store_true", help="remove the stage first")
    p.add_argument("--dry-run", action="store_true",
                   help="use the host interpreter as runtime (layout/smoke verification)")
    p.add_argument("--download-python", action="store_true", help="download the embeddable CPython zip")
    p.add_argument("--python-archive", default=None, help="offline python-<ver>-embed-amd64.zip")
    p.add_argument("--python-version", default=DEFAULT_PYTHON_VERSION)
    p.add_argument("--python-arch", default="amd64", choices=["amd64", "win32", "arm64"])
    p.add_argument("--python-sha256", default=None)
    p.add_argument("--allow-unverified", action="store_true")
    p.add_argument("--install-deps", action="store_true", help="bootstrap pip + install requirements")
    p.add_argument("--get-pip", default=None, help="offline get-pip.py path")
    p.add_argument("--smoke", action="store_true", help="run app/launcher.py --smoke")
    p.add_argument("--iss", action="store_true", help="verify the Inno Setup script")
    p.add_argument("--iscc", nargs="?", const="", default=None,
                   help="build the installer with ISCC.exe (bare flag auto-detects it)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--json", action="store_true", help="print the summary as one JSON line")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    stage = Path(args.stage).expanduser()
    source = Path(args.source).expanduser()
    try:
        if args.clean and stage.exists():
            shutil.rmtree(stage)
        python_info = None
        if args.download_python or args.python_archive:
            if args.dry_run:
                raise BuildError("--dry-run conflicts with --download-python/--python-archive")
            if os.name != "nt":
                raise BuildError(
                    "embedding CPython and installing Windows wheels must run on Windows; "
                    "use --dry-run for cross-platform layout verification")
            python_info = install_embedded_python(
                stage / "runtime", version=args.python_version, arch=args.python_arch,
                archive=Path(args.python_archive) if args.python_archive else None,
                sha256=args.python_sha256, allow_unverified=args.allow_unverified)
        dependencies = None
        if args.install_deps:
            if args.dry_run:
                raise BuildError("--install-deps needs the embedded runtime (remove --dry-run)")
            if not (stage / "runtime").exists():
                raise BuildError("--install-deps needs --download-python/--python-archive first")
            dependencies = install_dependencies(
                stage / "runtime", get_pip=Path(args.get_pip) if args.get_pip else None)
        summary = stage_app(stage, source=source, python_info=python_info,
                            dry_run=args.dry_run, version=_version_from_source(source))
        if dependencies:
            summary["dependencies"] = dependencies
        if args.smoke or args.iss:
            if args.smoke:
                summary["smoke"] = run_smoke(stage)
            summary["audit"] = audit_stage(stage)
            if not summary["audit"]["ok"]:
                raise BuildError("stage audit failed: " + "; ".join(summary["audit"]["errors"]))
        summary["audit"] = audit_stage(stage)
        if not summary["audit"]["ok"]:
            raise BuildError("stage audit failed: " + "; ".join(summary["audit"]["errors"]))
        if args.iss and not INNO_SCRIPT.exists():
            raise BuildError(f"missing installer script: {INNO_SCRIPT}")
        if args.iscc is not None:
            summary["installer"] = build_installer(stage, iscc=args.iscc, output_dir=args.output_dir)
        if args.json:
            print(json.dumps({"ok": True, **summary}, ensure_ascii=False))
        else:
            print("\nBuild summary")
            print(f"  stage: {stage}")
            print(f"  python: {(summary.get('python') or {}).get('version')}")
            print(f"  app files: {len(summary['manifest']['app_files'])}")
            pruned = (summary.get("dependencies") or {}).get("pruned")
            if pruned:
                print(f"  pruned: -{pruned['freed_mb']} MB "
                      f"({len(pruned['removed_packages'])} packages, "
                      f"{pruned['removed_tests']} test dirs)")
            if "smoke" in summary:
                print(f"  smoke: ok ({summary['smoke']['python']}, webview2="
                      f"{summary['smoke']['webview2'].get('available')})")
            if "audit" in summary:
                print(f"  audit: {'ok' if summary['audit']['ok'] else 'FAILED'}")
            if "installer" in summary:
                print(f"  installer: {summary['installer'].get('installer')}")
        return 0
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"UNEXPECTED: {exc}", file=sys.stderr)
        raise


def _version_from_source(source: Path) -> str:
    return _read_app_version(Path(source))


if __name__ == "__main__":
    raise SystemExit(main())
