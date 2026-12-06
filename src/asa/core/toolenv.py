"""Agent tool environment: ``<data_root>/toolenv`` (R95.3).

The application core ships only its own dependencies.  Agent-authored tools
(R72/R79) may need extra packages; they are installed into a dedicated venv
inside the data root and executed in a subprocess, so the bundled runtime and
the app's ``site-packages`` are never modified.

Design notes
------------
* ``toolenv`` lives at ``<data_root>/toolenv`` — inside the data root, the only
  place besides the user config file the app may write (R49.6/R95.3).
* The venv is created with the **bundled** interpreter: packaged Windows builds
  export ``ASA_RUNTIME_PYTHON=<install>/runtime/python.exe`` from the launcher;
  development/test runs fall back to ``sys.executable``.
* The embeddable CPython distribution has no ``ensurepip``; ``ensure()`` first
  tries a pip-enabled venv, then falls back to ``--without-pip`` and installs
  packages through the runtime pip (``pip --python <venv>``) or ``--target``.
* Tools run with ``PYTHONDONTWRITEBYTECODE=1`` / ``PYTHONNOUSERSITE=1`` so they
  do not scatter ``__pycache__`` or reach the user's site-packages.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TOOLENV_DIRNAME = "toolenv"
#: Packages allowed for agent tools (R72/tool-requirements §1).
ALLOWED_TOOL_PACKAGES = ("numpy", "scipy", "scikit-learn")


def _clean_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
    })
    env.pop("PYTHONPATH", None)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def runtime_python(python: str | Path | None = None) -> str:
    """Interpreter used to create the tool venv (bundled runtime preferred)."""
    if python:
        return str(Path(python).expanduser())
    return os.environ.get("ASA_RUNTIME_PYTHON") or sys.executable


def paths(data_root: str | Path) -> dict:
    root = Path(data_root).expanduser().resolve()
    env = root / TOOLENV_DIRNAME
    if os.name == "nt":
        python = env / "Scripts" / "python.exe"
        site = env / "Lib" / "site-packages"
    else:
        python = env / "bin" / "python"
        site = env / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    return {
        "data_root": str(root),
        "root": str(env),
        "python": str(python),
        "site_packages": str(site),
        "pyvenv_cfg": str(env / "pyvenv.cfg"),
    }


def _read_cfg(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                out[key.strip().lower()] = value.strip()
    except OSError:
        pass
    return out


def status(data_root: str | Path) -> dict:
    """Inspect the toolenv without creating or modifying anything."""
    p = paths(data_root)
    cfg = _read_cfg(Path(p["pyvenv_cfg"]))
    exists = Path(p["root"]).is_dir()
    python_exists = Path(p["python"]).exists()
    return {
        "schema": "asa.toolenv/v1",
        "data_root": p["data_root"],
        "root": p["root"],
        "exists": exists,
        "python": p["python"],
        "python_exists": python_exists,
        "site_packages": p["site_packages"],
        "pyvenv_cfg": p["pyvenv_cfg"],
        "version": cfg.get("version"),
        "home": cfg.get("home"),
        "executable": cfg.get("executable"),
        "allowed_packages": list(ALLOWED_TOOL_PACKAGES),
        "note": "tool deps live under the data root; the application runtime is never modified",
    }


def _run(cmd, *, env=None, timeout=600, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=env or _clean_env(),
                          timeout=timeout, cwd=cwd)


def _create_portable_toolenv(runtime_py: str, root: Path, site: Path) -> None:
    """Build a venv-like toolenv when the runtime has no ``venv`` module.

    The Windows *embeddable* CPython distribution ships neither ``ensurepip``
    nor ``venv``.  We therefore assemble a relocatable launcher by hand:

    * copy ``python.exe`` + ``pythonXY.dll`` + the VC runtime next to a
      ``pythonXY._pth`` in ``<toolenv>/Scripts``;
    * point that ``_pth`` at the bundled stdlib zip, the runtime directory
      (extension modules collect there) and ``<toolenv>/Lib/site-packages``;
    * write a ``pyvenv.cfg`` so :func:`status` recognises the environment.

    The app's own ``site-packages`` and the sibling app directory are
    deliberately *not* added, so agent tools cannot import app internals or
    bundled runtime dependencies.
    """
    runtime_dir = Path(runtime_py).resolve().parent
    scripts = root / "Scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    site.mkdir(parents=True, exist_ok=True)
    for pattern in ("python.exe", "python*.dll", "vcruntime*.dll"):
        for src in runtime_dir.glob(pattern):
            (scripts / src.name).write_bytes(src.read_bytes())
    pth_name = f"python{sys.version_info.major}{sys.version_info.minor}._pth"
    for candidate in runtime_dir.glob("python*._pth"):
        pth_name = candidate.name
        break
    zips = [str(zip_path.resolve()) for zip_path in runtime_dir.glob("python*.zip")]
    lines = [str(runtime_dir), *zips, str(site.resolve()), "import site"]
    (scripts / pth_name).write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    version = ""
    try:
        version = _run([str(runtime_py), "-B", "-c",
                        "import sys; print(sys.version.split()[0])"],
                       timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        version = ""
    (root / "pyvenv.cfg").write_text(
        chr(10).join([
            f"home = {runtime_dir}",
            f"executable = {Path(runtime_py).resolve()}",
            "include-system-site-packages = false",
            f"version = {version or '3.13'}",
        ]) + chr(10),
        encoding="utf-8",
    )


def ensure(data_root: str | Path, *, python: str | Path | None = None,
           packages=(), install: bool = False, timeout: int = 600,
           upgrade: bool = False) -> dict:
    """Create ``<data_root>/toolenv`` if needed and optionally install packages.

    ``packages`` is restricted to :data:`ALLOWED_TOOL_PACKAGES` prefixes unless
    ``install=False`` (status-only calls accept arbitrary names for inspection).
    Returns the status dict plus ``created``/``install_log``/``pip`` details.
    """
    p = paths(data_root)
    root = Path(p["root"])
    py = runtime_python(python)
    created = False
    portable = False
    notes: list[str] = []

    if not Path(p["pyvenv_cfg"]).exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        res = _run([py, "-m", "venv", str(root)], timeout=timeout)
        if res.returncode != 0:
            notes.append("venv with pip failed; retrying --without-pip")
            res = _run([py, "-m", "venv", "--without-pip", str(root)], timeout=timeout)
        if res.returncode != 0:
            if os.name != "nt":
                raise RuntimeError(
                    f"cannot create toolenv at {root}: {(res.stderr or res.stdout).strip()[:500]}")
            notes.append("runtime has no venv module; creating portable toolenv")
            _create_portable_toolenv(runtime_python(python), root,
                                     Path(p["site_packages"]))
            portable = True
        created = True

    vp = Path(p["python"])
    install_log: list[str] = []
    pip_kind = None
    if install and packages:
        reqs = [_validate_package(name) for name in packages]
        pip_cmd = [str(vp), "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
        if upgrade:
            pip_cmd.append("--upgrade")
        pip_cmd.extend(reqs)
        if portable:
            res = None
        else:
            res = _run(pip_cmd, timeout=timeout)
        if res is not None and res.returncode == 0:
            pip_kind = "venv"
        else:
            # Embeddable CPython: no ensurepip in the venv.  Use the runtime pip
            # with --python <venv> when available, else install into toolenv
            # site-packages with --target.
            if not portable:
                notes.append("venv pip failed; trying runtime pip --python")
                res = _run([py, "-m", "pip", "install", "--disable-pip-version-check",
                            "--no-input", "--python", str(vp), *reqs], timeout=timeout)
            if not portable and res.returncode == 0:
                pip_kind = "runtime-pip"
            else:
                notes.append("installing into toolenv site-packages with --target")
                site = Path(p["site_packages"])
                site.mkdir(parents=True, exist_ok=True)
                res = _run([py, "-m", "pip", "install", "--disable-pip-version-check",
                            "--no-input", "--target", str(site), *reqs], timeout=timeout)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"pip install failed for {reqs}: {(res.stderr or res.stdout).strip()[:800]}")
                pip_kind = "target"
        install_log = (res.stdout or "").strip().splitlines()[-20:]

    out = status(data_root)
    out.update({
        "created": created,
        "runtime_python": py,
        "pip": pip_kind,
        "install_log": install_log,
        "notes": notes,
    })
    return out


def _validate_package(name: str) -> str:
    text = str(name).strip()
    if not text or any(ch in text for ch in ("\n", "\r", "\t", ";", "|", "&", "`")):
        raise ValueError(f"invalid tool package spec: {name!r}")
    base = text.split("[")[0].split("=")[0].split("<")[0].split(">")[0].split("~")[0].strip().lower()
    if base and not any(base == allowed or base.startswith(allowed + "-")
                        or base.startswith(allowed + "_") for allowed in ALLOWED_TOOL_PACKAGES):
        raise ValueError(
            f"tool package {name!r} is not in the allowed set {ALLOWED_TOOL_PACKAGES} "
            "(tool-requirements §1: low-capacity ML only)")
    return text


def run(data_root: str | Path, code: str, *, args=(), timeout: int = 300,
        env: dict | None = None, check: bool = False) -> dict:
    """Run Python ``code`` with the toolenv interpreter in an isolated subprocess."""
    p = paths(data_root)
    if not Path(p["python"]).exists():
        raise RuntimeError(f"toolenv is not created: {p['root']} (call ensure() first)")
    cmd = [p["python"], "-c", code, *[str(a) for a in args]]
    res = _run(cmd, env=_clean_env({**(env or {}), "ASA_TOOLENV": p["root"]}),
               timeout=timeout, cwd=p["data_root"])
    if check and res.returncode != 0:
        raise RuntimeError(f"tool process failed ({res.returncode}): "
                           f"{(res.stderr or res.stdout).strip()[:800]}")
    return {
        "ok": res.returncode == 0,
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "python": p["python"],
        "toolenv": p["root"],
    }
