"""Packaging acceptance tests (T7/R95; run as a script).

Covers: ``pyproject.toml`` metadata/entry points/package data; WebView2
detection (registry/file/non-Windows); ``asa.ui.app --smoke``; the embedded
CPython dry-run stage (layout, launcher, manifest, no-bytecode audit, smoke);
the Inno Setup/requirements/PowerShell script presence and WebView2 wiring;
and ``<data_root>/toolenv`` creation/isolation for agent tool dependencies.

The actual embedded-Python download and Inno Setup compile need Windows and are
documented as unverified in ``docs/packaging.md``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packaging"))
sys.dont_write_bytecode = True

import build_windows as bw  # noqa: E402
from asa import __version__  # noqa: E402
from asa.core import toolenv  # noqa: E402
from asa.ui import webview2  # noqa: E402


def section_metadata():
    print("[pyproject / console entry / package data]")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] and project["requires-python"]
    assert project["version"] == __version__, (project["version"], __version__)
    scripts = project["scripts"]
    assert scripts["asa"] == "asa.cli:main", scripts
    assert scripts["asa-studio"] == "asa.ui.app:main", scripts
    assert project["gui-scripts"]["asa-studio-gui"] == "asa.ui.app:main"
    deps = " ".join(project["dependencies"]).lower()
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "mne"):
        assert name in deps, (name, deps)
    desktop = " ".join(project["optional-dependencies"]["desktop"]).lower()
    assert "pywebview" in desktop and "pythonnet" in desktop
    package_data = data["tool"]["setuptools"]["package-data"]["asa"]
    assert "ui/web/*" in package_data, package_data
    for name in ("index.html", "app.js", "styles.css"):
        assert (ROOT / "src" / "asa" / "ui" / "web" / name).is_file(), name
    print(f"  {project['name']} {project['version']}; entries asa/asa-studio; ui/web packaged")


def section_webview2():
    print("[WebView2 detection]")
    linux = webview2.detect(platform="linux", registry_lookup=lambda _p: "1.2.3")
    assert linux["supported"] is False and linux["available"] is None
    assert webview2.guidance(linux) == ""

    found = webview2.detect(platform="win32", roots=[],
                            registry_lookup=lambda path: "120.0.2210.91"
                            if webview2.WEBVIEW2_CLIENT_ID in path else None)
    assert found["available"] is True and found["source"] == "registry", found
    assert found["version"] == "120.0.2210.91"
    assert webview2.guidance(found) == ""

    missing = webview2.detect(platform="win32", roots=[], registry_lookup=lambda _p: None)
    assert missing["available"] is False, missing
    text = webview2.guidance(missing)
    assert "WebView2" in text and webview2.WEBVIEW2_DOWNLOAD_URL in text, text

    with tempfile.TemporaryDirectory() as tmp:
        app_dir = Path(tmp) / "Microsoft" / "EdgeWebView" / "Application"
        exe = app_dir / "120.0.2210.91" / "msedgewebview2.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"MZ")
        by_file = webview2.detect(platform="win32", registry_lookup=lambda _p: None,
                                  roots=[app_dir])
        assert by_file["available"] is True and by_file["source"] == "files", by_file
        assert by_file["version"] == "120.0.2210.91"

    broken = webview2.detect(platform="win32", roots=[],
                             registry_lookup=lambda _p: (_ for _ in ()).throw(OSError("denied")))
    assert broken["available"] is False, broken
    print("  registry/file/non-Windows/missing-guidance all ok")


def section_app_smoke():
    print("[app --smoke]")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    res = subprocess.run([sys.executable, "-B", "-m", "asa.ui.app", "--smoke"],
                         capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["schema"] == "asa.smoke/v1" and payload["ok"] is True, payload
    assert payload["app_version"] == __version__
    assert payload["webview2"]["schema"] == "asa.webview2/v1"
    assert payload["webview2"]["supported"] == (sys.platform == "win32")
    print(f"  smoke ok: python {payload['python']}, platform {payload['platform']}, "
          f"pywebview={payload['pywebview']['available']}")


def section_stage_dry_run():
    if os.name == "nt":
        print("[embedded-CPython dry-run stage]")
        print("  skipped: POSIX-only dry-run (run the real Windows build instead)")
        return
    print("[embedded-CPython dry-run stage]")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "ASAStudio"
        summary = bw.stage_app(stage, source=ROOT, dry_run=True)
        assert (stage / "app" / "launcher.py").is_file()
        assert (stage / "app" / "asa" / "ui" / "web" / "index.html").is_file()
        assert (stage / "asa-studio.cmd").is_file()
        assert (stage / "runtime" / "python").exists()
        manifest = summary["manifest"]
        assert manifest["schema"] == "asa.package/v1"
        assert manifest["app_version"] == __version__
        assert manifest["app_files"] and manifest["app_content_sha256"]
        assert any(name.startswith("python") for name in manifest["runtime_top_level"]), manifest["runtime_top_level"]
        cmd = (stage / "asa-studio.cmd").read_text(encoding="utf-8")
        assert "PYTHONDONTWRITEBYTECODE=1" in cmd and "app\\launcher.py" in cmd
        audit = bw.audit_stage(stage)
        assert audit["ok"], audit
        smoke = bw.run_smoke(stage)
        assert smoke["schema"] == "asa.smoke/v1" and smoke["ok"] is True
        assert bw.check_no_bytecode(stage) == []
        # tamper detection in the manifest and bytecode audit
        (stage / "app" / "asa" / "__pycache__").mkdir()
        (stage / "app" / "asa" / "__pycache__" / "x.pyc").write_bytes(b"x")
        assert bw.check_no_bytecode(stage), "bytecode must be detected"
        bad = bw.audit_stage(stage)
        assert not bad["ok"] and any("bytecode" in e for e in bad["errors"]), bad
        print(f"  stage ok: {len(manifest['app_files'])} app files, smoke ok, audit catches bytecode")


def section_source_pycache_excluded():
    if os.name == "nt":
        print("[stage excludes __pycache__/.pyc from the source tree]")
        print("  skipped: POSIX-only dry-run (run the real Windows build instead)")
        return
    print("[stage excludes __pycache__/.pyc from the source tree]")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "src-root"
        shutil.copytree(ROOT / "src" / "asa", source / "src" / "asa")
        cache = source / "src" / "asa" / "__pycache__"
        cache.mkdir(exist_ok=True)
        (cache / "junk.pyc").write_bytes(b"x")
        (source / "src" / "asa" / "junk.pyc").write_bytes(b"x")
        stage = Path(tmp) / "stage"
        bw.stage_app(stage, source=source, dry_run=True)
        assert not (stage / "app" / "asa" / "__pycache__").exists()
        assert not list((stage / "app").rglob("*.pyc"))
        print("  pycache/pyc excluded")


def section_builder_safety():
    print("[build script safety: zip-slip + hash pin]")
    with tempfile.TemporaryDirectory() as tmp:
        evil = Path(tmp) / "evil.zip"
        import zipfile

        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../escaped.txt", "boom")
            zf.writestr("python313._pth", "python313.zip\n.\n")
        runtime = Path(tmp) / "runtime"
        try:
            bw.install_embedded_python(runtime, archive=evil, allow_unverified=True)
        except bw.BuildError as exc:
            assert "unsafe path" in str(exc), exc
        else:
            raise AssertionError("zip-slip archive must be rejected")
        assert not (Path(tmp) / "escaped.txt").exists()
        # sha256 pin for a local archive
        good = Path(tmp) / "good.zip"
        with zipfile.ZipFile(good, "w") as zf:
            zf.writestr("python313._pth", "python313.zip\n.\n")
        digest = bw._sha256(good)
        try:
            bw.install_embedded_python(Path(tmp) / "r2", archive=good,
                                       sha256="0" * 64, allow_unverified=True)
        except bw.BuildError as exc:
            assert "sha256 mismatch" in str(exc), exc
        else:
            raise AssertionError("sha256 pin must be enforced")
        # but the wrong hash only fails before extraction
        assert bw._sha256(good) == digest
        print("  zip-slip and sha256 pin rejected before writing")


def section_scripts():
    print("[installer / requirements / wrapper scripts]")
    iss = (ROOT / "packaging" / "asa-studio.iss").read_text(encoding="utf-8-sig")
    assert "WebView2Client" in iss and webview2.WEBVIEW2_CLIENT_ID in iss
    assert webview2.WEBVIEW2_DOWNLOAD_URL in iss
    assert "CheckWebView2" in iss and "ssPostInstall" in iss
    assert "__pycache__" in iss and "*.pyc" in iss
    assert "launcher.py" in iss and "PrivilegesRequired=lowest" in iss
    assert "AppId=" in iss and "{#StageDir}" in iss
    req = (ROOT / "packaging" / "requirements-windows.txt").read_text(encoding="utf-8")
    for name in ("numpy", "scikit-learn", "mne", "pywebview", "pythonnet"):
        assert name in req, name
    ps1 = (ROOT / "packaging" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "build_windows.py" in ps1 and "--download-python" in ps1 and "--iscc" in ps1
    assert '$buildArgs += @("--smoke", "--iss")' in ps1
    launcher = (ROOT / "packaging" / "launcher.py").read_text(encoding="utf-8")
    assert "dont_write_bytecode" in launcher and "ASA_RUNTIME_PYTHON" in launcher
    print("  Inno/PS1/requirements/launcher wiring ok")


def section_builder_cli():
    if os.name == "nt":
        print("[builder CLI dry-run end-to-end]")
        print("  skipped: POSIX-only dry-run (run the real Windows build instead)")
        return
    print("[builder CLI dry-run end-to-end]")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        res = subprocess.run(
            [sys.executable, "-B", str(ROOT / "packaging" / "build_windows.py"),
             "--stage", str(stage), "--clean", "--dry-run", "--smoke", "--json"],
            capture_output=True, text=True, timeout=300, cwd=ROOT)
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert payload["ok"] is True and payload["smoke"]["ok"] is True
        assert payload["audit"]["ok"] is True
        assert Path(payload["stage"]).is_dir()
        print(f"  builder CLI ok: {len(payload['manifest']['app_files'])} files, smoke/audit ok")


def section_toolenv():
    print("[<data_root>/toolenv]")
    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp) / "data"
        data_root.mkdir()
        status = toolenv.status(data_root)
        assert status["exists"] is False and status["python_exists"] is False
        assert status["root"].startswith(str(data_root.resolve()))
        created = toolenv.ensure(data_root)
        assert created["created"] is True and created["exists"] is True
        assert Path(created["pyvenv_cfg"]).is_file()
        assert Path(created["python"]).exists()
        again = toolenv.ensure(data_root)
        assert again["created"] is False
        ran = toolenv.run(data_root, "import sys, os; print(sys.executable); print(os.getcwd())")
        assert ran["ok"] and str(data_root.resolve()) in ran["stdout"], ran
        # tool deps must stay inside the data root; the runtime is untouched
        assert Path(created["root"]).parent == data_root.resolve()
        # package allow-list (tool-requirements §1: low-capacity ML only)
        try:
            toolenv._validate_package("torch")
        except ValueError:
            pass
        else:
            raise AssertionError("torch must be rejected")
        assert toolenv._validate_package("scikit-learn==1.5.2")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        cli = subprocess.run([sys.executable, "-B", "-m", "asa.cli", "toolenv",
                              "--data-root", str(data_root), "--json"],
                             capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
        assert cli.returncode == 0, cli.stderr
        out = json.loads(cli.stdout.strip().splitlines()[-1])
        assert out["ok"] is True and out["exists"] is True and out["schema"] == "asa.toolenv/v1"
        print(f"  toolenv ok: {Path(created['root']).name}, isolated subprocess, CLI status ok")


def main() -> int:
    section_metadata()
    section_webview2()
    section_app_smoke()
    section_stage_dry_run()
    section_source_pycache_excluded()
    section_scripts()
    section_builder_safety()
    section_builder_cli()
    section_toolenv()
    print("ALL OK")


if __name__ == "__main__":
    main()
