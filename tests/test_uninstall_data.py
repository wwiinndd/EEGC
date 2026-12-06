"""Uninstall helper acceptance (W6): path resolution, purge, safety guards."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.ui import uninstall_data  # noqa: E402


def test_info_uses_configured_paths():
    with tempfile.TemporaryDirectory() as tmp:
        cfg_dir = Path(tmp) / "cfg" / "asa-studio-v2"
        data = Path(tmp) / "data"
        (data / "assets").mkdir(parents=True)
        cfg_dir.mkdir(parents=True)
        cfg = cfg_dir / "config.json"
        cfg.write_text(json.dumps({"data_root": str(data)}), encoding="utf-8")
        old = os.environ.get("ASA_STUDIO_CONFIG")
        os.environ["ASA_STUDIO_CONFIG"] = str(cfg)
        try:
            out = Path(tmp) / "info.txt"
            assert uninstall_data.main(["--info", str(out)]) == 0
            text = out.read_text(encoding="utf-8")
            values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
            assert values["config_dir"] == str(cfg_dir), values
            assert values["data_root"] == str(data), values
            assert values["config_exists"] == "1" and values["data_exists"] == "1"
        finally:
            if old is None:
                os.environ.pop("ASA_STUDIO_CONFIG", None)
            else:
                os.environ["ASA_STUDIO_CONFIG"] = old
    print("uninstall info ok")


def test_purge_removes_only_requested_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        cfg_dir = Path(tmp) / "config" / "asa-studio-v2"
        data = Path(tmp) / "data"
        keep = Path(tmp) / "keep"
        for d in (cfg_dir, data / "assets", keep):
            d.mkdir(parents=True)
        (cfg_dir / "config.json").write_text("{}", encoding="utf-8")
        result = uninstall_data.purge([cfg_dir, data])
        assert result["ok"] and result["removed"], result
        assert not cfg_dir.exists() and not data.exists()
        assert keep.exists(), "unrelated directories must survive"
        # Missing paths are a no-op, not an error.
        again = uninstall_data.purge([cfg_dir])
        assert again["ok"] and again["skipped"], again
    print("uninstall purge ok")


def test_purge_refuses_system_and_home_roots():
    for path in (Path("C:/"), Path.home(), Path(os.environ.get("WINDIR", "C:/Windows"))):
        result = uninstall_data.purge([path])
        assert result["ok"] is False and result["removed"] == [], (path, result)
    print("uninstall safety guards ok")


def test_default_data_root_matches_app_default():
    old = os.environ.get("ASA_STUDIO_CONFIG")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ASA_STUDIO_CONFIG"] = str(Path(tmp) / "missing" / "config.json")
        try:
            assert uninstall_data.read_config() == {}
            assert uninstall_data.data_root() == Path.home() / "ASAStudio"
        finally:
            if old is None:
                os.environ.pop("ASA_STUDIO_CONFIG", None)
            else:
                os.environ["ASA_STUDIO_CONFIG"] = old
    print("uninstall default data root ok")


def main() -> int:
    test_info_uses_configured_paths()
    test_purge_removes_only_requested_dirs()
    test_purge_refuses_system_and_home_roots()
    test_default_data_root_matches_app_default()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
