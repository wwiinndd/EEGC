"""Installer data-root helper acceptance (W6 follow-up)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.ui import install_config  # noqa: E402


def test_sets_root_and_preserves_other_settings():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "cfg" / "asa-studio-v2" / "config.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text(json.dumps({"api_key_enc": "SECRET", "model": "deepseek-chat"}),
                       encoding="utf-8")
        target = Path(tmp) / "data dir"
        old = os.environ.get("ASA_STUDIO_CONFIG")
        os.environ["ASA_STUDIO_CONFIG"] = str(cfg)
        try:
            result = install_config.set_data_root(str(target))
            assert result["ok"] and Path(result["data_root"]) == target.resolve()
            data = json.loads(cfg.read_text(encoding="utf-8"))
            assert data["api_key_enc"] == "SECRET", "API key must survive the choice"
            assert data["model"] == "deepseek-chat"
            assert Path(data["data_root"]) == target.resolve()
            assert target.is_dir(), "chosen data root is created"
        finally:
            if old is None:
                os.environ.pop("ASA_STUDIO_CONFIG", None)
            else:
                os.environ["ASA_STUDIO_CONFIG"] = old
    print("install data root ok")


def test_rejects_relative_and_empty_paths():
    for bad in ("", "   ", "relative/path"):
        try:
            install_config.set_data_root(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid data root: {bad!r}")
    print("install data root validation ok")


def test_cli_returns_json():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "config.json"
        old = os.environ.get("ASA_STUDIO_CONFIG")
        os.environ["ASA_STUDIO_CONFIG"] = str(cfg)
        try:
            target = Path(tmp) / "root"
            assert install_config.main(["--data-root", str(target)]) == 0
            assert json.loads(cfg.read_text(encoding="utf-8"))["data_root"] == str(target)
            assert install_config.main([]) == 2
        finally:
            if old is None:
                os.environ.pop("ASA_STUDIO_CONFIG", None)
            else:
                os.environ["ASA_STUDIO_CONFIG"] = old
    print("install data root cli ok")


def main() -> int:
    test_sets_root_and_preserves_other_settings()
    test_rejects_relative_and_empty_paths()
    test_cli_returns_json()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
