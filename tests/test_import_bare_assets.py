"""Bare asset import (asset.json + model, no MANIFEST) and array directories."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asa.core.assetpack import import_asset  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402


def _bare_asset(root: Path, *, tamper: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    model = root / "model.joblib"
    model.write_bytes(b"fake-model-bytes")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    if tamper:
        model.write_bytes(b"tampered")
    raw = {
        "schema_version": "asa.asset/v1",
        "asset_id": "bare-demo",
        "name": "bare-demo",
        "version": "1.0.0",
        "asset_class": "full",
        "fitted": {"model_file": "model.joblib", "model_sha256": sha,
                   "n_features": 3},
        "license": "CC-BY-4.0",
    }
    (root / "asset.json").write_text(json.dumps(raw), encoding="utf-8")
    return root


def test_bare_directory_import_writes_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        src = _bare_asset(Path(tmp) / "bare-demo")
        assets = Path(tmp) / "assets"
        res = import_asset(src, assets)
        assert res["ok"] and res["name"] == "bare-demo", res
        target = Path(res["dir"])
        assert (target / "manifest.json").exists() or (target / "MANIFEST.json").exists()
        manifest = json.loads((target / "MANIFEST.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == "asa.asset-export/v1", manifest
        assert manifest.get("bare_asset") is True, manifest
        paths = {f["path"] for f in manifest["files"]}
        assert {"asset.json", "model.joblib"} <= paths, paths
        raw = json.loads((target / "asset.json").read_text(encoding="utf-8"))
        assert raw["imported_from"]["source"] == str(src.resolve())
        assert raw["license"] == "CC-BY-4.0"
    print("bare asset directory import ok")


def test_bare_zip_with_top_folder():
    with tempfile.TemporaryDirectory() as tmp:
        src = _bare_asset(Path(tmp) / "work" / "bare-demo")
        zip_path = Path(tmp) / "bare-demo.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for f in src.iterdir():
                zf.write(f, f"bare-demo/{f.name}")
        res = import_asset(zip_path, Path(tmp) / "assets")
        assert res["ok"], res
        assert (Path(res["dir"]) / "MANIFEST.json").exists()
    print("bare asset zip import ok")


def test_tampered_bare_model_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        src = _bare_asset(Path(tmp) / "bad", tamper=True)
        try:
            import_asset(src, Path(tmp) / "assets")
        except AsaError as exc:
            assert exc.code == "F-002", exc
            assert exc.detail.get("reason") == "HASH_MISMATCH", exc.detail
            return
        raise AssertionError("tampered model must be rejected")


def test_array_directory_resolution():
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "adftd"
        root.mkdir()
        X = np.zeros((4, 2, 20), dtype="float32")
        for name in ("data", "train", "val"):
            np.savez(root / f"{name}.npz", X=X, labels=np.arange(4) % 2,
                     subjects=np.array(["S1", "S1", "S2", "S2"]), sfreq=200.0,
                     unit_ids=np.arange(4))
        ds = read_dataset(root)
        assert len(ds.units) == 4 and ds.source_format == "array_npz"
        # Multiple npz files without data.npz: actionable F-010.
        other = Path(tmp) / "ambiguous"
        other.mkdir()
        for name in ("a", "b"):
            np.savez(other / f"{name}.npz", X=X)
        try:
            read_dataset(other)
        except AsaError as exc:
            assert exc.code == "F-010"
            assert exc.detail.get("reason") == "AMBIGUOUS_ARRAY_DIR", exc.detail
            return
        raise AssertionError("ambiguous array directory must raise F-010")


def main() -> int:
    test_bare_directory_import_writes_manifest()
    test_bare_zip_with_top_folder()
    test_tampered_bare_model_rejected()
    test_array_directory_resolution()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
