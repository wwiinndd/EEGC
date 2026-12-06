"""UI transport/service entry points for knowledge pack export/import (R25/R40).

Run: PYTHONPATH=src ../.venv-analysis/bin/python tests/test_ui_knowledgepack.py

Covers the ``AppService`` wrappers (list/export/import), the shared ``RPC_SPEC``
HTTP route (GET read-only list + POST export/import), round-trip byte equality,
conflict rename/reject, bad/tampered packs, F-080 storage limit and the F-323
write gate.  The core verification semantics live in ``knowledgepack.py`` and
are already covered by ``tests/test_knowledge_pack.py``; this file proves the UI
layer reuses them instead of copying logic.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.basepack import BasePackStore  # noqa: E402
from asa.core.knowledgepack import MANIFEST_NAME, PAYLOAD_DIR  # noqa: E402
from asa.core.overlay import OverlayStore  # noqa: E402
from asa.ui import server as ui_server  # noqa: E402
from asa.ui.rpc import RPC_SPEC  # noqa: E402
from asa.ui.service import AppService  # noqa: E402


def build_packs(knowledge_root: Path) -> None:
    """Seed one base pack (2 entries) and one approved overlay pack."""
    BasePackStore(knowledge_root).publish(
        "demo-base",
        entries=[
            {"id": "E-1", "type": "dataset", "citation": "TUAB corpus",
             "evidence_grade": "【实测】", "license": "CC-BY-4.0"},
            {"id": "R-1", "task_family": "abnormality-binary",
             "statement": "bipolar bandpower separates abnormal EEG",
             "evidence_refs": ["E-1"], "license": "CC-BY-4.0"},
        ],
        title="Demo Base", license="CC-BY-4.0", actor="curator", note="seed",
    )
    overlay = OverlayStore(knowledge_root)
    overlay.add_drafts("demo-overlay", [
        {"id": "X-1", "type": "evidence", "citation": "https://example.org/a",
         "evidence_grade": "【检索·摘要】", "license": "unknown",
         "key_info": {"task": "abnormal EEG"}},
    ], source="external_search", actor="analyst",
        base_pack_id="demo-base", base_version=1)
    overlay.record_verdict("demo-overlay", "X-1", "pass")


def files_equal(src: Path, dst: Path) -> None:
    names_a = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
    names_b = {p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()}
    assert names_a == names_b, sorted(names_a ^ names_b)
    for name in sorted(names_a):
        assert (src / name).read_bytes() == (dst / name).read_bytes(), f"byte mismatch: {name}"


def clone_zip(src: Path, dst: Path, changes: dict[str, bytes | None]) -> Path:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename in changes:
                data = changes[info.filename]
            if data is not None:
                zout.writestr(info, data)
    return dst


def make_service(root: Path, name: str = "config.json") -> AppService:
    svc = AppService(root / name)
    svc.save_settings({"data_root": str(root)})
    return svc


def section_list_and_export(tmp: Path) -> tuple[AppService, Path]:
    print("[service: list + export]")
    root = tmp / "root1"
    build_packs(root / "knowledge")
    svc = make_service(root)
    inv = svc.list_knowledge_packs()
    assert inv["ok"] and inv["root"] == str(root / "knowledge"), inv
    rows = {(r["layer"], r["pack_id"]): r for r in inv["packs"]}
    base = rows[("base", "demo-base")]
    assert base["version"] == 1 and base["license"] == "CC-BY-4.0"
    assert base["n_entries"] == 2, base
    assert rows[("overlay", "demo-overlay")]["base_pack_id"] == "demo-base"
    assert inv["exports_dir"] == str(root / "knowledge" / "exports")
    print(f"  list: {len(inv['packs'])} packs, base entries={base['n_entries']}")

    # default destination is <data_root>/knowledge/exports/<pack>-<version>.zip
    exported = svc.export_knowledge_pack({"layer": "base", "pack_id": "demo-base"})
    assert exported["ok"], exported
    zip_path = Path(exported["path"])
    assert zip_path.is_file() and zip_path.parent == root / "knowledge" / "exports", zip_path
    result = exported["result"]
    assert result["manifest"]["schema"] == "asa.knowledge-export/v1"
    assert result["manifest"]["license"] == "CC-BY-4.0"
    assert result["pack_id"] == "demo-base" and result["version"] == 1
    assert result["n_files"] >= 3 and result["content_hash"]
    # an existing export is never overwritten (core F-001, surfaced by the service)
    again = svc.export_knowledge_pack({"layer": "base", "pack_id": "demo-base"})
    assert again["ok"] is False and again["code"] == "F-001", again
    print(f"  export: {zip_path.name} ({result['n_files']} files), overwrite -> F-001")

    # explicit zip path + license override
    explicit = tmp / "explicit.zip"
    custom = svc.export_knowledge_pack(
        {"layer": "overlay", "pack_id": "demo-overlay", "dest": str(explicit),
         "license": "MIT"})
    assert custom["ok"] and Path(custom["path"]) == explicit, custom
    assert custom["result"]["license"] == "MIT"
    # required-argument validation stays structured (F-001, no exception)
    bad = svc.export_knowledge_pack({"layer": "base"})
    assert bad["ok"] is False and bad["code"] == "F-001", bad
    print("  export overlay with explicit zip + license=MIT; missing pack id -> F-001")
    return svc, zip_path


def section_import_roundtrip(tmp: Path, zip_path: Path) -> None:
    print("[service: import round-trip + conflicts]")
    root2 = tmp / "root2"
    svc2 = make_service(root2)
    imported = svc2.import_knowledge_pack({"src": str(zip_path)})
    assert imported["ok"], imported
    res = imported["result"]
    assert res["pack_id"] == "demo-base" and res["renamed"] is False
    assert res["layer"] == "base" and res["version"] == 1
    src_dir = BasePackStore(tmp / "root1" / "knowledge").version_dir("demo-base", 1)
    dst_dir = BasePackStore(root2 / "knowledge").version_dir("demo-base", 1)
    files_equal(src_dir, dst_dir)
    assert svc2.list_knowledge_packs()["packs"][0]["license"] == "CC-BY-4.0"
    print("  import: payload byte-identical to the exported version")

    clash = svc2.import_knowledge_pack({"src": str(zip_path)})
    assert clash["ok"] and clash["result"]["renamed"] is True
    assert clash["result"]["pack_id"] == "demo-base-v2", clash
    files_equal(src_dir, BasePackStore(root2 / "knowledge").version_dir("demo-base-v2", 1))
    reject = svc2.import_knowledge_pack({"src": str(zip_path), "on_conflict": "reject"})
    assert reject["ok"] is False and reject["code"] == "F-042", reject
    print("  conflict: rename -> demo-base-v2; reject -> F-042 (no overwrite)")

    missing = svc2.import_knowledge_pack({"src": ""})
    assert missing["ok"] is False and missing["code"] == "F-001", missing
    missing_file = svc2.import_knowledge_pack({"src": str(tmp / "nope.zip")})
    assert missing_file["ok"] is False and missing_file["code"] == "F-070", missing_file


def section_bad_packs(tmp: Path, zip_path: Path) -> None:
    print("[service: bad / tampered packs]")
    svc = make_service(tmp / "root-bad")
    bad = tmp / "bad.zip"
    bad.write_bytes(b"this is not a zip")
    res = svc.import_knowledge_pack({"src": str(bad)})
    assert res["ok"] is False and res["code"] == "F-070", res

    tampered = clone_zip(zip_path, tmp / "tampered.zip",
                         {f"{PAYLOAD_DIR}/evidence.jsonl": b'{"id":"E-9"}\n'})
    res = svc.import_knowledge_pack({"src": str(tampered)})
    assert res["ok"] is False and res["code"] == "F-002", res
    no_manifest = clone_zip(zip_path, tmp / "no-manifest.zip", {MANIFEST_NAME: None})
    res = svc.import_knowledge_pack({"src": str(no_manifest)})
    assert res["ok"] is False and res["code"] == "F-070", res
    assert not (tmp / "root-bad" / "knowledge" / "packs" / "demo-base").exists()
    print("  broken zip -> F-070, payload tamper -> F-002, no manifest -> F-070")


def section_storage_limit(tmp: Path, zip_path: Path) -> None:
    print("[service: F-080 storage limit]")
    root = tmp / "root-limit"
    svc = make_service(root)
    svc.save_settings({"storage_limit_gb": 1e-9})
    res = svc.import_knowledge_pack({"src": str(zip_path)})
    assert res["ok"] is False and res["code"] == "F-080", res
    assert not (root / "knowledge" / "packs" / "demo-base").exists()
    print("  import over the configured storage limit -> F-080 (nothing written)")


def section_write_gate(tmp: Path) -> None:
    print("[service: F-323 write gate + read-only list]")
    root = tmp / "root-gate"
    build_packs(root / "knowledge")
    svc = make_service(root)
    svc._begin_write("build")
    try:
        assert svc.list_knowledge_packs()["ok"], "list stays readable while a build runs"
        busy = svc.export_knowledge_pack({"layer": "base", "pack_id": "demo-base"})
        assert busy["ok"] is False and busy["code"] == "F-323", busy
        busy = svc.import_knowledge_pack({"src": str(tmp / "x.zip")})
        assert busy["ok"] is False and busy["code"] == "F-323", busy
    finally:
        svc._end_write()
    print("  busy gate: list readable, export/import -> F-323")


def _serve(svc: AppService):
    ui_server.SERVICE = svc
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui_server.Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def _get(port: int, name: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/{name}") as r:
        return json.loads(r.read().decode())


def _post(port: int, name: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/{name}",
        data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode())


def section_http_roundtrip(tmp: Path) -> None:
    print("[HTTP /api: export -> import round-trip]")
    src_root = tmp / "http-src"
    build_packs(src_root / "knowledge")
    svc = make_service(src_root)
    httpd, port = _serve(svc)
    try:
        inv = _get(port, "list_knowledge_packs")
        assert inv["ok"] and {p["pack_id"] for p in inv["packs"]} == {
            "demo-base", "demo-overlay"}, inv
        dest = tmp / "http-exports"
        dest.mkdir()
        exported = _post(port, "export_knowledge_pack",
                         {"layer": "base", "pack_id": "demo-base", "dest": str(dest)})
        assert exported["ok"], exported
        zip_path = Path(exported["path"])
        assert zip_path.parent == dest and zip_path.is_file()
        conflict = _post(port, "import_knowledge_pack",
                         {"src": str(zip_path), "on_conflict": "reject"})
        assert conflict["ok"] is False and conflict["code"] == "F-042", conflict
    finally:
        httpd.shutdown()
        httpd.server_close()

    dst_root = tmp / "http-dst"
    svc2 = make_service(dst_root)
    httpd, port = _serve(svc2)
    try:
        imported = _post(port, "import_knowledge_pack", {"src": str(zip_path)})
        assert imported["ok"], imported
        assert imported["result"]["pack_id"] == "demo-base"
        inv = _get(port, "list_knowledge_packs")
        assert [p["pack_id"] for p in inv["packs"]] == ["demo-base"], inv
        assert not ui_server.PAYLOAD_METHODS ^ {
            n for n, spec in RPC_SPEC.items() if spec.payload}
        files_equal(BasePackStore(src_root / "knowledge").version_dir("demo-base", 1),
                    BasePackStore(dst_root / "knowledge").version_dir("demo-base", 1))
        print(f"  GET list ok; POST export {zip_path.name}; POST import ok (F-042 on reject)")
    finally:
        httpd.shutdown()
        httpd.server_close()
        ui_server.SERVICE = None


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpname:
        tmp = Path(tmpname)
        _svc, zip_path = section_list_and_export(tmp)
        section_import_roundtrip(tmp, zip_path)
        section_bad_packs(tmp, zip_path)
        section_storage_limit(tmp, zip_path)
        section_write_gate(tmp)
        section_http_roundtrip(tmp)
        print("UI knowledge pack export/import: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
