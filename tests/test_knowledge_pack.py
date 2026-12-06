"""Knowledge pack export/import: MANIFEST + sha256 + license, round-trip, tamper (R25/R40).

Run: PYTHONPATH=src ../.venv-analysis/bin/python tests/test_knowledge_pack.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.cli import main as cli_main  # noqa: E402
from asa.core.basepack import BasePackStore  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.knowledge import KnowledgeBase  # noqa: E402
from asa.core.knowledgepack import (  # noqa: E402
    EXPORT_SCHEMA,
    MANIFEST_NAME,
    PAYLOAD_DIR,
    export_knowledge_pack,
    import_knowledge_pack,
    list_knowledge_packs,
)
from asa.core.overlay import OverlayStore  # noqa: E402


def expect(code, fn, reason=None):
    try:
        fn()
    except AsaError as exc:  # noqa: BLE001
        assert exc.code == code, f"expected {code}, got {exc.code}: {exc}"
        if reason is not None:
            assert exc.detail.get("reason") == reason, (exc.detail, reason)
        return exc
    raise AssertionError(f"expected {code} but no error was raised")


def build_base(root: Path) -> BasePackStore:
    base = BasePackStore(root)
    entries = [
        {"id": "E-1", "type": "dataset", "citation": "TUAB corpus",
         "evidence_grade": "【实测】", "license": "CC-BY-4.0",
         "key_info": {"task": "abnormal EEG"}},
        {"id": "R-1", "task_family": "abnormality-binary",
         "statement": "bipolar bandpower separates abnormal EEG",
         "evidence_refs": ["E-1"], "license": "CC-BY-4.0"},
    ]
    base.publish("demo-base", entries=entries, title="Demo Base",
                 license="CC-BY-4.0", actor="curator", note="seed")
    return base


def build_overlay(root: Path) -> OverlayStore:
    overlay = OverlayStore(root)
    overlay.add_drafts("demo-overlay", [
        {"id": "X-1", "type": "evidence", "citation": "https://example.org/a",
         "evidence_grade": "【检索·摘要】", "license": "unknown",
         "key_info": {"task": "abnormal EEG"}},
        {"id": "X-2", "type": "evidence", "citation": "https://example.org/b",
         "evidence_grade": "【检索·摘要】", "license": "unknown"},
    ], source="external_search", actor="analyst", base_pack_id="demo-base",
        base_version=1)
    overlay.record_verdict("demo-overlay", "X-1", "pass")
    return overlay


def clone_zip(src: Path, dst: Path, changes: dict[str, bytes | None] | None = None,
              manifest_change=None, extra_members: dict[str, bytes] | None = None) -> Path:
    changes = changes or {}
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename in changes:
                data = changes[info.filename]
            if data is None:
                continue
            if info.filename == MANIFEST_NAME and manifest_change is not None:
                raw = json.loads(data.decode("utf-8"))
                manifest_change(raw)
                data = json.dumps(raw, ensure_ascii=False, indent=2).encode()
            zout.writestr(info, data)
        for name, data in (extra_members or {}).items():
            zout.writestr(name, data)
    return dst


def files_equal(a: Path, b: Path) -> None:
    names_a = {p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file()}
    names_b = {p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()}
    assert names_a == names_b, (sorted(names_a ^ names_b))
    for name in sorted(names_a):
        assert (a / name).read_bytes() == (b / name).read_bytes(), f"byte mismatch: {name}"


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root1 = tmp / "k1"
        base = build_base(root1)
        overlay = build_overlay(root1)
        base_vdir = base.version_dir("demo-base", 1)
        overlay_vdir = overlay.version_dir("demo-overlay", 2)

        # ---- export base: MANIFEST fields + files + provenance --------
        exports = tmp / "exports"
        exports.mkdir()
        res = export_knowledge_pack(root1, "base", "demo-base", exports)
        assert Path(res["path"]).is_file() and Path(res["path"]).suffix == ".zip", res["path"]
        manifest = res["manifest"]
        assert manifest["schema"] == EXPORT_SCHEMA and manifest["kind"] == "knowledge"
        assert manifest["layer"] == "base"
        assert manifest["pack"]["pack_id"] == "demo-base"
        assert manifest["pack"]["version"] == 1
        assert manifest["license"] == "CC-BY-4.0"
        assert manifest["content_hash"] == json.loads(
            (base_vdir / MANIFEST_NAME).read_text())["content_hash"]
        paths = {f["path"] for f in manifest["files"]}
        assert {"pack.json", "evidence.jsonl", "rules.jsonl", MANIFEST_NAME} <= paths, paths
        for f in manifest["files"]:
            data = (base_vdir / f["path"]).read_bytes()
            assert f["size"] == len(data)
            assert f["sha256"] == __import__("hashlib").sha256(data).hexdigest()
        assert manifest["provenance"]["source_dir"].endswith("versions/v0001")
        assert manifest["provenance"]["version_record"]["version"] == 1
        assert manifest["provenance"]["history"], manifest["provenance"]
        assert res["n_files"] == len(manifest["files"]) and res["total_bytes"] > 0
        # never overwrite an existing export
        expect("F-001", lambda: export_knowledge_pack(root1, "base", "demo-base", exports),
               reason="INPUT_INVALID")

        # export overlay (current version 2, approved X-1 + pending X-2)
        overlay_res = export_knowledge_pack(root1, "overlay", "demo-overlay", exports)
        ov_manifest = overlay_res["manifest"]
        assert ov_manifest["layer"] == "overlay"
        assert ov_manifest["pack"]["version"] == 2
        assert ov_manifest["pack"]["base_pack_id"] == "demo-base"
        overlay_zip = Path(overlay_res["path"])

        # directory export is also importable
        dir_export = tmp / "export-dir"
        dir_res = export_knowledge_pack(root1, "base", "demo-base", dir_export, archive=False)
        assert dir_res["archive"] is False and (dir_export / MANIFEST_NAME).is_file()

        # ---- round-trip: import -> byte-identical payload -------------
        root2 = tmp / "k2"
        imported = import_knowledge_pack(res["path"], root2)
        assert imported["ok"] and imported["pack_id"] == "demo-base"
        assert imported["layer"] == "base" and imported["version"] == 1
        assert imported["renamed"] is False and imported["license"] == "CC-BY-4.0"
        base2 = BasePackStore(root2)
        files_equal(base_vdir, base2.version_dir("demo-base", 1))
        kb = KnowledgeBase.from_dir(root2)
        assert {e["id"] for e in kb.entries} == {"E-1", "R-1"}, kb.entries
        assert kb.get("E-1")["citation"] == "TUAB corpus"
        assert [e["id"] for e in kb.search("bipolar bandpower")] == ["R-1"]
        assert kb.packs[0]["layer"] == "base" and kb.packs[0]["version"] == 1

        imported_ov = import_knowledge_pack(overlay_zip, root2)
        assert imported_ov["layer"] == "overlay" and imported_ov["version"] == 2
        ov2 = OverlayStore(root2)
        files_equal(overlay_vdir, ov2.version_dir("demo-overlay", 2))
        kb = KnowledgeBase.from_dir(root2)
        ids = [e["id"] for e in kb.entries]
        assert "X-1" in ids and "X-2" not in ids, ids
        assert {e["id"] for e in kb.search("abnormal EEG")} >= {"E-1", "X-1"}
        expect("F-040", lambda: kb.get("X-2"))
        assert kb.references_report(["X-1"])["ok"]

        # imported overlay version is addressable again (rollback) ---------
        ov2.add_drafts("demo-overlay", [
            {"id": "X-3", "type": "evidence", "citation": "https://example.org/c",
             "evidence_grade": "【检索·摘要】", "license": "unknown"}],
            source="external_search", actor="analyst")
        assert ov2.load("demo-overlay")["version"] == 3
        rb = ov2.rollback("demo-overlay", 2, actor="user", reason="restore import")
        assert rb["version"] == 2 and rb["from_version"] == 3
        assert ov2.load("demo-overlay")["version"] == 2
        assert {e["id"] for e in ov2.load("demo-overlay")["entries"]} == {"X-1", "X-2"}
        assert (ov2.pack_dir("demo-overlay") / "history.jsonl").exists()
        expect("F-001", lambda: ov2.rollback("demo-overlay", 99))

        # ---- imported base stays append-only and rollback-able --------
        base2.publish("demo-base", entries=base2.load("demo-base")["entries"],
                      actor="curator", note="post-import append")
        assert base2.load("demo-base")["version"] == 2
        assert (base2.version_dir("demo-base", 1) / MANIFEST_NAME).read_bytes() == \
            (base_vdir / MANIFEST_NAME).read_bytes()
        base2.rollback("demo-base", 1, actor="user", reason="undo")
        assert base2.load("demo-base")["version"] == 1

        # ---- import from directory ------------------------------------
        root3 = tmp / "k3"
        imported_dir = import_knowledge_pack(dir_export, root3)
        assert imported_dir["version"] == 1
        files_equal(base_vdir, BasePackStore(root3).version_dir("demo-base", 1))

        # ---- name clash: -v2 (asset semantics) / reject ----------------
        clash = import_knowledge_pack(res["path"], root2)
        assert clash["renamed"] is True and clash["pack_id"] == "demo-base-v2", clash
        assert (root2 / "packs" / "demo-base-v2").is_dir()
        files_equal(base_vdir, BasePackStore(root2).version_dir("demo-base-v2", 1))
        expect("F-042", lambda: import_knowledge_pack(
            res["path"], root2, on_conflict="reject"), reason="VERSION_CONFLICT")

        # license override only affects the imported pointer/record
        root_lic = tmp / "k-lic"
        lic = import_knowledge_pack(res["path"], root_lic, license="MIT")
        assert lic["license"] == "MIT"
        ptr = json.loads((root_lic / "packs" / "demo-base" / "pack.json").read_text())
        assert ptr["license"] == "MIT"
        assert (root_lic / "packs" / "demo-base" / "versions" / "v0001" / "pack.json").read_bytes() \
            == (base_vdir / "pack.json").read_bytes(), "payload must stay byte-identical"

        # ---- tamper / corruption rejection ---------------------------
        good_zip = Path(res["path"])
        bad = tmp / "bad"
        bad.mkdir()
        payload_name = f"{PAYLOAD_DIR}/evidence.jsonl"
        tampered = clone_zip(good_zip, bad / "tampered.zip",
                             changes={payload_name: b'{"id":"E-9"}\n'})
        expect("F-002", lambda: import_knowledge_pack(tampered, tmp / "k-bad1"),
               reason="HASH_MISMATCH")
        removed = clone_zip(good_zip, bad / "removed.zip",
                            changes={f"{PAYLOAD_DIR}/rules.jsonl": None})
        expect("F-002", lambda: import_knowledge_pack(removed, tmp / "k-bad2"),
               reason="HASH_MISMATCH")
        hash_broken = clone_zip(
            good_zip, bad / "hash.zip",
            manifest_change=lambda m: m.__setitem__("content_hash", "0" * 64))
        expect("F-002", lambda: import_knowledge_pack(hash_broken, tmp / "k-bad3"),
               reason="HASH_MISMATCH")
        no_manifest = clone_zip(good_zip, bad / "no-manifest.zip",
                                changes={MANIFEST_NAME: None})
        expect("F-070", lambda: import_knowledge_pack(no_manifest, tmp / "k-bad4"),
               reason="IMPORT_INVALID")
        no_pack_json = clone_zip(good_zip, bad / "no-pack.zip",
                                 changes={f"{PAYLOAD_DIR}/pack.json": None})
        expect("F-002", lambda: import_knowledge_pack(no_pack_json, tmp / "k-bad5"),
               reason="HASH_MISMATCH")
        traversal = clone_zip(good_zip, bad / "traversal.zip",
                              extra_members={"../evil.txt": b"pwn"})
        expect("F-070", lambda: import_knowledge_pack(traversal, tmp / "k-bad6"),
               reason="IMPORT_INVALID")
        extra = clone_zip(good_zip, bad / "extra.zip",
                          extra_members={f"{PAYLOAD_DIR}/extra.txt": b"x"})
        expect("F-070", lambda: import_knowledge_pack(extra, tmp / "k-bad7"),
               reason="IMPORT_INVALID")
        wrong_schema = clone_zip(
            good_zip, bad / "schema.zip",
            manifest_change=lambda m: m.__setitem__("schema", "asa.other/v1"))
        expect("F-070", lambda: import_knowledge_pack(wrong_schema, tmp / "k-bad8"),
               reason="IMPORT_INVALID")

        # manifest path traversal is rejected before any extraction
        trav_manifest = clone_zip(
            good_zip, bad / "manifest-traversal.zip",
            manifest_change=lambda m: m["files"][0].__setitem__("path", "../escape.json"))
        expect("F-070", lambda: import_knowledge_pack(trav_manifest, tmp / "k-bad9"),
               reason="IMPORT_INVALID")
        # a failed import must not leave a pack directory behind
        assert not (tmp / "k-bad9" / "packs" / "demo-base").exists()

        # ---- legacy flat packs migrate through export/import ----------
        legacy = tmp / "k-legacy"
        lpack = legacy / "packs" / "legacy-base"
        lpack.mkdir(parents=True)
        (lpack / "pack.json").write_text(json.dumps({
            "pack_id": "legacy-base", "version": "0.1.0", "title": "Legacy",
            "license": "CC0"}))
        (lpack / "evidence.jsonl").write_text(json.dumps({
            "id": "E-L1", "type": "dataset", "citation": "legacy corpus",
            "evidence_grade": "【实测】", "license": "CC0"}) + "\n")
        lov = legacy / "overlays" / "legacy-ov"
        lov.mkdir(parents=True)
        (lov / "evidence.jsonl").write_text(json.dumps({
            "id": "X-L1", "type": "evidence", "citation": "https://example.org/legacy",
            "evidence_grade": "【检索·摘要】", "license": "unknown",
            "status": "approved"}) + "\n")
        legacy_out = tmp / "legacy-exports"
        legacy_out.mkdir()
        lres = export_knowledge_pack(legacy, "base", "legacy-base", legacy_out)
        assert lres["version"] == 0, lres
        lroot = tmp / "k-legacy-import"
        limp = import_knowledge_pack(lres["path"], lroot)
        assert limp["legacy_import"] is True and limp["version"] == 1, limp
        lkb = KnowledgeBase.from_dir(lroot)
        assert lkb.get("E-L1")["citation"] == "legacy corpus"
        ov_res = export_knowledge_pack(legacy, "overlay", "legacy-ov", legacy_out)
        assert ov_res["version"] == 0, ov_res
        ov_imp = import_knowledge_pack(ov_res["path"], lroot)
        assert ov_imp["legacy_import"] is True and ov_imp["version"] == 1, ov_imp
        lkb = KnowledgeBase.from_dir(lroot)
        assert "X-L1" in {e["id"] for e in lkb.search("legacy corpus")}
        assert (lroot / "overlays" / "legacy-ov" / "versions" / "v0001"
                / MANIFEST_NAME).is_file(), "legacy import synthesizes the version MANIFEST"

        # ---- read-only inventory --------------------------------------
        inv = list_knowledge_packs(root2)
        assert inv["ok"]
        rows = {(r["layer"], r["pack_id"]) for r in inv["packs"]}
        assert ("base", "demo-base") in rows and ("overlay", "demo-overlay") in rows
        assert ("base", "demo-base-v2") in rows

        # ---- CLI entry points -----------------------------------------
        cli_out = tmp / "cli-export"
        cli_out.mkdir()
        assert cli_main(["export-knowledge", "--layer", "base", "--pack", "demo-base",
                         "--dest", str(cli_out), "--knowledge-root", str(root1)]) == 0
        cli_zip = next(cli_out.glob("*.zip"))
        root_cli = tmp / "k-cli"
        assert cli_main(["import-knowledge", "--src", str(cli_zip),
                         "--knowledge-root", str(root_cli)]) == 0
        assert (root_cli / "packs" / "demo-base" / "versions" / "v0001").is_dir()
        # invalid root is a structured CLI failure, not a traceback
        assert cli_main(["export-knowledge", "--layer", "base", "--pack", "demo-base",
                         "--dest", str(cli_out), "--knowledge-root", str(tmp / "nope")]) == 1
        print("knowledge pack export/import: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
