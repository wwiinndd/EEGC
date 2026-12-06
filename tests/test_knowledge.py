import json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asa.core.knowledge import KnowledgeBase  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "knowledge"
        pack = root / "packs" / "p1"
        pack.mkdir(parents=True)
        (pack / "pack.json").write_text(json.dumps({"pack_id": "p1", "version": "0.1"}))
        (pack / "evidence.jsonl").write_text(json.dumps({
            "id": "E-TUAB-001", "type": "dataset", "citation": "TUAB corpus",
            "evidence_grade": "【实测】", "key_info": {"task": "abnormal EEG"}}) + "\n")
        (pack / "rules.jsonl").write_text(json.dumps({
            "id": "R-TUAB-001", "task_family": "abnormality-binary",
            "statement": "bipolar bandpower separates abnormal EEG",
            "evidence_refs": ["E-TUAB-001"]}) + "\n")
        kb = KnowledgeBase.from_dir(root)
        assert kb.get("E-TUAB-001")["citation"] == "TUAB corpus"
        hits = kb.search("TUAB abnormal")
        assert hits and hits[0]["id"] == "E-TUAB-001"
        assert "R-TUAB-001" in [e["id"] for e in kb.search("bipolar bandpower")]
        print("knowledge ok:", len(kb.entries), "entries")
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
