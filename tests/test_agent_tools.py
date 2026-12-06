import json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asa.agents.session import AgentSession  # noqa: E402
from asa.agents.tools import AgentTools  # noqa: E402
from asa.core.knowledge import KnowledgeBase  # noqa: E402


class ToolProvider:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete_with_tools(self, messages, tools, temperature=0.0, max_tokens=2000):
        return self.responses.pop(0)

    def complete(self, system, user, temperature=0.0, max_tokens=2000, json_mode=True):
        return self.responses.pop(0)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "k" / "packs" / "p"
        root.mkdir(parents=True)
        (root / "evidence.jsonl").write_text(json.dumps({
            "id": "E-1", "type": "dataset", "citation": "c", "evidence_grade": "g",
            "key_info": {"topic": "eeg"}}) + "\n")
        kb = KnowledgeBase.from_dir(Path(tmp) / "k")
        tools = AgentTools(knowledge=kb)
        provider = ToolProvider([
            {"content": None, "tool_calls": [{"id": "c1", "name": "knowledge_search",
                                              "arguments": {"query": "eeg"}}]},
            {"content": json.dumps({"ok": True}), "tool_calls": []},
        ])
        s = AgentSession("analyst", provider, "ROLE: analyst", Path(tmp) / "t.jsonl")
        out = s.ask_loop({"q": "x"}, tools.definitions("analyst"), tools)
        assert out == {"ok": True}
        assert "tool_result" in (Path(tmp) / "t.jsonl").read_text()
        # method cannot use web tools
        from asa.agents.tools import ROLE_TOOLS
        assert all(t["function"]["name"] != "web_search" for t in ROLE_TOOLS["method"])
        print("agent tool loop ok")
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
