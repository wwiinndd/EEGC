import json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asa.agents.loop import AgentLoop  # noqa: E402
from asa.agents.session import AgentSession  # noqa: E402


class P:
    def __init__(self, out): self.out=out
    def complete_with_tools(self, messages, tools, temperature=0.0, max_tokens=2000):
        return {"content": self.out, "tool_calls": []}
    def complete(self, system, user, temperature=0.0, max_tokens=2000, json_mode=True):
        return self.out


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = json.dumps({"ok": True})
        s = AgentSession("analyst", P(out), "ROLE: analyst", Path(tmp)/"t.jsonl")
        loop = AgentLoop(s)
        assert loop.submit({"x": 1}) == {"ok": True}
        loop.stop()
        # bus path is the loop's own queue; direct submit covers it
        print("agent loop ok")
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
