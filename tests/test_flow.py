import sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asa.core.flow import Flow  # noqa: E402
from asa.core.proposal import approve, make_proposal, save_proposal, verify_approval  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as tmp:
        flow = Flow(tmp)
        flow.set_phase("proposal")
        flow.inc("proposals")
        flow2 = Flow.load(flow.flow_path)
        assert flow2.data["phase"] == "proposal"
        assert flow2.data["counters"]["proposals"] == 1

        p = make_proposal({"task_id": "t1", "classes": ["a", "b"]}, {"window_s": 10})
        meta = save_proposal(p, Path(tmp) / "prop")
        appr = approve(p, meta["artifacts"], mode="user")
        verify_approval(appr, p)
        # tamper
        p["task_card"]["task_id"] = "t2"
        try:
            verify_approval(appr, p)
            raise AssertionError("expected mismatch")
        except Exception as exc:
            assert getattr(exc, "code", "") == "F-003"
        print("flow/proposal ok")
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
