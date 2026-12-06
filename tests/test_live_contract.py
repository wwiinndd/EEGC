"""Live-flow contract tests (t24): hypotheses / space rules / array unit mapping.

The real-provider run is opt-in (`ASA_LIVE_FLOW=1`) so the default test suite
stays offline and deterministic.  A successful live run is archived under
``docs/evidence/live-flow-t24/``.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.agents.context import ContextBudget  # noqa: E402
from asa.agents.orchestrator import RunConfig, _data_facts, run_pipeline  # noqa: E402
from asa.agents.roles import validate_proposal, validate_space  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402


def _npz(path: Path, n: int = 12) -> None:
    rng = np.random.default_rng(0)
    X, y, sub, ids = [], [], [], []
    for s in range(max(2, n // 3)):
        for k in range(3):
            t = np.arange(400) / 200.0
            X.append(rng.normal(0, 1, (4, 400)) + (1 if (s + k) % 2 else 0))
            y.append((s + k) % 2)
            sub.append(f"S{s:03d}")
            ids.append(f"u-{s}-{k}")
    np.savez(path, X=np.stack(X)[:n], labels=np.array(y)[:n],
             subjects=np.array(sub)[:n], unit_ids=np.array(ids)[:n], sfreq=200.0)


def _proposal() -> dict:
    return {
        "task_card": {
            "task_id": "t", "dataset": "synthetic", "task_family": "eeg",
            "classes": ["0", "1"], "unit": "trial", "data_facts": {},
            "hypotheses": [
                {"id": "H1", "kind": "preprocessing", "statement": "filters clean",
                 "falsification": "no attenuation"},
                {"id": "H2", "kind": "feature", "statement": "bandpower separates",
                 "direction": "higher alpha", "falsification": "BA at baseline"},
                {"id": "H3", "kind": "modeling", "statement": "linear decoder generalizes",
                 "direction": "above chance", "falsification": "chance level"},
            ],
        },
        "preprocessing": {"bandpass": [1.0, 40.0], "notch": 50.0, "resample_hz": None,
                          "window_s": None, "step_s": None,
                          "unit_mapping": {"unit": "trial", "array": "single"}},
    }


def _space(hid: str = "H2") -> dict:
    return {
        "schema": "asa.candidate_space/v1",
        "selection_rule": {"fitted_on": "train only", "procedure": "subject-grouped inner CV",
                           "primary_metric": "balanced_accuracy",
                           "tie_break": "worst-fold BA, fewer features"},
        "plans": [{"id": "p1", "features": "bandpower_meanstd", "feature_params": {},
                   "classifier": "lda", "classifier_params": {}, "hypothesis_id": hid,
                   "rationale": "test H2", "expected_direction": "higher alpha",
                   "falsification": "BA at baseline"}],
    }


def test_array_unit_mapping_facts():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "a.npz"
        _npz(p)
        ds = read_dataset(p)
        facts = _data_facts(ds)
        assert facts["source_format"] == "array_npz"
        assert facts["unit_kind"] == "trial"
        assert facts["dims"] == [4, 400]
        assert facts["n_channels"] == 4
        assert facts["n_windows_per_unit"] == 1
        assert facts["unit_duration_s"] == 2.0
        assert facts["unit_mapping"]["array"] in ("passthrough", "single")
    print("array unit mapping facts ok")


def test_hypothesis_and_space_contract():
    validate_proposal(_proposal())
    bad = _proposal()
    bad["task_card"]["hypotheses"] = [bad["task_card"]["hypotheses"][0]]
    try:
        validate_proposal(bad)
        raise AssertionError("preprocessing-only hypotheses must fail")
    except ValueError:
        pass
    validate_space(_space(), {"H1", "H2", "H3"})
    for key in ("rationale", "expected_direction", "falsification"):
        s = _space()
        s["plans"][0].pop(key)
        try:
            validate_space(s)
            raise AssertionError(f"missing {key} must fail")
        except ValueError:
            pass
    s = _space()
    s.pop("selection_rule")
    try:
        validate_space(s)
        raise AssertionError("missing selection_rule must fail")
    except ValueError:
        pass
    try:
        validate_space(_space("H9"), {"H1", "H2", "H3"})
        raise AssertionError("undefined hypothesis id must fail")
    except ValueError as exc:
        assert "undefined hypothesis" in str(exc)
    print("hypothesis/space contract ok")


def test_audit_context_is_not_truncated_before_trigger():
    payload = {"context": _proposal()["task_card"], "space": _space()}
    _, _, report = ContextBudget(window=128_000).fit(payload, [])
    assert report["actions"] == [], report
    assert report["before"]["total_tokens"] == report["after"]["total_tokens"]
    print("audit context untouched under trigger ok")


def test_live_flow_optional():
    if os.environ.get("ASA_LIVE_FLOW") != "1":
        print("live flow skipped (set ASA_LIVE_FLOW=1 to run)")
        return
    from asa.core.secrets import decrypt_secret
    from asa.llm.provider import ChatProvider

    cfg_path = Path.home() / ".config" / "asa-studio-v2" / "config.json"
    if not cfg_path.exists():
        print("live flow skipped: no config")
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    blob = cfg.get("api_key_enc") or ""
    key = decrypt_secret(blob, cfg_path) if blob else os.environ.get("ASA_STUDIO_API_KEY", "")
    if not key:
        print("live flow skipped: no API key")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _npz(root / "train.npz", 18)
        _npz(root / "val.npz", 12)
        # unique ids across the two files
        for name, prefix in (("train.npz", "tr"), ("val.npz", "va")):
            data = dict(np.load(root / name))
            data["unit_ids"] = np.array([f"{prefix}-{i}" for i in range(len(data["X"]))])
            np.savez(root / name, **data)
        train, val = read_dataset(root / "train.npz"), read_dataset(root / "val.npz")
        provider = ChatProvider(key, cfg.get("base_url", "https://api.deepseek.com"),
                                cfg.get("model", "deepseek-chat"), timeout=180)
        cfg_run = RunConfig(name="live-contract", workdir=root / "runs",
                            asset_out=root / "assets" / "live-contract", auto_rounds=0)
        res = run_pipeline(train, val, cfg_run, provider)
        assert Path(res["asset"]).joinpath("asset.json").exists()
        print("live flow ok:", res["flow"], "BA", res["ba"])


def main():
    test_array_unit_mapping_facts()
    test_hypothesis_and_space_contract()
    test_audit_context_is_not_truncated_before_trigger()
    test_live_flow_optional()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
