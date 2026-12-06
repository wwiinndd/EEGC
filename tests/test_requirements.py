"""Structured preprocessing requirements: normalization and hard-constraint checks."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.agents.coordinator import audit_exhaustion_policy  # noqa: E402
from asa.core.requirements import (  # noqa: E402
    normalize_requirements, validate_preprocessing_requirements,
)


def test_normalize_requirements():
    profile = normalize_requirements({
        "task_brief": "TUAB explainable baseline",
        "requirements": {"preprocessing": {"hard": {
            "bandpass_hz": [0.1, 40], "window_s_max": 10,
            "required_channels": ["FP1", "F3"], "forbidden": ["deep_learning"],
        }}},
    })
    req = profile["requirements"]
    assert req["task_brief"] == "TUAB explainable baseline"
    assert req["preprocessing"]["hard"]["bandpass_hz"] == [0.1, 40.0]
    assert req["preprocessing"]["hard"]["window_s_max"] == 10.0
    assert req["preprocessing"]["policy"] == "constrained"
    print("requirements normalization ok")


def test_requirement_conflict():
    req = normalize_requirements({"requirements": {"preprocessing": {"hard": {
        "bandpass_hz": [0.1, 40], "window_s_max": 10,
    }}}})["requirements"]
    ok = validate_preprocessing_requirements(
        {"bandpass": [0.1, 40], "window_s": 10}, req)
    assert ok["passed"], ok
    try:
        validate_preprocessing_requirements(
            {"bandpass": [1, 30], "window_s": 30}, req)
    except AsaError as exc:
        assert exc.code == "F-273", exc
        assert exc.detail.get("reason") == "REQUIREMENT_CONFLICT", exc.detail
        fields = {c["field"] for c in exc.detail["conflicts"]}
        assert {"bandpass_hz", "window_s_max"} <= fields, fields
    else:
        raise AssertionError("conflicting spec must be rejected")
    print("structured hard-constraint conflict ok")


def test_required_channels_and_invalid_values():
    req = normalize_requirements({"requirements": {"preprocessing": {"hard": {
        "required_channels": ["FP1", "F3"],
    }}}})["requirements"]
    try:
        validate_preprocessing_requirements({"channels": ["C3"]}, req)
    except AsaError as exc:
        assert exc.detail["reason"] == "REQUIREMENT_CONFLICT"
    else:
        raise AssertionError("missing required channels must fail")
    try:
        normalize_requirements({"requirements": {"preprocessing": {"hard": {
            "window_s_max": "not-a-number",
        }}}})
    except AsaError as exc:
        assert exc.detail["reason"] == "REQUIREMENTS_INVALID"
    else:
        raise AssertionError("invalid structured value must fail")
    print("required channels + invalid values ok")


def test_audit_exhaustion_policy():
    low = [{"id": "F1", "severity": "low"}]
    medium = [{"id": "F2", "severity": "medium"}]
    blocking = [{"id": "F3", "severity": "high"}]
    assert audit_exhaustion_policy(low, False) == "repair"
    assert audit_exhaustion_policy(medium, True) == "waive"
    assert audit_exhaustion_policy(blocking, False) == "reject"
    assert audit_exhaustion_policy(blocking, True) == "reject"
    print("audit exhaustion policy ok")


def main() -> int:
    test_audit_exhaustion_policy()
    test_normalize_requirements()
    test_requirement_conflict()
    test_required_channels_and_invalid_values()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
