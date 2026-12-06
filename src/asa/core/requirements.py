"""Build-time requirements: structured constraints + free-text brief.

Precedence is deliberate: **structured hard constraints overrule any conflicting
free text**.  ``task_brief`` is context for the Supervisor, never a machine
contract; only the normalized structured fields are validated against the
proposed preprocessing spec.

Accepted profile shape (UI/API)::

    {
      "task_brief": "free text ...",
      "requirements": {
        "preprocessing": {
          "policy": "auto" | "constrained",
          "hard": {
            "bandpass_hz": [0.1, 40],
            "notch_hz": 50,
            "resample_hz": 200,
            "window_s": 10,
            "window_s_max": 10,
            "step_s": 10,
            "required_channels": ["FP1", "F3"],
            "forbidden": ["deep_learning"]
          },
          "preferences": {"prefer_simple_features": true}
        },
        "evaluation": {"split": "kfold", "k": 5,
                       "primary_metric": "balanced_accuracy"}
      }
    }
"""
from __future__ import annotations

from .errors import AsaError

PREPROCESSING_KEYS = (
    "bandpass_hz", "notch_hz", "resample_hz", "window_s", "window_s_max",
    "step_s", "required_channels", "forbidden",
)


def _number(value, field: str):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise AsaError("F-001", f"requirements.{field} must be a number",
                       {"reason": "REQUIREMENTS_INVALID", "field": field}) from exc


def _number_list(value, field: str):
    if value in (None, "", []):
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise AsaError("F-001", f"requirements.{field} must be [low, high]",
                       {"reason": "REQUIREMENTS_INVALID", "field": field})
    return [float(value[0]), float(value[1])]


def normalize_requirements(profile: dict | None) -> dict:
    """Return the authoritative requirements object for one build.

    Unknown keys are preserved for audit but never silently promoted into hard
    constraints.  Structured values are not derived from ``task_brief``.
    """
    profile = dict(profile or {})
    raw = dict(profile.get("requirements") or {})
    pp = dict(raw.get("preprocessing") or {})
    hard = dict(pp.get("hard") or {})
    clean = {}
    for key in PREPROCESSING_KEYS:
        value = hard.get(key)
        if key == "bandpass_hz":
            value = _number_list(value, key)
        elif key in ("notch_hz", "resample_hz", "window_s", "window_s_max", "step_s"):
            value = _number(value, key)
        elif key == "required_channels":
            value = [str(v) for v in (value or []) if str(v).strip()] or None
        elif key == "forbidden":
            value = [str(v) for v in (value or []) if str(v).strip()] or None
        if value is not None:
            clean[key] = value
    policy = str(pp.get("policy") or "constrained").lower()
    if policy not in ("auto", "constrained"):
        policy = "constrained"
    out = {
        "task_brief": str(profile.get("task_brief") or "").strip(),
        "preprocessing": {
            "policy": policy,
            "hard": clean,
            "preferences": dict(pp.get("preferences") or {}),
        },
        "evaluation": dict(raw.get("evaluation") or {}),
    }
    profile["requirements"] = out
    return profile


def _conflict(message: str, **detail) -> dict:
    return {"message": message, **detail}


def validate_preprocessing_requirements(spec: dict | None, requirements: dict | None) -> dict:
    """Raise ``F-273 REQUIREMENT_CONFLICT`` when a spec violates hard constraints.

    Returns ``{"passed": bool, "checked": [...], "warnings": [...]}`` for the
    proposal/report.  ``structured`` is authoritative by construction.
    """
    spec = dict(spec or {})
    req = dict((requirements or {}).get("preprocessing") or {})
    hard = dict(req.get("hard") or {})
    conflicts = []
    checked = []
    if "bandpass_hz" in hard:
        checked.append("bandpass_hz")
        want = [float(v) for v in hard["bandpass_hz"]]
        got = spec.get("bandpass")
        if got is None or [float(v) for v in got] != want:
            conflicts.append(_conflict(
                f"bandpass {got!r} does not match hard constraint {want}",
                field="bandpass_hz", expected=want, got=got))
    if "notch_hz" in hard:
        checked.append("notch_hz")
        if spec.get("notch") is None or float(spec["notch"]) != float(hard["notch_hz"]):
            conflicts.append(_conflict(
                f"notch {spec.get('notch')!r} != hard constraint {hard['notch_hz']}",
                field="notch_hz", expected=hard["notch_hz"], got=spec.get("notch")))
    if "resample_hz" in hard:
        checked.append("resample_hz")
        if spec.get("resample_hz") is None or \
                float(spec["resample_hz"]) != float(hard["resample_hz"]):
            conflicts.append(_conflict(
                f"resample {spec.get('resample_hz')!r} != hard constraint {hard['resample_hz']}",
                field="resample_hz", expected=hard["resample_hz"],
                got=spec.get("resample_hz")))
    if "window_s" in hard:
        checked.append("window_s")
        if spec.get("window_s") is None or \
                float(spec["window_s"]) != float(hard["window_s"]):
            conflicts.append(_conflict(
                f"window {spec.get('window_s')!r} != hard constraint {hard['window_s']}",
                field="window_s", expected=hard["window_s"], got=spec.get("window_s")))
    if "window_s_max" in hard:
        checked.append("window_s_max")
        value = spec.get("window_s")
        if value is None or float(value) > float(hard["window_s_max"]):
            conflicts.append(_conflict(
                f"window {value!r} exceeds hard constraint <= {hard['window_s_max']}",
                field="window_s_max", expected=hard["window_s_max"], got=value))
    if "step_s" in hard:
        checked.append("step_s")
        if spec.get("step_s") is None or float(spec["step_s"]) != float(hard["step_s"]):
            conflicts.append(_conflict(
                f"step {spec.get('step_s')!r} != hard constraint {hard['step_s']}",
                field="step_s", expected=hard["step_s"], got=spec.get("step_s")))
    if hard.get("required_channels"):
        checked.append("required_channels")
        got = {str(v) for v in (spec.get("channels") or [])}
        missing = [c for c in hard["required_channels"] if c not in got]
        if missing:
            conflicts.append(_conflict(
                f"required channels missing from preprocessing spec: {missing}",
                field="required_channels", missing=missing))
    if conflicts:
        first = conflicts[0]
        raise AsaError(
            "F-273",
            "preprocessing proposal conflicts with structured hard constraints: "
            + first["message"],
            {"reason": "REQUIREMENT_CONFLICT", "conflicts": conflicts,
             "requirements": hard},
        )
    return {"passed": True, "checked": checked, "warnings": []}
