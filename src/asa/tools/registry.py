"""Built-in tool registry (R65/R72/R73/R80).

Every feature/classifier/preprocessing/metric that the deterministic build
executor can use is declared here with a stable id, kind, version and the
sha256 of the module that implements it.  ``build_asset`` copies these
descriptors into ``asset.json.method.tools`` so an exported asset can always be
traced back to the exact tool code that produced it (R73).

Agent-authorised custom tools are registered separately by
``asa.agents.toolpack.ToolPack`` using the same ``{id, kind, version, sha256}``
shape; the two registries share :func:`tool_ref` so asset entries are uniform.
"""
from __future__ import annotations

from pathlib import Path

from ..core.hashing import sha256_file

TOOL_REGISTRY_SCHEMA = "asa.tool_registry/v1"

#: id -> (kind, module file, attribute)
_BUILTINS: dict[str, tuple[str, str, str]] = {
    # features
    "bandpower_meanstd": ("feature", "features.py", "bandpower_meanstd"),
    "bandpower5": ("feature", "features.py", "bandpower5"),
    "total_power": ("feature", "features.py", "total_power"),
    "spectral_edge": ("feature", "features.py", "spectral_edge"),
    "spectral_slope": ("feature", "features.py", "spectral_slope"),
    # feature-cache pass-through (R87/R91/R93): input is already in feature space
    "precomputed": ("feature", "features.py", "precomputed"),
    # classifiers
    "hgb": ("classifier", "classifiers.py", "make_classifier"),
    "logreg": ("classifier", "classifiers.py", "make_classifier"),
    "lda": ("classifier", "classifiers.py", "make_classifier"),
    "svm_rbf": ("classifier", "classifiers.py", "make_classifier"),
    "random_forest": ("classifier", "classifiers.py", "make_classifier"),
    # preprocessing primitives
    "bandpass": ("preprocessing", "preprocess.py", "apply_preprocessing"),
    "notch": ("preprocessing", "preprocess.py", "apply_preprocessing"),
    "resample": ("preprocessing", "preprocess.py", "apply_preprocessing"),
    "window": ("preprocessing", "preprocess.py", "apply_preprocessing"),
    # metrics
    "balanced_accuracy": ("metric", "metrics.py", "compute_metrics"),
    "cohen_kappa": ("metric", "metrics.py", "compute_metrics"),
    "per_class_recall": ("metric", "metrics.py", "compute_metrics"),
    "auc": ("metric", "metrics.py", "compute_metrics"),
    "bootstrap_ci": ("metric", "metrics.py", "compute_metrics"),
}

DEFAULT_TOOL_VERSION = "1.0.0"

#: Modules whose sha256 identifies the tool implementation.
MODULE_FILES = {
    "feature": "features.py",
    "classifier": "classifiers.py",
    "preprocessing": "preprocess.py",
    "metric": "metrics.py",
}

_TOOLS_DIR = Path(__file__).resolve().parent


def _module_path(kind: str) -> Path | None:
    filename = MODULE_FILES.get(kind)
    if not filename:
        return None
    # metrics live in ``asa.core`` (shared with apply/build reports).
    if kind == "metric":
        return _TOOLS_DIR.parent / "core" / filename
    return _TOOLS_DIR / filename


def module_sha256(kind: str) -> str:
    """sha256 of the built-in module that implements ``kind``."""
    path = _module_path(kind)
    return sha256_file(path) if path is not None and path.exists() else ""


def tool_ref(kind: str, tool_id: str, *, params: dict | None = None) -> dict:
    """Return the canonical asset ``method.tools`` entry for a built-in tool."""
    entry = _BUILTINS.get(tool_id)
    if entry is None or entry[0] != kind:
        raise KeyError(f"unknown built-in {kind} tool: {tool_id}")
    return {
        "id": tool_id,
        "kind": kind,
        "version": DEFAULT_TOOL_VERSION,
        "sha256": module_sha256(kind),
        "module": entry[1],
        "callable": entry[2],
        "params": dict(params or {}),
    }


def all_tools() -> list[dict]:
    """Registry snapshot (stable order) without params."""
    rows = []
    for tool_id, (kind, module, callable_name) in _BUILTINS.items():
        rows.append({
            "id": tool_id,
            "kind": kind,
            "version": DEFAULT_TOOL_VERSION,
            "sha256": module_sha256(kind),
            "module": module,
            "callable": callable_name,
        })
    return rows


def tools_by_kind(kind: str) -> list[dict]:
    return [row for row in all_tools() if row["kind"] == kind]
