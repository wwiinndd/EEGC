"""Cold build: plan inner-CV selection, holdout / OOF assets, preprocessing asset.

Design references: R33 (deterministic executor, kfold/LOSO refit on all data),
R37 (train/val only; val may be reused; report metrics are dev/val), R66/R67
(asset fields, provenance), R38 (only the best asset is kept by the caller).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import platform
import sys

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .. import __version__
from ..tools.classifiers import make_classifier
from ..tools.features import extract_features
from ..tools.preprocess import PreprocessSpec
from ..tools.registry import tool_ref
from .adaptation import prepare_asset_adaptation
from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic
from .metrics import compute_metrics
from .naming import asset_version, version_suffix
from .readers import Dataset
from .unit_windows import load_windows_for_unit


@dataclass
class Plan:
    id: str
    features: str = "bandpower_meanstd"
    feature_params: dict = field(default_factory=dict)
    classifier: str = "hgb"
    classifier_params: dict = field(default_factory=dict)


@dataclass
class BuildSpec:
    name: str
    preprocessing: PreprocessSpec = field(default_factory=PreprocessSpec)
    plans: list[Plan] = field(default_factory=list)
    seed: int = 0
    asset_class: str = "full"
    # R35/R58: evaluation unit (recording|trial|epoch|window|segment) and the
    # optional class-code -> display-name map written to ``task.labels``.
    # Neither changes the training labels (class codes stay authoritative).
    metrics_unit: str | None = None
    label_display: dict = field(default_factory=dict)
    # Apply-time label-free adaptation (R92): {"kind": "none|per_subject_center|
    # per_subject_z|ea|coral|self_training", "scope", "min_units", "params"}.
    # coral/self_training freeze the source feature covariance in the asset.
    adaptation: dict = field(default_factory=lambda: {"kind": "none"})
    # Provenance hashes supplied by the Coordinator (all optional):
    # task_card_sha256 / space_sha256 / split_sha256 / preprocessing_sha256 /
    # dataset_summary_sha256 / records_sha256 / build_config extras.
    provenance: dict = field(default_factory=dict)

    def default_plans(self) -> list[Plan]:
        return self.plans or [
            Plan("bp-hgb", "bandpower_meanstd", {}, "hgb", {}),
            Plan("bp-logreg", "bandpower_meanstd", {}, "logreg", {"C": 1.0}),
            Plan("bp5-logreg", "bandpower5", {}, "logreg", {"C": 1.0}),
        ]


def _unit_windows(dataset: Dataset, spec: PreprocessSpec) -> tuple[list[np.ndarray], list[str], list[str], float]:
    blocks, labels, subjects = [], [], []
    sfreq = dataset.sfreq or 200.0
    for unit in dataset.units:
        if unit.label is None:
            raise AsaError("F-210", f"unit has no label: {unit.unit_id}")
        # Native inputs: continuous preprocess -> windows. Array/preprocessed:
        # legacy window-first path (preprocessed is never re-filtered).
        X, sfreq, _names = load_windows_for_unit(
            unit, spec, default_sfreq=sfreq, source_format=dataset.source_format,
            fallback_channels=dataset.channels)
        blocks.append(X)
        labels.append(str(unit.label))
        subjects.append(unit.subject)
    shapes = {}
    for block, unit in zip(blocks, dataset.units):
        key = (int(block.shape[1]), int(block.shape[2]))
        shapes.setdefault(key, []).append(unit.unit_id)
    if len(shapes) > 1:
        detail = {f"{c}x{t}": ids[:5] for (c, t), ids in shapes.items()}
        raise AsaError(
            "F-211",
            "units have inconsistent (channels, samples) shapes; run read-stage "
            f"channel alignment or separate the datasets: {detail}",
            {"reason": "CHANNEL_SHAPE_MISMATCH", "shapes": detail})
    return blocks, labels, subjects, float(sfreq)


def extract_dataset_windows(dataset: Dataset, spec: PreprocessSpec | None = None) -> tuple[list[np.ndarray], list[str], list[str], float]:
    """Public wrapper used by the OOF/holdout build entry points."""
    return _unit_windows(dataset, spec or PreprocessSpec())


def _pool(blocks, labels, idx):
    idx = list(idx)
    X = np.concatenate([blocks[i] for i in idx], axis=0)
    y = np.concatenate([np.full(len(blocks[i]), labels[i]) for i in idx])
    return X, y


def _cv_ba(plan: Plan, blocks, labels, subjects, sfreq: float, seed: int) -> float:
    n_units = len(blocks)
    uniq = sorted(set(subjects))
    n_splits = min(5, len(uniq))
    if n_splits < 2:
        return float("nan")
    groups = np.array([uniq.index(s) for s in subjects])
    try:
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(np.zeros(n_units), groups=groups))
    except Exception:  # noqa: BLE001
        folds = list(StratifiedKFold(n_splits=min(3, n_units), shuffle=True, random_state=seed).split(np.zeros(n_units), labels))
    scores = []
    for tr, va in folds:
        Xtr, ytr = _pool(blocks, labels, tr)
        Xva, yva = _pool(blocks, labels, va)
        Ftr = extract_features(Xtr, sfreq, plan.features, plan.feature_params)
        Fva = extract_features(Xva, sfreq, plan.features, plan.feature_params)
        clf = make_classifier(plan.classifier, plan.classifier_params)
        clf.fit(Ftr, ytr)
        proba = clf.predict_proba(Fva)
        offsets, start = [], 0
        for i in va:
            n = len(blocks[i])
            offsets.append((i, start, start + n))
            start += n
        preds, trues = [], []
        for i, a, b in offsets:
            p = proba[a:b].mean(axis=0)
            preds.append(clf.classes_[p.argmax()])
            trues.append(labels[i])
        from sklearn.metrics import balanced_accuracy_score

        scores.append(balanced_accuracy_score(trues, preds))
    return float(np.nanmean(scores))


def _select_best_plan(plans, blocks, labels, subjects, sfreq, seed) -> tuple[Plan, float]:
    best, best_ba = None, -1.0
    for plan in plans:
        ba = _cv_ba(plan, blocks, labels, subjects, sfreq, seed)
        if np.isnan(ba):
            continue
        if ba > best_ba:
            best, best_ba = plan, ba
    if best is None:
        raise AsaError("F-210", "no usable plan (inner CV could not be computed)")
    return best, float(best_ba)


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


def _tree_nodes(estimator) -> int:
    tree = getattr(estimator, "tree_", None)
    try:
        return int(getattr(tree, "node_count", 0)) if tree is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def _n_params(clf) -> int:
    """Deterministic parameter count (fitted arrays + tree nodes)."""
    total = 0
    for key, value in vars(clf).items():
        if not key.endswith("_"):
            continue
        if isinstance(value, np.ndarray):
            total += int(value.size)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            total += 1
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, np.ndarray):
                    total += int(item.size)
    for estimator in getattr(clf, "estimators_", None) or []:
        total += _tree_nodes(estimator)
    predictors = getattr(clf, "_predictors", None)
    if predictors:
        for stage in predictors:
            for pred in stage:
                nodes = getattr(pred, "nodes", None)
                if nodes is not None:
                    try:
                        total += len(nodes)
                    except TypeError:
                        pass
    if total <= 0:
        total = int(getattr(clf, "n_features_in_", 0) or 0)
    return int(total)


def _n_layers(clf) -> int:
    estimators = getattr(clf, "estimators_", None)
    if estimators is not None:
        return max(1, len(estimators))
    predictors = getattr(clf, "_predictors", None)
    if predictors:
        return max(1, sum(len(stage) for stage in predictors))
    return 1


def weights_summary(clf, n_features: int, model_sha256: str | None = None) -> dict:
    """R73 ``fitted.weights_summary``: params/layers/feature dimensions."""
    classes = [str(c) for c in getattr(clf, "classes_", [])]
    return {
        "model_class": type(clf).__name__,
        "n_params": _n_params(clf),
        "n_layers": _n_layers(clf),
        "feature_dim": int(n_features),
        "n_features_in": int(getattr(clf, "n_features_in_", n_features) or n_features),
        "n_classes": len(classes),
        "classes": classes,
        "weights_sha256": model_sha256,
        "params": _jsonable(getattr(clf, "get_params", lambda: {})() or {}),
    }


def _method_tools(best: Plan, spec: BuildSpec) -> list[dict]:
    """R73 ``method.tools`` entries with id/version/sha256/params."""
    return [
        tool_ref("feature", best.features, params=best.feature_params),
        tool_ref("classifier", best.classifier, params=best.classifier_params),
        tool_ref("metric", "balanced_accuracy"),
    ]


def _preprocessing_tools(spec: PreprocessSpec) -> list[dict]:
    tools = []
    if spec.bandpass:
        tools.append(tool_ref("preprocessing", "bandpass"))
    if spec.notch:
        tools.append(tool_ref("preprocessing", "notch"))
    if spec.resample_hz:
        tools.append(tool_ref("preprocessing", "resample"))
    if spec.window_s:
        tools.append(tool_ref("preprocessing", "window"))
    if spec.channels:
        tools.append(tool_ref("preprocessing", "channel_select"))
    if spec.derive:
        tools.append(tool_ref("preprocessing", "channel_derive"))
    return tools


def _provenance(spec: BuildSpec, *, out_dir: Path | None = None,
                version: str | None = None, tools: list[dict] | None = None) -> dict:
    prov = {
        "build_config": {
            "name": spec.name,
            "asset_class": spec.asset_class,
            "seed": spec.seed,
            "plans": [
                {"id": p.id, "features": p.features, "feature_params": p.feature_params,
                 "classifier": p.classifier, "classifier_params": p.classifier_params}
                for p in spec.default_plans()
            ],
            "preprocessing": spec.preprocessing.to_dict(),
            "adaptation": dict(spec.adaptation or {"kind": "none"}),
        },
        "code_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset_version": version or "1.0.0",
        "version_suffix": version_suffix(out_dir) if out_dir is not None else "",
        "tool_versions": {str(t.get("id")): t.get("sha256") for t in (tools or [])},
        "python_version": platform.python_version(),
        "platform": sys.platform,
    }
    for key, value in (spec.provenance or {}).items():
        if value is not None:
            prov[key] = value
    return prov


def _unit_kind(dataset: Dataset, spec: BuildSpec) -> str:
    mapping = spec.preprocessing.unit_mapping or (getattr(dataset, "unit_mapping", None) or {})
    unit = mapping.get("unit") if isinstance(mapping, dict) else None
    if unit and unit != "auto":
        return str(unit)
    if dataset.source_format in ("array_npz", "array_npy"):
        return "trial"
    if dataset.source_format == "preprocessed":
        return "window"
    return "recording"


def _write_asset(out_dir: Path, asset: dict) -> Path:
    body = {k: v for k, v in asset.items() if k != "hashes"}
    asset.setdefault("hashes", {})["asset_sha256"] = sha256_canonical(body)
    return write_json_atomic(out_dir / "asset.json", asset)


def _full_asset(
    *,
    spec: BuildSpec,
    best: Plan,
    clf,
    n_features: int,
    out_dir: Path,
    metrics: dict,
    sfreq: float,
    dataset: Dataset,
    validation_protocol: str,
    validation_extra: dict,
    adaptation: dict | None = None,
    model_file: str = "model.joblib",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / model_file
    joblib.dump(clf, model_path)
    model_sha = sha256_file(model_path)
    classes = [str(c) for c in clf.classes_]
    # R58: display names are metadata only; class codes remain the training labels.
    display = {str(c): str((spec.label_display or {}).get(str(c), c)) for c in classes}
    version = asset_version(out_dir)
    tools = _method_tools(best, spec)
    asset = {
        "schema_version": "asa.asset/v1",
        "asset_id": spec.name,
        "name": spec.name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset_class": spec.asset_class or "full",
        "task": {
            "labels": display,
            "unit": _unit_kind(dataset, spec),
            "source_format": dataset.source_format,
        },
        "method": {
            "features": best.features,
            "feature_params": best.feature_params,
            "feature_dim": int(n_features),
            "classifier": best.classifier,
            "classifier_params": best.classifier_params,
            "tools": tools,
            "decode_plan": {"plan_id": best.id, "dev_cv_ba": None},
        },
        "preprocessing": {"spec": spec.preprocessing.to_dict(),
                          "tools": _preprocessing_tools(spec.preprocessing)},
        "fitted": {"model_file": model_file, "model_sha256": model_sha,
                   "weights_sha256": model_sha,
                   "n_features": int(n_features),
                   "weights_summary": weights_summary(clf, int(n_features), model_sha)},
        "compat": {
            "sampling_rate_hz": sfreq,
            "window_s": spec.preprocessing.window_s,
            "step_s": spec.preprocessing.step_s,
            "unit": _unit_kind(dataset, spec),
            "channels": list(dataset.channels or []),
            "input": ("preprocessed" if dataset.source_format == "preprocessed"
                      else "raw_eeg"),
            "raw_eeg": dataset.source_format != "preprocessed",
            "feature_dim": int(n_features),
        },
        "adaptation": adaptation or {"kind": "none"},
        "validation": {"protocol": validation_protocol, "evaluation_kind": validation_extra.pop("evaluation_kind", "holdout"),
                       "metrics": metrics, **validation_extra},
        "provenance": _provenance(spec, out_dir=out_dir, version=version, tools=tools),
    }
    return asset


def build_asset(
    train: Dataset,
    val: Dataset,
    out_dir: str | Path,
    spec: BuildSpec,
) -> dict:
    """Holdout build: select plan by inner CV on train, report dev/val metrics."""
    plans = spec.default_plans()
    blocks, labels, subjects, sfreq = _unit_windows(train, spec.preprocessing)
    val_blocks, val_labels, val_subjects, _ = _unit_windows(val, spec.preprocessing)

    best, best_ba = _select_best_plan(plans, blocks, labels, subjects, sfreq, spec.seed)
    Xtr, ytr = _pool(blocks, labels, range(len(blocks)))
    Ftr = extract_features(Xtr, sfreq, best.features, best.feature_params)
    clf = make_classifier(best.classifier, best.classifier_params)
    clf.fit(Ftr, ytr)

    preds, trues, groups, probs = [], [], [], []
    for i, unit in enumerate(val.units):
        Fv = extract_features(val_blocks[i], sfreq, best.features, best.feature_params)
        p = clf.predict_proba(Fv).mean(axis=0)
        probs.append(p)
        preds.append(clf.classes_[p.argmax()])
        trues.append(str(unit.label))
        groups.append(unit.subject)
    classes = [str(c) for c in clf.classes_]
    metrics = compute_metrics(np.array(trues), np.array(preds), np.vstack(probs), classes,
                              np.array(groups), seed=spec.seed,
                              unit=spec.metrics_unit or _unit_kind(train, spec))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adaptation, _ = prepare_asset_adaptation(spec.adaptation, Ftr, out_dir)
    asset = _full_asset(
        spec=spec, best=best, clf=clf, n_features=int(Ftr.shape[1]), out_dir=out_dir,
        metrics=metrics, sfreq=sfreq, dataset=train,
        validation_protocol="holdout",
        validation_extra={"evaluation_kind": "holdout", "val_reuse": True,
                          "selection": "dev inner-CV on train"},
        adaptation=adaptation,
    )
    asset["method"]["decode_plan"]["dev_cv_ba"] = best_ba
    _write_asset(out_dir, asset)
    return {"asset_path": str(out_dir / "asset.json"), "plan": best.id,
            "dev_cv_ba": best_ba, "metrics": metrics, "validation_protocol": "holdout",
            "asset_class": asset["asset_class"]}


def _dataset_by_record_ids(dataset: Dataset, ids: list[str]) -> Dataset:
    by_id = {str(u.unit_id): u for u in dataset.units}
    missing = [str(i) for i in ids if str(i) not in by_id]
    if missing:
        raise AsaError("F-210", f"split plan references units missing from the dataset: {missing[:5]}",
                       {"reason": "SPLIT_INFEASIBLE", "missing": missing[:10]})
    return Dataset(
        units=[by_id[str(i)] for i in ids],
        source_format=dataset.source_format,
        sfreq=dataset.sfreq,
        channels=dataset.channels,
        classes=dataset.classes,
        label_map=dataset.label_map,
        unit_mapping=dataset.unit_mapping,
    )


def build_asset_from_split_plan(
    dataset: Dataset,
    split_plan,
    out_dir: str | Path,
    spec: BuildSpec,
) -> dict:
    """Build from a frozen split plan: holdout folds or kfold/LOSO OOF (R33)."""
    from .split_plan import verify_split_plan

    plan = verify_split_plan(split_plan)
    provenance = dict(spec.provenance or {})
    provenance.setdefault("split_sha256", plan.get("sha256"))
    provenance.setdefault("records_sha256", plan.get("records_sha256"))
    provenance.setdefault("split_mode", plan.get("mode"))
    provenance.setdefault("evaluation_kind", plan.get("evaluation_kind"))
    spec = replace(spec, provenance=provenance)

    folds = plan.get("folds") or []
    if not folds:
        raise AsaError("F-030", "split plan has no folds", {"reason": "SPLIT_INFEASIBLE"})

    if plan.get("evaluation_kind") == "holdout":
        fold = folds[0]
        train = _dataset_by_record_ids(dataset, fold["train"]["record_ids"])
        val = _dataset_by_record_ids(dataset, fold["eval"]["record_ids"])
        return build_asset(train, val, out_dir, spec)

    blocks, labels, subjects, sfreq = _unit_windows(dataset, spec.preprocessing)
    units = list(dataset.units)
    index = {str(u.unit_id): i for i, u in enumerate(units)}
    best, best_ba = _select_best_plan(spec.default_plans(), blocks, labels, subjects, sfreq, spec.seed)

    oof_true, oof_pred, oof_groups, oof_proba = [], [], [], []
    fold_metrics = []
    fold_classes: list[str] | None = None
    for fold in folds:
        tr = [index[str(r)] for r in fold["train"]["record_ids"]]
        ev = [index[str(r)] for r in fold["eval"]["record_ids"]]
        Xtr, ytr = _pool(blocks, labels, tr)
        Ftr = extract_features(Xtr, sfreq, best.features, best.feature_params)
        clf = make_classifier(best.classifier, best.classifier_params)
        clf.fit(Ftr, ytr)
        if fold_classes is None:
            fold_classes = [str(c) for c in clf.classes_]
        preds, trues, groups, probs = [], [], [], []
        for i in ev:
            Fi = extract_features(blocks[i], sfreq, best.features, best.feature_params)
            p = clf.predict_proba(Fi).mean(axis=0)
            probs.append(p)
            preds.append(clf.classes_[p.argmax()])
            trues.append(labels[i])
            groups.append(subjects[i])
        fold_metrics.append({
            "fold": int(fold["fold"]),
            "n_eval_records": len(ev),
            "balanced_accuracy": compute_metrics(
                np.array(trues), np.array(preds), np.vstack(probs),
                [str(c) for c in clf.classes_], np.array(groups), seed=spec.seed,
                unit=spec.metrics_unit or _unit_kind(dataset, spec),
            )["balanced_accuracy"],
        })
        oof_true.extend(trues)
        oof_pred.extend(preds)
        oof_groups.extend(groups)
        oof_proba.extend(probs)
    metrics = compute_metrics(np.array(oof_true), np.array(oof_pred), np.vstack(oof_proba),
                              fold_classes or [], np.array(oof_groups), seed=spec.seed,
                              unit=spec.metrics_unit or _unit_kind(dataset, spec))

    # Deployment model: refit the selected plan on all labelled data (R33 §2).
    Xall, yall = _pool(blocks, labels, range(len(blocks)))
    Fall = extract_features(Xall, sfreq, best.features, best.feature_params)
    final_clf = make_classifier(best.classifier, best.classifier_params)
    final_clf.fit(Fall, yall)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adaptation, _ = prepare_asset_adaptation(spec.adaptation, Fall, out_dir)
    asset = _full_asset(
        spec=spec, best=best, clf=final_clf, n_features=int(Fall.shape[1]), out_dir=out_dir,
        metrics=metrics, sfreq=sfreq, dataset=dataset,
        validation_protocol="oof",
        validation_extra={"evaluation_kind": "cross_validation", "n_folds": len(folds),
                          "fold_metrics": fold_metrics,
                          "selection": "dev inner-CV; OOF report; refit on all data"},
        adaptation=adaptation,
    )
    asset["method"]["decode_plan"]["dev_cv_ba"] = best_ba
    _write_asset(out_dir, asset)
    return {"asset_path": str(out_dir / "asset.json"), "plan": best.id,
            "dev_cv_ba": best_ba, "metrics": metrics, "validation_protocol": "oof",
            "n_folds": len(folds), "asset_class": asset["asset_class"]}


def build_asset_manual(
    train_path,
    val_path,
    out_dir: str | Path,
    spec: BuildSpec,
    *,
    labels: dict[str, str] | None = None,
    unit_mapping=None,
    provenance: dict | None = None,
) -> dict:
    """Manual two-path entry point (R37/R66): user picks train and val roots."""
    from .split import manual_train_val

    train, val = manual_train_val(train_path, val_path, labels=labels, unit_mapping=unit_mapping)
    if provenance:
        spec = replace(spec, provenance={**(spec.provenance or {}), **provenance})
    return build_asset(train, val, out_dir, spec)


def build_preprocessing_asset(
    spec: PreprocessSpec,
    out_dir: str | Path,
    *,
    name: str | None = None,
    provenance: dict | None = None,
    compat: dict | None = None,
    source_sha256: str | None = None,
) -> dict:
    """Write a ``preprocessing``-class asset (R34: exportable on its own)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or out_dir.name
    version = asset_version(out_dir)
    tools = _preprocessing_tools(spec)
    prov = _provenance(BuildSpec(name=name, preprocessing=spec,
                                 asset_class="preprocessing"),
                       out_dir=out_dir, version=version, tools=tools)
    prov.update({k: v for k, v in (provenance or {}).items() if v is not None})
    if source_sha256:
        prov["source_sha256"] = source_sha256
    asset = {
        "schema_version": "asa.asset/v1",
        "asset_id": name,
        "name": name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset_class": "preprocessing",
        "task": {"labels": {}, "unit": (spec.unit_mapping or {}).get("unit", "auto")},
        "method": {"features": [], "feature_params": {}, "tools": tools},
        "preprocessing": {"spec": spec.to_dict(), "spec_sha256": sha256_canonical(spec.to_dict())},
        "fitted": None,
        "compat": compat or {
            "sampling_rate_hz": spec.resample_hz,
            "window_s": spec.window_s,
            "step_s": spec.step_s,
            "unit": (spec.unit_mapping or {}).get("unit", "auto"),
            "input": "raw_eeg",
            "raw_eeg": True,
        },
        "adaptation": {"kind": "none"},
        "validation": {"protocol": "preprocessing_only", "metrics": {}},
        "provenance": prov,
    }
    path = _write_asset(out_dir, asset)
    return {"asset_path": str(path), "asset_id": name, "asset_class": "preprocessing"}
