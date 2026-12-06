"""Deterministic split choice validation (S0) and frozen split plans (S1).

Design references: R37 (train/val only, kfold/LOSO are cross-validation),
R14 (S0 validates, S1 materializes and freezes; explicit modes only),
R15 (error code + short message), R17 (``split_plan.json`` frozen with sha256).

Error codes follow the existing ``F-0xx`` table (see ``docs/technical-design.md``
§19). The semantic reason from R15 is attached as ``detail["reason"]``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic

SCHEMA = "asa.split_plan/v1"
MODES = ("manual", "kfold", "loso", "holdout")
EVALUATION_KIND = {
    "manual": "holdout",
    "holdout": "holdout",
    "kfold": "cross_validation",
    "loso": "cross_validation",
}
DEFAULT_VAL_RATIO = 0.2


def _err(code: str, reason: str, message: str, **detail) -> AsaError:
    detail.setdefault("reason", reason)
    return AsaError(code, message, detail)


@dataclass
class SplitChoice:
    mode: str
    k: int | None = None
    seed: int = 0
    val_ratio: float | None = None

    @classmethod
    def from_dict(cls, obj) -> "SplitChoice":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, str):
            return cls(mode=obj)
        if not isinstance(obj, dict):
            raise _err("F-001", "SPLIT_PARAMS_INVALID", "split_choice must be an object or mode string")
        return cls(
            mode=str(obj.get("mode", "")),
            k=obj.get("k"),
            seed=int(obj.get("seed", 0) or 0),
            val_ratio=obj.get("val_ratio"),
        )

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "k": int(self.k) if self.k is not None else None,
            "seed": int(self.seed),
            "val_ratio": float(self.val_ratio) if self.val_ratio is not None else None,
        }

    def params(self) -> dict:
        if self.mode == "kfold":
            return {"k": int(self.k), "seed": int(self.seed)}
        if self.mode == "loso":
            return {"seed": int(self.seed)}
        if self.mode == "holdout":
            return {"seed": int(self.seed), "val_ratio": float(self.val_ratio)}
        return {}

    @property
    def evaluation_kind(self) -> str:
        return EVALUATION_KIND[self.mode]


def normalize_choice(choice) -> SplitChoice:
    c = SplitChoice.from_dict(choice)
    if c.mode == "traintest":
        c.mode = "holdout"
    if c.mode == "auto":
        raise _err("F-001", "SPLIT_PARAMS_INVALID", "automatic split is not supported; choose manual/kfold/loso")
    if c.mode not in MODES:
        raise _err("F-001", "SPLIT_PARAMS_INVALID",
                   f"unknown split mode {c.mode!r}; expected one of {', '.join(MODES)}")
    if c.seed is None:
        c.seed = 0
    if c.mode == "kfold":
        if c.k is None:
            raise _err("F-001", "SPLIT_PARAMS_INVALID", "kfold requires k")
        try:
            c.k = int(c.k)
        except (TypeError, ValueError) as exc:
            raise _err("F-001", "SPLIT_PARAMS_INVALID", f"k must be an integer, got {c.k!r}") from exc
    if c.mode == "holdout":
        if c.val_ratio is None:
            c.val_ratio = DEFAULT_VAL_RATIO
        try:
            c.val_ratio = float(c.val_ratio)
        except (TypeError, ValueError) as exc:
            raise _err("F-001", "SPLIT_PARAMS_INVALID", f"val_ratio must be a number, got {c.val_ratio!r}") from exc
        if not (0.0 < c.val_ratio < 1.0):
            raise _err("F-001", "SPLIT_PARAMS_INVALID", f"val_ratio must be in (0, 1), got {c.val_ratio}")
    return c


def _require_records(records: list[dict]) -> None:
    if not records:
        raise _err("F-030", "SPLIT_INFEASIBLE", "no records to split")
    seen = set()
    for r in records:
        rid = r.get("record_id")
        if not rid:
            raise _err("F-030", "SPLIT_INFEASIBLE", "record is missing record_id")
        if str(rid) in seen:
            raise _err("F-030", "SPLIT_INFEASIBLE", f"duplicate record_id: {rid}")
        seen.add(str(rid))
        if not r.get("subject"):
            raise _err("F-030", "SPLIT_INFEASIBLE", f"record {rid} is missing subject")
        if r.get("label") is None:
            raise _err("F-031", "SPLIT_CLASS_MISSING", f"record {rid} is missing label")


def _class_counts(rows: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        key = str(r.get("label"))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _subject_counts(rows: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        key = str(r.get("subject"))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _summary(records: list[dict], choice: SplitChoice) -> dict:
    classes = sorted({str(r["label"]) for r in records})
    return {
        "mode": choice.mode,
        "evaluation_kind": choice.evaluation_kind,
        "params": choice.params(),
        "n_records": len(records),
        "n_subjects": len({str(r["subject"]) for r in records}),
        "classes": classes,
        "class_counts": _class_counts(records),
        "subject_counts": _subject_counts(records),
    }


def _check_disjoint(train: list[dict], eval_: list[dict], fold_index: int) -> None:
    ids = {str(r["record_id"]) for r in train} & {str(r["record_id"]) for r in eval_}
    if ids:
        raise _err("F-032", "SPLIT_SUBJECT_OVERLAP",
                   f"fold {fold_index}: record ids appear in both train and eval",
                   record_ids=sorted(ids)[:10])
    subjects = {str(r["subject"]) for r in train} & {str(r["subject"]) for r in eval_}
    if subjects:
        raise _err("F-032", "SPLIT_SUBJECT_OVERLAP",
                   f"fold {fold_index}: subjects appear in both train and eval: {sorted(subjects)[:5]}",
                   subjects=sorted(subjects))


def _check_train_classes(train: list[dict], classes: list[str], fold_index: int) -> None:
    missing = sorted(set(classes) - {str(r["label"]) for r in train})
    if missing:
        raise _err("F-031", "SPLIT_CLASS_MISSING",
                   f"fold {fold_index}: classes missing from train: {missing}",
                   fold=fold_index, missing=missing)


def _manual_folds(records: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    train = [r for r in records if str(r.get("split")) == "train"]
    eval_ = [r for r in records if str(r.get("split")) == "val"]
    if not train or not eval_:
        raise _err("F-030", "SPLIT_EMPTY_FOLD",
                   "manual split requires records marked split=train and split=val",
                   n_train=len(train), n_val=len(eval_))
    return [(train, eval_)]


def _class_set(rows: list[dict]) -> set[str]:
    return {str(r["label"]) for r in rows}


def _holdout_folds(records: list[dict], choice: SplitChoice) -> list[tuple[list[dict], list[dict]]]:
    subjects = sorted({str(r["subject"]) for r in records})
    if len(subjects) < 2:
        raise _err("F-030", "SPLIT_INFEASIBLE",
                   f"holdout needs at least 2 subjects, got {len(subjects)}", n_subjects=len(subjects))
    classes = {str(r["label"]) for r in records}
    rng = np.random.default_rng(choice.seed)
    n_val = max(1, int(round(len(subjects) * float(choice.val_ratio))))
    n_val = min(n_val, len(subjects) - 1)
    for _ in range(100):
        order = rng.permutation(subjects)
        val_subjects = {str(s) for s in order[:n_val]}
        train = [r for r in records if str(r["subject"]) not in val_subjects]
        eval_ = [r for r in records if str(r["subject"]) in val_subjects]
        if not train or not eval_:
            continue
        if _class_set(train) != classes or _class_set(eval_) != classes:
            continue
        return [(train, eval_)]
    raise _err("F-030", "SPLIT_INFEASIBLE",
               "holdout cannot produce disjoint subjects with full class coverage; "
               "adjust val_ratio/seed or choose kfold/loso",
               n_subjects=len(subjects), val_ratio=choice.val_ratio)


def _kfold_folds(records: list[dict], choice: SplitChoice, classes: list[str]) -> list[tuple[list[dict], list[dict]]]:
    subjects = sorted({str(r["subject"]) for r in records})
    if not (2 <= int(choice.k) <= len(subjects)):
        raise _err("F-030", "SPLIT_INFEASIBLE",
                   f"k={choice.k} is invalid for {len(subjects)} subjects",
                   k=choice.k, n_subjects=len(subjects))
    rng = np.random.default_rng(choice.seed)
    k = int(choice.k)
    for _ in range(100):
        order = [str(s) for s in rng.permutation(subjects)]
        assignment = {s: i % k for i, s in enumerate(order)}
        folds: list[tuple[list[dict], list[dict]]] = []
        for fold in range(k):
            eval_ = [r for r in records if assignment[str(r["subject"])] == fold]
            train = [r for r in records if assignment[str(r["subject"])] != fold]
            if not eval_ or not train:
                continue
            if set(classes) - _class_set(train):
                continue
            folds.append((train, eval_))
        if len(folds) == k:
            return folds
    raise _err("F-031", "SPLIT_CLASS_MISSING",
               "kfold cannot cover every class in every training fold for this dataset",
               k=k, n_subjects=len(subjects), classes=classes)


def _loso_folds(records: list[dict], classes: list[str]) -> list[tuple[list[dict], list[dict]]]:
    subjects = sorted({str(r["subject"]) for r in records})
    if len(subjects) < 2:
        raise _err("F-030", "SPLIT_INFEASIBLE",
                   f"LOSO needs at least 2 subjects, got {len(subjects)}", n_subjects=len(subjects))
    folds = []
    for subject in subjects:
        eval_ = [r for r in records if str(r["subject"]) == subject]
        train = [r for r in records if str(r["subject"]) != subject]
        if not eval_ or not train:
            continue
        _check_train_classes(train, classes, len(folds))
        folds.append((train, eval_))
    if not folds:
        raise _err("F-030", "SPLIT_EMPTY_FOLD", "LOSO produced no non-empty folds")
    return folds


def _folds_for(records: list[dict], choice: SplitChoice, classes: list[str]) -> list[tuple[list[dict], list[dict]]]:
    if choice.mode == "manual":
        return _manual_folds(records)
    if choice.mode == "holdout":
        return _holdout_folds(records, choice)
    if choice.mode == "kfold":
        return _kfold_folds(records, choice, classes)
    return _loso_folds(records, classes)


def validate_split_choice(choice, records: list[dict]) -> dict:
    """S0 feasibility check; returns a summary, raises ``AsaError`` on failure."""
    choice = normalize_choice(choice)
    _require_records(records)
    classes = sorted({str(r["label"]) for r in records})
    folds = _folds_for(records, choice, classes)
    for i, (train, eval_) in enumerate(folds):
        _check_disjoint(train, eval_, i)
        _check_train_classes(train, classes, i)
        if not eval_:
            raise _err("F-030", "SPLIT_EMPTY_FOLD", f"fold {i} has no evaluation records")
    if choice.mode in ("manual", "holdout"):
        for i, (train, eval_) in enumerate(folds):
            if _class_set(train) != _class_set(eval_):
                raise _err("F-031", "SPLIT_CLASS_MISSING",
                           f"fold {i}: train/eval class sets differ",
                           fold=i, train=sorted(_class_set(train)), eval=sorted(_class_set(eval_)))
    summary = _summary(records, choice)
    summary["n_folds"] = len(folds)
    return summary


def _fold_payload(index: int, train: list[dict], eval_: list[dict]) -> dict:
    return {
        "fold": index,
        "train": {
            "n_records": len(train),
            "n_subjects": len({str(r["subject"]) for r in train}),
            "subjects": sorted({str(r["subject"]) for r in train}),
            "class_counts": _class_counts(train),
            "record_ids": [str(r["record_id"]) for r in train],
        },
        "eval": {
            "n_records": len(eval_),
            "n_subjects": len({str(r["subject"]) for r in eval_}),
            "subjects": sorted({str(r["subject"]) for r in eval_}),
            "class_counts": _class_counts(eval_),
            "record_ids": [str(r["record_id"]) for r in eval_],
        },
    }


def _payload_hash(plan: dict) -> str:
    body = {k: v for k, v in plan.items() if k != "sha256"}
    return sha256_canonical(body)


def materialize_split_plan(
    records: list[dict],
    choice,
    *,
    records_sha256: str | None = None,
) -> dict:
    """Materialize a split plan (record ids per fold) from records + choice."""
    choice = normalize_choice(choice)
    summary = validate_split_choice(choice, records)
    global_classes = sorted({str(r["label"]) for r in records})
    folds = _folds_for(records, choice, global_classes)
    plan = {
        "schema": SCHEMA,
        "mode": choice.mode,
        "evaluation_kind": choice.evaluation_kind,
        "params": choice.params(),
        "split_choice": choice.to_dict(),
        "n_records": len(records),
        "n_subjects": len({str(r["subject"]) for r in records}),
        "classes": global_classes,
        "class_counts": _class_counts(records),
        "subject_counts": _subject_counts(records),
        "n_folds": len(folds),
        "records_sha256": records_sha256 or sha256_canonical(records),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "folds": [_fold_payload(i, tr, ev) for i, (tr, ev) in enumerate(folds)],
    }
    plan["summary"] = dict(summary)
    plan["sha256"] = _payload_hash(plan)
    return plan


def verify_split_plan(plan_or_path, *, strict_sidecar: bool = True) -> dict:
    """Recompute the plan hash; raises ``F-002`` when frozen content changed."""
    path = None
    if isinstance(plan_or_path, (str, Path)):
        path = Path(plan_or_path)
        if not path.exists():
            raise AsaError("F-002", f"split plan not found: {path}", {"reason": "HASH_MISMATCH"})
        plan = json.loads(path.read_text(encoding="utf-8"))
    else:
        plan = plan_or_path
    if plan.get("schema") != SCHEMA:
        raise AsaError("F-002", f"unsupported split plan schema: {plan.get('schema')}",
                       {"reason": "HASH_MISMATCH"})
    expected = _payload_hash(plan)
    if plan.get("sha256") != expected:
        raise AsaError("F-002", "split plan hash mismatch (file was modified after freeze)",
                       {"reason": "HASH_MISMATCH", "expected": expected, "got": plan.get("sha256")})
    if path is not None and strict_sidecar:
        sidecar = path.with_name("split_plan.sha256")
        if sidecar.exists() and sidecar.read_text(encoding="utf-8").strip() != expected:
            raise AsaError("F-002", "split plan sidecar hash mismatch",
                           {"reason": "HASH_MISMATCH"})
    return plan


def save_split_plan(plan: dict, out_dir: str | Path) -> dict:
    """Freeze ``split_plan.json`` + ``split_plan.sha256`` sidecar."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = write_json_atomic(out_dir / "split_plan.json", plan)
    digest = _payload_hash(plan)
    # Re-write through verify to guarantee the file on disk matches.
    sidecar = out_dir / "split_plan.sha256"
    sidecar.write_text(digest + "\n", encoding="utf-8")
    verify_split_plan(path)
    return {"path": str(path), "sha256": digest, "sidecar": str(sidecar), "plan": plan,
            "plan_sha256": sha256_file(path)}


def materialize_and_freeze(
    records: list[dict],
    choice,
    out_dir: str | Path,
    *,
    records_sha256: str | None = None,
) -> dict:
    plan = materialize_split_plan(records, choice, records_sha256=records_sha256)
    return save_split_plan(plan, out_dir)


def select_records(records: list[dict], ids: list[str]) -> list[dict]:
    by_id = {str(r["record_id"]): r for r in records}
    missing = [str(i) for i in ids if str(i) not in by_id]
    if missing:
        raise AsaError("F-030", f"records referenced by split plan are missing: {missing[:5]}",
                       {"reason": "SPLIT_INFEASIBLE", "missing": missing[:10]})
    return [by_id[str(i)] for i in ids]


def fold_records(plan: dict, fold_index: int = 0) -> tuple[list[dict], list[dict]]:
    """Return ``(train_ids, eval_ids)`` for a fold; ids only, no labels."""
    folds = plan.get("folds") or []
    if not (0 <= fold_index < len(folds)):
        raise AsaError("F-030", f"split plan has no fold {fold_index}", {"reason": "SPLIT_INFEASIBLE"})
    fold = folds[fold_index]
    return list(fold["train"]["record_ids"]), list(fold["eval"]["record_ids"])
