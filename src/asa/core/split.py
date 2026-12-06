"""Manual train/val and subject-grouped folds (R37/R66).

``manual_train_val`` reads the two user-selected roots and validates subject
disjointness / class consistency. ``subject_folds`` and ``loso_folds`` are thin
Dataset-level adapters over :mod:`asa.core.split_plan`, so the kfold/LOSO plans
materialized by the Coordinator and the build entry points agree exactly.
"""
from __future__ import annotations

from .errors import AsaError
from .readers import Dataset, read_dataset


def manual_train_val(
    train_path,
    val_path,
    labels: dict[str, str] | None = None,
    unit_mapping=None,
) -> tuple[Dataset, Dataset]:
    train = read_dataset(train_path, labels=labels, unit_mapping=unit_mapping)
    val = read_dataset(val_path, labels=labels, unit_mapping=unit_mapping)
    if not train.units:
        raise AsaError("F-030", f"train dataset is empty: {train_path}", {"reason": "SPLIT_EMPTY_FOLD"})
    if not val.units:
        raise AsaError("F-030", f"val dataset is empty: {val_path}", {"reason": "SPLIT_EMPTY_FOLD"})
    _check_disjoint(train, val)
    _check_classes(train, val)
    return train, val


def _check_disjoint(train: Dataset, val: Dataset) -> None:
    a = {u.subject for u in train.units}
    b = {u.subject for u in val.units}
    overlap = a & b
    if overlap:
        raise AsaError("F-032", f"subject overlap between train and val: {sorted(overlap)[:5]}",
                       {"reason": "SPLIT_SUBJECT_OVERLAP", "subjects": sorted(overlap)[:10]})


def _check_classes(train: Dataset, val: Dataset) -> None:
    a = {str(u.label) for u in train.units if u.label is not None}
    b = {str(u.label) for u in val.units if u.label is not None}
    if a and b and a != b:
        raise AsaError("F-031", f"class mismatch: train={sorted(a)}, val={sorted(b)}",
                       {"reason": "SPLIT_CLASS_MISSING"})


def _subset(dataset: Dataset, units) -> Dataset:
    return Dataset(
        units=units,
        source_format=dataset.source_format,
        sfreq=dataset.sfreq,
        channels=dataset.channels,
        classes=dataset.classes,
        label_map=dataset.label_map,
        unit_mapping=dataset.unit_mapping,
    )


def _folds_from_plan(dataset: Dataset, plan: dict) -> list[tuple[Dataset, Dataset]]:
    by_id = {str(u.unit_id): u for u in dataset.units}
    folds = []
    for fold in plan["folds"]:
        tr_ids = [str(i) for i in fold["train"]["record_ids"]]
        ev_ids = [str(i) for i in fold["eval"]["record_ids"]]
        if any(i not in by_id for i in tr_ids + ev_ids):
            raise AsaError("F-030", "split plan references units outside this dataset",
                           {"reason": "SPLIT_INFEASIBLE"})
        folds.append((_subset(dataset, [by_id[i] for i in tr_ids]),
                      _subset(dataset, [by_id[i] for i in ev_ids])))
    return folds


def subject_folds(dataset: Dataset, k: int = 5, seed: int = 0) -> list[tuple[Dataset, Dataset]]:
    """Subject-grouped k-fold (deterministic given ``seed``)."""
    from .records import records_from_dataset
    from .split_plan import SplitChoice, materialize_split_plan

    records = records_from_dataset(dataset)
    try:
        plan = materialize_split_plan(records, SplitChoice(mode="kfold", k=k, seed=seed))
    except AsaError as exc:
        if exc.code == "F-030":
            raise AsaError("F-030", exc.message, exc.detail) from exc
        raise
    return _folds_from_plan(dataset, plan)


def loso_folds(dataset: Dataset) -> list[tuple[Dataset, Dataset]]:
    """Leave-one-subject-out folds (one fold per subject)."""
    from .records import records_from_dataset
    from .split_plan import SplitChoice, materialize_split_plan

    records = records_from_dataset(dataset)
    plan = materialize_split_plan(records, SplitChoice(mode="loso"))
    return _folds_from_plan(dataset, plan)
