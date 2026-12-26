#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""select_plan.py — 臂 F 的 A 方案：预计算 inner-CV selection report

对一个 outer fold，在 **训练被试的 inner LOSO** 上评估 18 个封闭 plan，
写 `selection_report/v1`。**不读测试折，不选 plan，只给证据**。

用法：
    .venv-analysis/bin/python pipelines/select_plan.py \
      --manifest data/subsets/smoke-bnci2014-004-s3.json \
      --split runs/<id>/splits.json \
      --outer-fold 1 \
      --out runs/<id>/selection_report.fold-1.json

agent 随后读报告并写 `decode_plan/v1`；编排器校验后执行 plan。
"""
from __future__ import annotations

import argparse
import hashlib
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_f_ref import PLANS, balanced_accuracy, load_subset  # noqa: E402
from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402
from primitives import BANDS, CLASSIFIERS, FEATURE_FAMILIES, bandpass_epochs, fit_predict  # noqa: E402
from primitives import bandpower_multiband_features, fit_predict_features  # noqa: E402
from candidate_space import load_space as load_candidate_space, plans_tuples, report_dict as space_report_dict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())


def candidate_space() -> dict:
    return {
        "bands": {name: list(range_hz) for name, range_hz in BANDS.items()},
        "feature_families": list(FEATURE_FAMILIES),
        "classifiers": list(CLASSIFIERS),
        "n_plans": len(PLANS),
    }


def plan_steps(band: str, family: str, clf: str, bands_map: dict | None = None) -> list[dict]:
    bands_map = bands_map or {k: list(v) for k, v in BANDS.items()}
    if band == "raw":
        steps = []
    else:
        steps = [
            {"primitive_id": "bandpass", "params": {"band": band, "range_hz": list(bands_map[band])}},
        ]
    if family == "csp":
        steps.append({"primitive_id": "csp", "params": {"n_components": 1}})
    else:
        steps.append({"primitive_id": family, "params": {}})
    if clf == "lda":
        steps.append({"primitive_id": "lda", "params": {"shrinkage": "auto"}})
    else:
        steps.append({"primitive_id": "logreg", "params": {"C": 1.0}})
    return steps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="F selection report（inner-CV，不读测试折）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--outer-fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 dataset_task_map 读取（缺字段报错）")
    ap.add_argument("--labels", default=None, help="逗号分隔标签顺序；省略时从 dataset_task_map 读取")
    ap.add_argument("--space", default=None,
                    help="任务级候选空间 YAML（26-task-design §4）；省略时用 2026-11-04 全局空间")
    ap.add_argument("--train-all", action="store_true",
                    help="用 manifest 的全部被试做训练（跨 manifest E-test 用）；忽略 split 的 train/test 划分")
    ap.add_argument("--subject-zscore", action="store_true",
                    help="F-adapt：特征提取后按被试做 z-score（无标签；transductive）")
    ap.add_argument("--float32", action="store_true",
                    help="带通缓存用 float32（省一半内存；大 trial×ch×samples 数据集建议开）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    labels, labels_source = resolve_label_space(Path(args.manifest), args.labels)

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}（加 --overwrite 或换路径）")

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    fold = next((f for f in split["folds"] if int(f["fold"]) == args.outer_fold), None)
    if fold is None:
        raise SystemExit(f"split 中没有 outer fold {args.outer_fold}")

    m, X, y, y_str, subjects, sessions, trial_ids, idx = load_subset(
        Path(args.manifest), class_names=labels
    )
    subject_arr = np.asarray(subjects)
    all_subjects = sorted(set(map(str, subject_arr.tolist())))

    if args.train_all:
        # 跨 manifest E-test：本 manifest 的全部被试都是训练集；测试折在另一个 manifest。
        # split 只提供 outer_fold / split_manifest_hash 与阶段元数据，不参与训练集选择。
        train_subjects = set(all_subjects)
        test_subjects: set[str] = set()
        train_idx = np.arange(len(subject_arr))
        test_idx = np.asarray([], dtype=int)
    else:
        train_subjects = set(fold["train_subjects"])
        test_subjects = set(fold["test_subjects"])
        if train_subjects & test_subjects:
            raise SystemExit("split 非法：train/test 被试重叠")
        if not test_subjects <= set(all_subjects):
            raise SystemExit(f"split 的 test_subjects 不在 manifest：{sorted(test_subjects - set(all_subjects))}")
        train_idx = np.where(np.isin(subject_arr, sorted(train_subjects)))[0]
        test_idx = np.where(np.isin(subject_arr, sorted(test_subjects)))[0]
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise SystemExit("train/test 为空")
        if set(subject_arr[test_idx].tolist()) & train_subjects:
            raise SystemExit("测试被试混入训练集")
    if len(train_idx) == 0:
        raise SystemExit("train 为空")

    inner_subjects = sorted(set(subject_arr[train_idx].tolist()))
    if not inner_subjects:
        raise SystemExit("inner subjects 为空")

    space = load_candidate_space(args.space) if args.space else None
    if args.float32:
        X = X.astype(np.float32, copy=False)
    if space is None:
        plan_list = list(PLANS)
        bands_map = {k: list(v) for k, v in BANDS.items()}
    else:
        plan_list = plans_tuples(space)
        bands_map = space["bands"]
    multiband = (bandpower_multiband_features(X, sfreq)
                 if any(f == "bandpower5" for _, f, _ in plan_list) else None)
    candidates = [None] * len(plan_list)
    failures_total = 0
    by_band: dict = {}
    for idx, (band, family, clf) in enumerate(plan_list):
        by_band.setdefault(band, []).append((idx, band, family, clf))
    for band, plans in by_band.items():
        if band == "raw":
            filt = None
        else:
            filt = bandpass_epochs(X, sfreq, tuple(bands_map[band]))
            if args.float32:
                filt = filt.astype(np.float32, copy=False)
        for plan_idx, band, family, clf in plans:
            inner_scores: list[float] = []
            failures: list[dict] = []
            n_decided = 0
            n_total = 0
            for val_subject in inner_subjects:
                inner_train = train_idx[subject_arr[train_idx] != val_subject]
                inner_val = train_idx[subject_arr[train_idx] == val_subject]
                if len(inner_train) == 0 or len(inner_val) == 0:
                    failures.append({"val_subject": val_subject, "reason": "empty_inner_fold"})
                    continue
                try:
                    if family == "bandpower5":
                        F_tr, F_va = multiband[inner_train], multiband[inner_val]
                        if args.subject_zscore:
                            from primitives import zscore_by_subject
                            F_tr = zscore_by_subject(F_tr, subject_arr[inner_train])
                            F_va = zscore_by_subject(F_va, subject_arr[inner_val])
                        y_hat, _ = fit_predict_features(F_tr, y[inner_train], F_va, clf)
                    else:
                        y_hat, _ = fit_predict(
                            family, clf,
                            filt[inner_train], y[inner_train],
                            filt[inner_val],
                            subject_ids_train=subject_arr[inner_train],
                            subject_ids_test=subject_arr[inner_val],
                            subject_zscore=args.subject_zscore,
                            sfreq=sfreq,
                        )
                except Exception as exc:  # noqa: BLE001
                    failures.append({"val_subject": val_subject, "reason": f"{type(exc).__name__}: {exc}"})
                    continue
                n_total += len(inner_val)
                n_decided += int(np.sum(y_hat != None))  # noqa: E711
                inner_scores.append(float(balanced_accuracy(y[inner_val], y_hat)))
            valid = bool(inner_scores)
            mean_ba = float(np.mean(inner_scores)) if valid else None
            candidates[plan_idx] = {
                "plan_idx": plan_idx,
                "plan_id": f"p{plan_idx:02d}",
                "band": band,
                "feature_family": family,
                "classifier": clf,
                "steps": plan_steps(band, family, clf, bands_map),
                "inner_scores": inner_scores,
                "mean_inner_balanced_accuracy": mean_ba,
                "coverage": (n_decided / n_total) if n_total else None,
                "n_inner": len(inner_scores),
                "failures": failures,
                "valid": valid,
            }
            failures_total += len(failures)
        del filt
        gc.collect()

    # 排名：有效 plan 按 mean BA 降序，tie 用 plan_idx 升序；无效排最后
    valid_candidates = [c for c in candidates if c["valid"]]
    invalid_candidates = [c for c in candidates if not c["valid"]]
    valid_candidates.sort(key=lambda c: (-c["mean_inner_balanced_accuracy"], c["plan_idx"]))
    for rank, c in enumerate(valid_candidates, 1):
        c["rank"] = rank
    for c in invalid_candidates:
        c["rank"] = None

    report = {
        "schema": "selection_report/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "outer_fold": args.outer_fold,
        "split_manifest_hash": split.get("split_manifest_hash"),
        "split_unit": split.get("split_unit"),
        "scheme": split.get("scheme"),
        "train_subjects": sorted(train_subjects),
        "inner_scheme": "loso_subject",
        "n_inner_folds": len(inner_subjects),
        "criterion": "mean_inner_balanced_accuracy",
        "seed": args.seed,
        "candidate_space": (space_report_dict(space) if space is not None else {
            **candidate_space(),
            "hash": sha256_json(candidate_space()),
        }),
        "data": {
            "sfreq": sfreq,
            "sfreq_source": sfreq_source,
            "labels": labels,
            "labels_source": labels_source,
            "n_channels": int(X.shape[1]),
            "dataset_id": m.get("dataset_id"),
        },
        "code": {
            "train_all": bool(args.train_all),
            "subject_zscore": bool(args.subject_zscore),
            "select_plan_sha256": sha256_file(Path(__file__)),
            "primitives_sha256": sha256_file(Path(__file__).with_name("primitives.py")),
        },
        "n_candidates": len(candidates),
        "n_valid": len(valid_candidates),
        "n_failed": len(invalid_candidates),
        "failures_total": failures_total,
        "candidates": valid_candidates + invalid_candidates,
        "test_used": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(valid_candidates)}/{len(candidates)} valid, {failures_total} inner failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
