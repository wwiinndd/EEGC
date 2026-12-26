#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""arm_f_ref.py — S1 共同骨架 + 臂 F 的确定性参考实现（F-ref）

范围：
  - 读 S1 子集 manifest（3 被试 / 1,200 trial / 3 通道 / 2 类）
  - 外层 3 折 LOSO；内层 2 折（训练被试之间）选 plan
  - 候选 = 3 band × 3 feature family × 2 classifier = 18 个封闭 plan
  - 输出 splits.json / predictions.jsonl / metrics.json / report.json / meta.json / transcript.jsonl

这不是完整臂 F（agent 选 plan），而是 M1 的确定性参考实现；meta.arm.id = F-ref。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402
from primitives import BANDS, CLASSIFIERS, FEATURE_FAMILIES, bandpass_epochs, fit_predict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASS_TO_INT = {"left_hand": 0, "right_hand": 1}
INT_TO_CLASS = {v: k for k, v in CLASS_TO_INT.items()}
SFREQ = 250.0
PLANS = [(band, fam, clf) for band in BANDS for fam in FEATURE_FAMILIES for clf in CLASSIFIERS]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_subset(manifest_path: Path, class_names: list[str] | None = None):
    if class_names is None:
        class_names = ["left_hand", "right_hand"]
    class_to_int = {name: i for i, name in enumerate(class_names)}
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    src = m["source"]
    for key in ("x", "labels", "meta"):
        path = Path(src[key]["path"])
        actual = sha256_file(path)
        if actual != src[key]["sha256"]:
            raise SystemExit(f"source.{key} sha256 不符：{path}")
    X = np.load(src["x"]["path"], mmap_mode=None)
    labels = np.load(src["labels"]["path"])
    rows = list(csv.DictReader(open(src["meta"]["path"], encoding="utf-8")))

    idx: list[int] = []
    subject: list[str] = []
    session: list[str] = []
    for rec in m["records"]:
        a, b = rec["row_start"], rec["row_end"]
        for r in range(a, b + 1):
            idx.append(r)
            subject.append(rec["subject_id"])
            session.append(rec["session"])
    if len(idx) != m["totals"]["n_trials"]:
        raise SystemExit("manifest 行数与 totals.n_trials 不一致")

    Xs = np.asarray(X[idx], dtype=np.float64)
    y_str = np.asarray(labels[idx])
    unknown = sorted(set(map(str, y_str)) - set(class_to_int))
    if unknown:
        raise SystemExit(f"未知标签：{unknown}（class_names={class_names}）")
    y = np.asarray([class_to_int[str(s)] for s in y_str], dtype=int)
    subjects = np.asarray(subject)
    sessions = np.asarray(session)
    trial_ids = np.asarray([f"{s}:{r}" for s, r in zip(subjects, idx)])
    return m, Xs, y, y_str, subjects, sessions, trial_ids, idx


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for c in np.unique(y_true):
        mask = y_true == c
        recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls))


def build_splits(subjects, sessions, trial_ids, idx, X):
    folds = []
    subject_order = sorted(set(subjects.tolist()))
    fold_of = {}
    for fold, test_subject in enumerate(subject_order, 1):
        train_subjects = [s for s in subject_order if s != test_subject]
        folds.append({"fold": fold, "train_subjects": train_subjects, "test_subjects": [test_subject]})
        for tid in trial_ids[subjects == test_subject]:
            fold_of[str(tid)] = fold

    trials = []
    for i, tid in enumerate(trial_ids):
        digest = hashlib.sha256(np.ascontiguousarray(X[i], dtype="<f8").tobytes()).hexdigest()
        trials.append({
            "trial_id": str(tid),
            "subject_id": str(subjects[i]),
            "session": str(sessions[i]),
            "source_row": int(idx[i]),
            "fold": int(fold_of[str(tid)]),
            "input_digest": digest,
        })
    core = {
        "split_unit": ["subject_id"],
        "scheme": "leave_one_group_out",
        "folds": folds,
        "trials": trials,
    }
    core["split_manifest_hash"] = sha256_json(core)
    return core


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S1 F-ref 最小冒烟")
    ap.add_argument("--manifest", default="data/subsets/smoke-bnci2014-004-s3.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 dataset_task_map 读取（缺字段报错）")
    ap.add_argument("--labels", default=None, help="逗号分隔标签顺序；省略时从 dataset_task_map 读取")
    args = ap.parse_args(argv)

    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    labels, labels_source = resolve_label_space(Path(args.manifest), args.labels)

    t0 = time.time()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"输出目录已存在，拒绝覆盖：{out}（换一个 run_id 或手动删除）")
    out.mkdir(parents=True)

    m, X, y, y_str, subjects, sessions, trial_ids, idx = load_subset(
        Path(args.manifest), class_names=labels
    )
    splits = build_splits(subjects, sessions, trial_ids, idx, X)
    split_digest = splits["split_manifest_hash"]
    write_json(out / "splits.json", splits)

    filtered = {band: bandpass_epochs(X, sfreq, BANDS[band]) for band in BANDS}
    subject_order = sorted(set(subjects.tolist()))
    predictions = []
    fold_records = []
    fit_calls = 0
    failures = 0

    for fold, test_subject in enumerate(subject_order, 1):
        train_mask = subjects != test_subject
        test_mask = subjects == test_subject
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        inner_subjects = sorted(set(subjects[train_idx].tolist()))

        plan_scores = []
        for plan_idx, (band, family, clf) in enumerate(PLANS):
            fold_scores = []
            for val_subject in inner_subjects:
                inner_train = train_idx[subjects[train_idx] != val_subject]
                inner_val = train_idx[subjects[train_idx] == val_subject]
                if len(inner_train) == 0 or len(inner_val) == 0:
                    continue
                try:
                    y_hat, _ = fit_predict(family, clf, filtered[band][inner_train], y[inner_train], filtered[band][inner_val])
                    fit_calls += 1
                    fold_scores.append(balanced_accuracy(y[inner_val], y_hat))
                except Exception:  # noqa: BLE001
                    failures += 1
            score = float(np.mean(fold_scores)) if fold_scores else -1.0
            plan_scores.append({"plan_idx": plan_idx, "band": band, "family": family, "classifier": clf,
                                "inner_ba": score, "n_inner": len(fold_scores)})
        best = max(plan_scores, key=lambda p: (p["inner_ba"], -p["plan_idx"]))
        band = best["band"]
        family = best["family"]
        clf = best["classifier"]
        y_hat, conf = fit_predict(family, clf, filtered[band][train_idx], y[train_idx], filtered[band][test_idx])
        fit_calls += 1
        fold_ba = balanced_accuracy(y[test_idx], y_hat)
        fold_records.append({
            "fold": fold,
            "test_subject": test_subject,
            "train_subjects": inner_subjects,
            "selected_plan": {"band": band, "family": family, "classifier": clf},
            "inner_ba": best["inner_ba"],
            "outer_ba": fold_ba,
            "n_test": int(len(test_idx)),
        })

        for j, local in enumerate(test_idx):
            predictions.append({
                "trial_id": str(trial_ids[local]),
                "subject_id": str(subjects[local]),
                "recording_id": f"rec{int(sessions[local][0]) + 1:02d}",
                "session": str(sessions[local]),
                "fold": fold,
                "y_true": labels[int(y[local])],
                "y_pred": labels[int(y_hat[j])],
                "score": float(conf[j]),
                "confidence": float(conf[j]),
                "decided": True,
                "split_digest": split_digest,
                "arm_id": "F-ref",
            })

    # 预测只追加：按 fold 顺序写出
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row in predictions:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    y_true = np.asarray([CLASS_TO_INT[p["y_true"]] for p in predictions])
    y_pred = np.asarray([CLASS_TO_INT[p["y_pred"]] for p in predictions])
    pooled_ba = balanced_accuracy(y_true, y_pred)
    per_subject = {}
    for s in subject_order:
        mask = np.asarray([p["subject_id"] == s for p in predictions])
        per_subject[s] = balanced_accuracy(y_true[mask], y_pred[mask])
    subject_mean_ba = float(np.mean(list(per_subject.values())))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=[0, 1]))
    coverage = float(np.mean([p["decided"] for p in predictions]))

    metrics = [
        {"name": "balanced_accuracy", "value": pooled_ba},
        {"name": "balanced_accuracy_subject_mean", "value": subject_mean_ba},
        {"name": "macro_f1", "value": macro_f1},
        {"name": "coverage", "value": coverage},
    ]
    report = {
        "smoke": True,
        "dataset_id": m.get("dataset_id"),
        "subset_id": m.get("subset_id"),
        "n_trials": len(predictions),
        "n_subjects": len(subject_order),
        "n_classes": len(labels),
        "labels": labels,
        "chance_level": 1.0 / len(labels),
        "metrics": metrics,
        "per_subject": per_subject,
        "per_fold": fold_records,
        "note": f"{len(subject_order)} subjects; directional smoke, no significance claim",
    }
    write_json(out / "report.json", report)

    wall = round(time.time() - t0, 2)
    metrics_json = {
        "run_id": out.name,
        "wall_clock_s": wall,
        "n_predictions": len(predictions),
        "n_planned_fits": len(PLANS) * 2 * 3 + 3,
        "n_fit_calls": fit_calls,
        "n_failures": failures,
        "selected_plans": fold_records,
        "seed": args.seed,
    }
    write_json(out / "metrics.json", metrics_json)

    meta = {
        "run_id": out.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "smoke": True,
        "trace_mode": "python_reference",
        "trace_note": "minimal python-reference events; no dsh session; not contract-complete",
        "dataset": {
            "dataset_id": m.get("dataset_id"),
            "subset_id": m.get("subset_id"),
            "n_trials": len(predictions),
            "n_subjects": len(subject_order),
            "channels": int(X.shape[1]),
            "sampling_rate_hz": sfreq,
            "sampling_rate_source": sfreq_source,
        },
        "task_family": "eeg_decode",
        "n_classes": len(labels),
        "labels": labels,
        "labels_source": labels_source,
        "arm": {
            "id": "F-ref",
            "decision_rule_source": "frozen_primitives",
            "note": "deterministic reference implementation; not agent-selected",
        },
        "evaluation": {
            "split_unit": ["subject_id"],
            "scheme": "leave_one_group_out",
            "split_manifest_hash": split_digest,
            "primary_metric": "balanced_accuracy",
            "chance_level": 0.5,
            "n_folds": len(subject_order),
        },
        "harness": {
            "tool_mode": "native",
            "llm_calls": 0,
            "python": platform.python_version(),
            "numpy": numpy_version(),
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "note": "python-only reference; no dsh session",
        },
        "budget": {"max_tool_calls": 0, "max_llm_tokens_total": 0, "max_wall_clock_min": 30},
        "seed": args.seed,
        "code": {
            "script": str(Path(__file__).relative_to(ROOT)),
            "script_sha256": sha256_file(Path(__file__)),
            "primitives_sha256": sha256_file(Path(__file__).parent / "primitives.py"),
        },
    }
    write_json(out / "meta.json", meta)

    transcript = [
        {"turn": 0, "seq": 1, "at": meta["created_at"], "kind": "message", "role": "ANALAgent",
         "visible_to": [], "session_id": None, "text": "load S1 manifest; build LOSO splits"},
    ]
    for fr in fold_records:
        transcript.append({
            "turn": 0, "seq": len(transcript) + 1, "at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "kind": "aggregate", "role": "ANALAgent", "visible_to": [], "session_id": None,
            "fold": fr["fold"], "selected_plan": fr["selected_plan"], "outer_ba": fr["outer_ba"],
        })
    with open(out / "transcript.jsonl", "w", encoding="utf-8") as fh:
        for row in transcript:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    (out / "run.log").write_text(
        "\n".join([
            f"run_id: {out.name}",
            f"n_trials: {len(predictions)}",
            f"balanced_accuracy: {pooled_ba:.4f}",
            f"balanced_accuracy_subject_mean: {subject_mean_ba:.4f}",
            f"macro_f1: {macro_f1:.4f}",
            f"coverage: {coverage:.4f}",
            f"wall_clock_s: {wall}",
            f"fit_calls: {fit_calls} failures: {failures}",
        ]) + "\n", encoding="utf-8")

    print(json.dumps({
        "run_id": out.name, "n_trials": len(predictions), "balanced_accuracy": pooled_ba,
        "balanced_accuracy_subject_mean": subject_mean_ba, "macro_f1": macro_f1,
        "coverage": coverage, "wall_clock_s": wall, "fit_calls": fit_calls, "failures": failures,
    }, ensure_ascii=False))
    return 0


def numpy_version() -> str:
    import numpy as _np
    return _np.__version__


if __name__ == "__main__":
    raise SystemExit(main())
