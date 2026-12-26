#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""diagnose_f_cross_subject.py — T2 F 跨被试塌缩的机制诊断（探索性，不是官方 F 臂）。

背景：EXP-024 中，G-dev 训练的 broad/covariance/logreg 在 4 个 held-out 被试上
BA 0.4922，且每个被试的预测几乎常数化。本工具检验“被试级特征偏移”是否是主因：

  V0  无适配：训练/测试都用原始 covariance 特征（复现 EXP-024）
  V1  被试内中心化：每个被试自己的特征减均值（训练/测试各自做）
  V2  被试内 z-score：每个被试自己的特征减均值除标准差
  V3  原始信号被试内 z-score：每个被试每个通道按自身均值/标准差标准化，再带通+协方差

V1–V3 使用**测试被试的无标签特征**做归一化（transductive, unsupervised）；
这是方法变体，不是官方 E-test 结论。V0 不使用任何测试特征统计。

输出：cross_subject_diagnostics.json / .md（BA、逐被试 BA、预测常数化程度）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from arm_f_ref import balanced_accuracy, load_subset  # noqa: E402
from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402
from primitives import bandpass_epochs, covariance_features, make_classifier  # noqa: E402

BANDS = {"mu": (7.0, 12.0), "beta": (13.0, 30.0), "broad": (7.0, 30.0)}


def subject_stats(F: np.ndarray, subjects: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    stats = {}
    for s in sorted(set(map(str, subjects.tolist()))):
        m = np.asarray([str(x) == s for x in subjects])
        mu = F[m].mean(axis=0)
        sd = F[m].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        stats[s] = (mu, sd)
    return stats


def center_by_subject(F: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    stats = subject_stats(F, subjects)
    out = F.copy()
    for s, (mu, _) in stats.items():
        m = np.asarray([str(x) == s for x in subjects])
        out[m] = F[m] - mu
    return out


def zscore_by_subject(F: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    stats = subject_stats(F, subjects)
    out = F.copy()
    for s, (mu, sd) in stats.items():
        m = np.asarray([str(x) == s for x in subjects])
        out[m] = (F[m] - mu) / sd
    return out


def zscore_epochs_by_subject(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    out = X.copy()
    for s in sorted(set(map(str, subjects.tolist()))):
        m = np.asarray([str(x) == s for x in subjects])
        mu = X[m].mean(axis=(0, 2), keepdims=True)
        sd = X[m].std(axis=(0, 2), keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        out[m] = (X[m] - mu) / sd
    return out


def fit_predict_features(F_train, y_train, F_test):
    model = make_classifier("logreg")
    model.fit(F_train, y_train)
    proba = model.predict_proba(F_test)
    idx = np.argmax(proba, axis=1)
    return model.classes_[idx], proba[np.arange(len(idx)), idx]


def summarize(y_true, y_pred, subjects, classes):
    decided = np.ones(len(y_true), dtype=bool)
    ba = balanced_accuracy(y_true, y_pred)
    per_class = {}
    for c_int, c in enumerate(classes):
        m = y_true == c_int
        per_class[c] = {
            "support": int(m.sum()),
            "recall": float(np.mean(y_pred[m] == c_int)) if m.any() else None,
        }
    per_subject = {}
    for s in sorted(set(map(str, subjects.tolist()))):
        m = np.asarray([str(x) == s for x in subjects])
        ys, yp = y_true[m], y_pred[m]
        vals = []
        for c_int in range(len(classes)):
            mm = ys == c_int
            if mm.any():
                vals.append(float(np.mean(yp[mm] == c_int)))
        counts = {cls: int((yp == i).sum()) for i, cls in enumerate(classes)}
        majority = max(counts.values()) / len(yp) if len(yp) else None
        per_subject[s] = {
            "n": int(len(yp)),
            "ba": float(np.mean(vals)) if vals else None,
            "pred_counts": counts,
            "n_distinct_pred_labels": int(len({int(v) for v in yp})),
            "majority_pred_fraction": majority,
        }
    return {
        "n": int(len(y_true)),
        "balanced_accuracy": float(ba),
        "coverage": float(decided.mean()),
        "per_class": per_class,
        "per_subject": per_subject,
        "mean_majority_pred_fraction": float(
            np.mean([v["majority_pred_fraction"] for v in per_subject.values()])
        ),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T2 F 跨被试塌缩机制诊断（探索性）")
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--band", default="broad", choices=sorted(BANDS))
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    sfreq, sfreq_source = resolve_sfreq(Path(args.train_manifest), args.sfreq)
    labels, labels_source = resolve_label_space(Path(args.train_manifest), args.labels)
    test_sfreq, _ = resolve_sfreq(Path(args.test_manifest), args.sfreq)
    test_labels, _ = resolve_label_space(Path(args.test_manifest), args.labels)
    if test_sfreq != sfreq or test_labels != labels:
        raise SystemExit("train/test manifest 口径不一致")
    classes = labels

    _, X_tr, y_tr, _, subj_tr, _, _, _ = load_subset(Path(args.train_manifest), class_names=labels)
    _, X_te, y_te, _, subj_te, _, _, _ = load_subset(Path(args.test_manifest), class_names=labels)

    band = BANDS[args.band]
    Xtr_b = bandpass_epochs(X_tr, sfreq, band)
    Xte_b = bandpass_epochs(X_te, sfreq, band)
    F_tr = covariance_features(Xtr_b)
    F_te = covariance_features(Xte_b)

    variants = {}
    # V0: no adaptation
    yhat, _ = fit_predict_features(F_tr, y_tr, F_te)
    variants["V0_no_adaptation"] = summarize(y_te, yhat, subj_te, classes)

    # V1: per-subject centering
    A_tr, A_te = center_by_subject(F_tr, subj_tr), center_by_subject(F_te, subj_te)
    yhat, _ = fit_predict_features(A_tr, y_tr, A_te)
    variants["V1_subject_centering"] = summarize(y_te, yhat, subj_te, classes)

    # V2: per-subject z-score
    Z_tr, Z_te = zscore_by_subject(F_tr, subj_tr), zscore_by_subject(F_te, subj_te)
    yhat, _ = fit_predict_features(Z_tr, y_tr, Z_te)
    variants["V2_subject_zscore"] = summarize(y_te, yhat, subj_te, classes)

    # V3: per-subject raw channel z-score, then bandpass + covariance
    Xtr_z = zscore_epochs_by_subject(X_tr, subj_tr)
    Xte_z = zscore_epochs_by_subject(X_te, subj_te)
    F_tr3 = covariance_features(bandpass_epochs(Xtr_z, sfreq, band))
    F_te3 = covariance_features(bandpass_epochs(Xte_z, sfreq, band))
    yhat, _ = fit_predict_features(F_tr3, y_tr, F_te3)
    variants["V3_raw_channel_zscore"] = summarize(y_te, yhat, subj_te, classes)

    result = {
        "schema": "f_cross_subject_diagnostic/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_manifest": str(args.train_manifest),
        "test_manifest": str(args.test_manifest),
        "band": args.band,
        "feature_family": "covariance",
        "classifier": "logreg",
        "sfreq": sfreq,
        "sfreq_source": sfreq_source,
        "labels": labels,
        "labels_source": labels_source,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "uses_test_features_unlabeled": {"V1_subject_centering": True,
                                         "V2_subject_zscore": True,
                                         "V3_raw_channel_zscore": True},
        "note": "Exploratory only; V1-V3 are transductive unsupervised adaptation. "
                "Official F results remain EXP-022/EXP-024.",
        "variants": variants,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cross_subject_diagnostics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    class_names = list(next(iter(variants.values()))["per_class"].keys())
    header = " | ".join(f"{c} recall" for c in class_names)
    lines = ["# F 跨被试塌缩机制诊断（探索性）", "",
             f"train={args.train_manifest}  test={args.test_manifest}  band={args.band}", "",
             f"| variant | BA | {header} | mean subject majority | subject BA range |",
             "|---|---:" + "|---:" * len(class_names) + "|---:|---|"]
    for name, v in variants.items():
        pc = v["per_class"]
        bas = [s["ba"] for s in v["per_subject"].values() if s["ba"] is not None]
        recalls = " | ".join(f"{pc[c]['recall']:.3f}" for c in class_names)
        lines.append(
            f"| {name} | {v['balanced_accuracy']:.4f} | {recalls} | "
            f"{v['mean_majority_pred_fraction']:.3f} | "
            f"{min(bas):.3f}–{max(bas):.3f} |"
        )
    lines += ["", "> V1–V3 使用测试被试的无标签特征做归一化（transductive）；不是官方 E-test 结果。"]
    (out / "cross_subject_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/cross_subject_diagnostics.json")
    for name, v in variants.items():
        print(f"  {name}: BA={v['balanced_accuracy']:.4f} "
              f"majority={v['mean_majority_pred_fraction']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
