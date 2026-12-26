#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_nested_dev.py — TUSL 第三轮：嵌套 CV（配置选择放进内层）+ 三模型概率集成。

背景：`tusl-repeat-2026-11-17.md` 里 24 个配置在同一套患者级重复 CV 上比较，
报"最好的 bp95+SVM .6833"带选择偏差。本轮：
  1. **嵌套 CV**：外层患者级 StratifiedGroupKFold(5, seed) 只做评估；每个外层训练集内部
     再做 3 折患者级 CV 选配置（候选：bp95 上的 logreg / LDA / SVM(C=1,3,10) / 三者概率平均），
     然后用选中的配置在外层训练集上重训、预测外层 test 折 → 得到**无选择偏差**的 BA；
  2. 同样的流程对**固定配置**（bp95+SVM C=3 / bp95+logreg / bp95+LDA / 集成）各跑一次，
     报"有偏 vs 无偏"的差；
  3. 外层 seed ∈ {0,1,2}（3 个外层重复，报 mean±sd）。
约束：TUSL 全部 38 患者参与（dev），**test 组不参与**；候选集与选择规则跑前写死。
用法：`.venv/bin/python tools/tusl_nested_dev.py --out runs/<rid>/tusl_nested.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow, make_banks  # noqa: E402
from tusl_rf import BANDS  # noqa: E402

CLASSES = ["bckg", "slow", "seiz"]
OUTER_SEEDS = [0, 1, 2]
INNER_FOLDS = 3


def clf(kind: str, C: float = 3.0):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=C, gamma="scale", class_weight="balanced"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


CANDIDATES = [("logreg", 1.0), ("lda", 1.0), ("svm", 1.0), ("svm", 3.0), ("svm", 10.0)]
ENSEMBLE = "ensemble"          # logreg/LDA/SVM(C=3) 的概率平均


def proba(m, X) -> np.ndarray:
    """概率；SVC(probability=False) 用 decision_function 的 softmax 作单调代理。"""
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    d = m.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def fit_predict(kind: str, C: float, Btr, ytr, Bte) -> np.ndarray:
    if kind == ENSEMBLE:
        probs = []
        for k, c in (("logreg", 1.0), ("lda", 1.0), ("svm", 3.0)):
            probs.append(proba(clf(k, c).fit(Btr, ytr), Bte))
        return np.mean(probs, axis=0), None
    m = clf(kind, C).fit(Btr, ytr)
    return proba(m, Bte), None


def cv_score(kind: str, C: float, B, y, groups, folds) -> float:
    pred = np.empty(len(y), dtype=int)
    for tr, te in folds:
        p, _ = fit_predict(kind, C, B[tr], y[tr], B[te])
        pred[te] = p.argmax(1)
    return float(balanced_accuracy_score(y, pred))


def inner_folds(B, y, groups, seed: int):
    return list(StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True,
                                     random_state=100 + seed).split(B, y, groups))


def metrics(y, pred) -> dict:
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, pat = edf_segments(anns())
    banks = make_banks(X)
    B = banks["bp95"]
    print(f"segments {len(y)} patients {len(np.unique(pat))} bank bp95 {B.shape}", flush=True)

    out = {"schema": "tusl_nested_dev/v1",
           "scope": "TUSL 3 类 dev-only；外层患者级 CV 只评估，配置选择在内层；test 不参与",
           "protocol": {"outer": "StratifiedGroupKFold(5, shuffle, seed∈{0,1,2})",
                        "inner": f"StratifiedGroupKFold({INNER_FOLDS}) 选配置",
                        "candidates": [f"{k}(C={c})" for k, c in CANDIDATES] + [ENSEMBLE],
                        "primary_metric": "段级 BA（OOF 拼接）"},
           "nested": {}, "fixed": {}, "chosen_configs": {}}

    nested_ba = []
    fixed = {f"{k}(C={c})": [] for k, c in CANDIDATES}
    fixed[ENSEMBLE] = []
    chosen = []
    for seed in OUTER_SEEDS:
        outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                          random_state=seed).split(B, y, pat))
        pred_nested = np.empty(len(y), dtype=int)
        for tr, te in outer:
            # 内层选择（只用外层训练集）
            ifolds = inner_folds(B[tr], y[tr], pat[tr], seed)
            scores = {}
            for k, c in CANDIDATES:
                scores[f"{k}(C={c})"] = cv_score(k, c, B[tr], y[tr], pat[tr], ifolds)
            # 集成也用同样的内层折评分
            pred_i = np.empty(len(tr), dtype=int)
            for itr, ite in ifolds:
                p, _ = fit_predict(ENSEMBLE, 1.0, B[tr][itr], y[tr][itr], B[tr][ite])
                pred_i[ite] = p.argmax(1)
            scores[ENSEMBLE] = float(balanced_accuracy_score(y[tr], pred_i))
            best = max(scores.items(), key=lambda kv: kv[1])[0]
            chosen.append(best)
            if best == ENSEMBLE:
                p, _ = fit_predict(ENSEMBLE, 1.0, B[tr], y[tr], B[te])
            else:
                k, c = best.split("(C=")
                p, _ = fit_predict(k, float(c.rstrip(")")), B[tr], y[tr], B[te])
            pred_nested[te] = p.argmax(1)
        r = metrics(y, pred_nested)
        nested_ba.append(r["ba"])
        out["nested"][f"seed{seed}"] = r
        print(f"outer seed {seed}: nested BA {r['ba']:.4f}", flush=True)
        # 固定配置（同一外层切分）
        for k, c in CANDIDATES + [(ENSEMBLE, 1.0)]:
            name = f"{k}(C={c})" if k != ENSEMBLE else ENSEMBLE
            pred = np.empty(len(y), dtype=int)
            for tr, te in outer:
                p, _ = fit_predict(k, c, B[tr], y[tr], B[te])
                pred[te] = p.argmax(1)
            fixed[name].append(metrics(y, pred))
    out["nested"]["mean"], out["nested"]["sd"] = float(np.mean(nested_ba)), float(np.std(nested_ba, ddof=1))
    out["fixed"] = {k: {"ba_seeds": [m["ba"] for m in v],
                        "ba_mean": float(np.mean([m["ba"] for m in v])),
                        "ba_sd": float(np.std([m["ba"] for m in v], ddof=1)),
                        "kappa_mean": float(np.mean([m["kappa"] for m in v]))}
                    for k, v in fixed.items()}
    from collections import Counter
    out["chosen_configs"] = dict(Counter(chosen))
    out["selection_bias"] = {k: float(v["ba_mean"] - out["nested"]["mean"])
                             for k, v in out["fixed"].items()}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("nested mean", out["nested"]["mean"], "sd", out["nested"]["sd"])
    print("chosen", out["chosen_configs"])
    for k, v in sorted(out["fixed"].items(), key=lambda kv: -kv[1]["ba_mean"]):
        print(f"  fixed {k:14s} {v['ba_mean']:.4f} ± {v['ba_sd']:.4f}")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
