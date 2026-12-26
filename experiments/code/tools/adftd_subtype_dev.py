#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_subtype_dev.py — ADFTD 第七轮：A/F 亚型特征（额颞梯度/慢波空间分布）（dev-only）。

背景：ADFTD 3 类 dev 最好 = zsubj⊕mean（LOSO .6601 / 70-30 .6681）；空间高通（双极/Laplacian）
与层级分类都失败。误差主要在 F（FTD）与 A/C 的边界。本轮加**区域/梯度/不对称**这类
"亚型信息"（全部由每段 5 带 bandpower 派生、被试级聚合，仍是手工特征）：
  - `region`：6 个脑区（额/中央/顶/枕/颞/中线）的 5 带功率（30 维）；
  - `grad`：每带 前-后 梯度（frontal−occipital）与 颞-矢状旁 梯度（temporal−parasagittal）（10 维）；
  - `asym`：每带左右不对称（8 对 |L−R|）（40 维）；
  - 全部做被试内 z 后再取两个版本：`z`（被试内 z 后均值）与 `raw`（原始均值）。
候选（都以 zsubj⊕mean 为基座）：+region / +grad / +asym / +grad+asym / +region+grad+asym；
分类器 logreg / SVM；70/30 + LOSO(88) + 嵌套 LOSO（内层 5 折选候选）。
**test 不参与**。用法：`.venv/bin/python tools/adftd_subtype_dev.py --out runs/<rid>/adftd_subtype.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030, subject_feats  # noqa: E402
from adftd_rf import CH, subjects  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from adftd_spatial_dev import metrics  # noqa: E402


def clf(kind: str = "logreg"):
    if kind == "svm":
        return make_pipeline(StandardScaler(),
                             SVC(C=3.0, gamma="scale", class_weight="balanced"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))

REGIONS = {
    "frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "central": ["C3", "C4", "Cz"],
    "parietal": ["P3", "P4", "Pz"],
    "occipital": ["O1", "O2"],
    "temporal": ["T3", "T4", "T5", "T6"],
    "midline": ["Fz", "Cz", "Pz"],
}
TPAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (10, 11), (12, 13), (14, 15)]  # Fp1-Fp2, F3-F4, …
TEMP = ["T3", "T4", "T5", "T6"]
PARA = ["F3", "F4", "C3", "C4", "P3", "P4"]


def z_of(A: np.ndarray) -> np.ndarray:
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    return ((A - mu) / sd).mean(axis=0)          # (5,19)
def plain(A: np.ndarray) -> np.ndarray:
    return A.mean(axis=0)


def engine(A: np.ndarray) -> dict[str, np.ndarray]:
    idx = {c: i for i, c in enumerate(CH)}
    Z = z_of(A)                                  # 被试内 z 后的 (5,19)
    feat = {"zsubj": Z.reshape(-1), "mean": plain(A).reshape(-1)}
    # region（z 空间）
    reg = np.stack([Z[:, [idx[c] for c in cols]].mean(axis=1) for cols in REGIONS.values()], axis=1)
    feat["region"] = reg.reshape(-1)
    # 梯度（z 空间）：前-后 / 颞-矢状旁
    fr = Z[:, [idx[c] for c in REGIONS["frontal"]]].mean(axis=1)
    oc = Z[:, [idx[c] for c in REGIONS["occipital"]]].mean(axis=1)
    te = Z[:, [idx[c] for c in TEMP]].mean(axis=1)
    pa = Z[:, [idx[c] for c in PARA]].mean(axis=1)
    feat["grad"] = np.concatenate([fr - oc, te - pa])
    # 左右不对称（z 空间）
    feat["asym"] = np.abs(Z[:, [a for a, _ in TPAIRS]]
                          - Z[:, [b for _, b in TPAIRS]]).reshape(-1)
    return feat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = subjects()
    feats = [subject_feats(it["path"]) for it in items]
    ys = np.array([it["group"] for it in items])
    per = [engine(f["1s"].astype(np.float64)) for f in feats]
    def stack(keys):
        return np.stack([np.concatenate([p[k] for k in keys]) for p in per])
    base_keys = ["zsubj", "mean"]
    cands = {
        "base(zsubj+mean)": stack(base_keys),
        "+region": stack(base_keys + ["region"]),
        "+grad": stack(base_keys + ["grad"]),
        "+asym": stack(base_keys + ["asym"]),
        "+grad+asym": stack(base_keys + ["grad", "asym"]),
        "+region+grad+asym": stack(base_keys + ["region", "grad", "asym"]),
    }
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_subtype_dev/v1",
           "scope": "ADFTD 3 类 dev-only：区域/梯度/不对称特征；70/30 + LOSO + 嵌套 LOSO；无 test 评分",
           "protocol": {"features": "zsubj⊕mean 基座 + region/grad/asym（均被试级）",
                        "regions": list(REGIONS), "clf": ["logreg", "svm"]},
           "results": {}, "nested": {}}
    loso_pred = {}
    for name, X in cands.items():
        for kind in ("logreg", "svm"):
            r30 = metrics(ys[te], clf(kind).fit(X[tr], ys[tr]).predict(X[te]))
            pl = np.empty(len(ys), dtype=int)
            for i in range(len(ys)):
                m = np.arange(len(ys)) != i
                pl[i] = int(clf(kind).fit(X[m], ys[m]).predict(X[i:i + 1])[0])
            rl = metrics(ys, pl)
            out["results"][f"{name}|{kind}"] = {"7030": r30, "loso": rl,
                                                "dim": int(X.shape[1])}
            if kind == "logreg":
                loso_pred[name] = pl
            print(f"{name:22s} {kind:6s} dim {X.shape[1]:3d} 70/30 {r30['ba']:.4f} "
                  f"LOSO {rl['ba']:.4f}", flush=True)
    # 嵌套：内层 5 折选候选（logreg）
    base = out["results"]["base(zsubj+mean)|logreg"]["loso"]["ba"]
    pred = np.empty(len(ys), dtype=int)
    chosen = []
    for i in range(len(ys)):
        outer = np.arange(len(ys)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        scores = {}
        for name, X in cands.items():
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], ys[idx], groups=idx):
                p[ite] = clf("logreg").fit(X[idx][itr], ys[idx][itr]).predict(X[idx][ite])
            scores[name] = float(balanced_accuracy_score(ys[idx], p))
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        X = cands[best]
        pred[i] = int(clf("logreg").fit(X[outer], ys[outer]).predict(X[i:i + 1])[0])
    from collections import Counter
    out["nested"] = {"loso": metrics(ys, pred), "chosen": dict(Counter(chosen)),
                     "delta_vs_base": float(balanced_accuracy_score(ys, pred) - base)}
    rng = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        j = rng.integers(0, len(ys), len(ys))
        if len(np.unique(ys[j])) < 2:
            continue
        d.append(balanced_accuracy_score(ys[j], pred[j])
                 - balanced_accuracy_score(ys[j], loso_pred["base(zsubj+mean)"][j]))
    out["nested"]["paired_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    best = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])
    out["best_fixed"] = {"config": best[0], **best[1]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("nested", round(out["nested"]["loso"]["ba"], 4), "delta", round(out["nested"]["delta_vs_base"], 4),
          out["nested"]["paired_ci95"], flush=True)
    print("best fixed", best[0], round(best[1]["loso"]["ba"], 4), flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
