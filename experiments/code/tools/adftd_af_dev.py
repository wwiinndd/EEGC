#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_af_dev.py — ADFTD 第二十三轮：A vs F 专项优化（dev-only）。

背景：3 类的瓶颈全部在 A–F 边界（成对 BA .693 / AUC .729；F 召回 .478）。
本轮只在 A/F 子集（59 人：A36/F23）上做**无泄漏**的 A/F 专项实验：
  1. 特征来源：raw base、deriv zsubj、raw⊕deriv、等权集成；
  2. 区域特征：额区 / 颞区 / 额颞 / 后部（F 的额颞受累假设）；
  3. 降维：SelectKBest(k=10/20/30, f_classif) + logreg（在折内选特征）；
  4. 稳健性：LOSO + 20 次分层 70/30（A/F 子集内）；
  5. 临床侧写（仅分析、不进模型）：F 组与 A 组的 MMSE 分布；OOF P(A) 与 MMSE 的相关；
     F 组内 k-means(k=2) 子群与 MMSE 差异（检验“F 内部异质性”）。
**test 不参与**。用法：`.venv/bin/python tools/adftd_af_dev.py --raw <feats.npz> --deriv <deriv.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402
from adftd_rf import CH  # noqa: E402

REG = {"frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
       "temporal": ["T3", "T4", "T5", "T6"],
       "frontotemporal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "T3", "T4", "T5", "T6"],
       "posterior": ["P3", "P4", "O1", "O2", "T5", "T6", "Pz"]}


def clf(k=None):
    if k:
        return make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k),
                             LogisticRegression(max_iter=500, tol=1e-3,
                                                class_weight="balanced", C=1.0))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def region_mask(cols):
    """base（zsubj95 ⊕ mean95，band-major）选出指定导联列。"""
    idx = [CH.index(c) for c in cols]
    m = []
    for b in range(5):
        m += [b * 19 + i for i in idx]
    return np.array(m)


def bagg(X, y, seeds=(0, 1, 2)):
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pr


def met2(y, pred, proba):
    rec = recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "f_recall": float(rec[1]), "auc": float(roc_auc_score(y, proba))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    R = np.load(args.raw)
    D = np.load(args.deriv)
    y3 = R["y"]
    base = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    dv = D["zsubj"]
    m = (y3 == 1) | (y3 == 2)
    y = (y3[m] == 2).astype(int)          # 1 = F, 0 = A
    Xb, Xd = base[m], dv[m]
    n = len(y)
    out = {"schema": "adftd_af_dev/v1",
           "scope": "ADFTD A vs F 专项（59 人）dev-only；无 test 评分",
           "protocol": {"task": "A(0) vs F(1)；A36/F23", "clf": "logreg(C=1, balanced)",
                        "cv": "LOSO(59) + 20× 分层 70/30"},
           "results": {}}
    variants = {"raw_all": Xb, "deriv": Xd, "raw+deriv": np.concatenate([Xb, Xd], axis=1)}
    for name, cols in REG.items():
        variants[f"raw_{name}"] = Xb[:, np.concatenate([region_mask(cols), region_mask(cols) + 95])]
    # 降维变体
    for k in (10, 20, 30):
        variants[f"raw_kbest{k}"] = Xb

    preds = {}
    for name, X in variants.items():
        kk = int(name.split("kbest")[1]) if "kbest" in name else None
        mk = (lambda kk=kk: clf(kk))
        pr = np.empty(n, dtype=int)
        pp = np.empty(n)
        for i in range(n):
            tr = np.arange(n) != i
            mdl = mk().fit(X[tr], y[tr])
            pr[i] = int(mdl.predict(X[i:i + 1])[0])
            pp[i] = mdl.predict_proba(X[i:i + 1])[0, 1]
        preds[name] = pr
        out["results"][name] = met2(y, pr, pp)
        print(f"{name:18s} LOSO BA {out['results'][name]['ba']:.4f} F {out['results'][name]['f_recall']:.3f} "
              f"AUC {out['results'][name]['auc']:.4f}", flush=True)
    # 集成 raw+deriv
    P = []
    for name in ("raw_all", "deriv"):
        pp = np.empty(n)
        for i in range(n):
            tr = np.arange(n) != i
            pp[i] = clf().fit(variants[name][tr], y[tr]).predict_proba(
                variants[name][i:i + 1])[0, 1]
        P.append(pp)
    pe = np.mean(P, axis=0)
    pred_e = (pe >= .5).astype(int)
    out["results"]["ensemble_raw_deriv"] = met2(y, pred_e, pe)
    preds["ensemble_raw_deriv"] = pred_e
    # 20×70/30
    sss = StratifiedShuffleSplit(n_splits=20, test_size=0.3, random_state=0)
    rows = {k: [] for k in variants}
    rows["ensemble_raw_deriv"] = []
    for tr, te in sss.split(Xb, y):
        for name, X in variants.items():
            kk = int(name.split("kbest")[1]) if "kbest" in name else None
            mdl = clf(kk).fit(X[tr], y[tr])
            rows[name].append(balanced_accuracy_score(y[te], mdl.predict(X[te])))
        p1 = clf().fit(Xb[tr], y[tr]).predict_proba(Xb[te])[:, 1]
        p2 = clf().fit(Xd[tr], y[tr]).predict_proba(Xd[te])[:, 1]
        rows["ensemble_raw_deriv"].append(
            balanced_accuracy_score(y[te], ((p1 + p2) / 2 >= .5).astype(int)))
    for name, v in rows.items():
        v = np.array(v)
        out["results"][name]["7030_mean"] = float(v.mean())
        out["results"][name]["7030_sd"] = float(v.std(ddof=1))
        print(f"{name:18s} 20x70/30 {v.mean():.4f} ± {v.std(ddof=1):.4f}", flush=True)

    # ---- 临床侧写（不进模型）
    import csv
    rows_tsv = list(csv.DictReader(open("/home/argonaut/DataDisk/ADFTD/participants.tsv",
                                        encoding="utf-8"), delimiter="\t"))
    mm = {r["participant_id"]: float(r["MMSE"]) for r in rows_tsv if r["MMSE"] not in ("", "NA", "n/a")}
    sid = R["sid"][m]
    mmse = np.array([mm.get(s, np.nan) for s in sid])
    okm = ~np.isnan(mmse)
    f_mask = y == 1
    from scipy.stats import spearmanr
    out["clinical"] = {
        "F_MMSE": [float(x) for x in np.sort(mmse[f_mask & okm])],
        "A_MMSE": [float(x) for x in np.sort(mmse[(~f_mask) & okm])],
        "F_MMSE_mean": float(np.nanmean(mmse[f_mask])),
        "F_MMSE_sd": float(np.nanstd(mmse[f_mask])),
        "A_MMSE_mean": float(np.nanmean(mmse[~f_mask])),
        "A_MMSE_sd": float(np.nanstd(mmse[~f_mask])),
    }
    # F 组内 MMSE vs OOF P(A)（用 raw_all 的 OOF 概率的补）
    pp = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i
        pp[i] = clf().fit(Xb[tr], y[tr]).predict_proba(Xb[i:i + 1])[0, 1]  # P(F)
    pA = 1 - pp
    out["clinical"]["F_within_spearman_PA_vs_MMSE"] = float(
        spearmanr(pA[f_mask & okm], mmse[f_mask & okm]).statistic)
    out["clinical"]["A_within_spearman_PA_vs_MMSE"] = float(
        spearmanr(pA[(~f_mask) & okm], mmse[(~f_mask) & okm]).statistic)
    # F 组内 kmeans k=2
    Xf = StandardScaler().fit_transform(Xb[f_mask])
    km = KMeans(n_clusters=2, random_state=0, n_init=20).fit(Xf)
    lab = km.labels_
    sil = float(silhouette_score(Xf, lab))
    out["clinical"]["F_kmeans2"] = {
        "sizes": [int((lab == c).sum()) for c in range(2)],
        "MMSE_mean": [float(np.nanmean(mmse[f_mask][lab == c])) for c in range(2)],
        "silhouette": sil}
    print(json.dumps(out["clinical"], ensure_ascii=False, indent=1), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
