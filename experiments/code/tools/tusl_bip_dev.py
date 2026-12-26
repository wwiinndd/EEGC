#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_bip_dev.py — TUSL 第五轮：把「纵向双极」这条线做扎实（dev-only）。

上一轮（`tusl_preproc_dev.py`）发现：10 s + **纵向双极**（8 对相邻 10-20 导）的段级 BA
**.7313 ± .0185**（对照原始参考 .6876，+4.37 pp，3/3 seed）。本轮做确认与小心扩展：
  1. 5 个外层 seed（比上一轮 3 个更稳）；
  2. 双极的两种入口：`bip`（直接在参考数据上做差）与 `car→bip`（先平均参考再差）；
  3. 特征：bp95→双极后是 8 导 × 5 带（40 维）；再试 +45–95 Hz 第 6 带（48 维）；
  4. 分类器：集成（固定）与 SVM(C=3)；
  5. **嵌套 CV**（外层患者级 5 折只评估；内层 3 折在 {bip, car→bip} × {5,6 带} × {集成, SVM}
     里选）→ 无选择偏差估计。
口径与之前一致（患者级 StratifiedGroupKFold、10 s、256 Hz、bp95 特征族）；**test 不参与**。
用法：`.venv/bin/python tools/tusl_bip_dev.py --out runs/<rid>/tusl_bip.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import BANDS, anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow  # noqa: E402
from tusl_nested_dev import clf, proba  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
INNER = 3
BANDS6 = BANDS + [(45.0, 95.0)]
CLASSES = ["bckg", "slow", "seiz"]
PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]


def bipolar(X):
    return np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)


def car(X):
    return X - X.mean(axis=1, keepdims=True)


def feats(X, bands):
    return bandpow(X, bands).reshape(len(X), -1)


def ens_proba(Btr, ytr, Bte):
    return np.mean([proba(clf(k, 3.0).fit(Btr, ytr), Bte)
                    for k in ("logreg", "lda", "svm")], axis=0)


def fit_pred(cfg, Btr, ytr, Bte):
    montage, bands, kind = cfg
    if kind == "ens":
        return ens_proba(Btr, ytr, Bte).argmax(1)
    return clf(kind, 3.0).fit(Btr, ytr).predict(Bte)


def eval_fixed(Z_by_cfg, y, pat, cfg, seeds=SEEDS):
    B = Z_by_cfg[cfg]
    bas = []
    for seed in seeds:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=int)
        for tr, te in sgk.split(B, y, pat):
            pred[te] = fit_pred(cfg, B[tr], y[tr], B[te])
        bas.append(float(balanced_accuracy_score(y, pred)))
    return {"ba_seeds": bas, "ba_mean": float(np.mean(bas)),
            "ba_sd": float(np.std(bas, ddof=1))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, pat = edf_segments(anns())
    Xb, Xc = bipolar(X), bipolar(car(X))
    cfgs = {}
    for montage, Z in (("bip", Xb), ("car->bip", Xc)):
        for bname, bands in (("5band", BANDS), ("6band", BANDS6)):
            B = feats(Z, bands)
            for kind in ("ens", "svm"):
                cfgs[(montage, bname, kind)] = B
    out = {"schema": "tusl_bip_dev/v1",
           "scope": "TUSL 3 类 dev-only；纵向双极确认 + 嵌套 CV；test 不参与",
           "protocol": {"cv": "StratifiedGroupKFold(5, shuffle, seed∈0..4)",
                        "features": "双极后 5/6 频带 log bandpower", "inner": f"{INNER} 折",
                        "note": "双极对 = 10-20 纵向链（FP1-F3, F3-C3, …）；CAR 入口 = 先平均参考再做差"},
           "results": {}}
    base_cfg = ("bip", "5band", "ens")
    for cfg, B in cfgs.items():
        r = eval_fixed(cfgs, y, pat, cfg)
        out["results"]["|".join(cfg)] = r
        print(f"{'|'.join(cfg):26s} BA {r['ba_mean']:.4f} ± {r['ba_sd']:.4f}", flush=True)
    base = out["results"]["|".join(base_cfg)]
    out["paired_vs_bip"] = {k: {"delta": v["ba_mean"] - base["ba_mean"],
                                "n_seeds_positive": int(sum(1 for a, b in
                                                            zip(v["ba_seeds"], base["ba_seeds"])
                                                            if a > b))}
                            for k, v in out["results"].items()}

    # 嵌套 CV：外层 5 折（seed 0..2），内层选配置
    nested = []
    chosen = []
    cand = list(cfgs)
    for seed in range(3):
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=int)
        for tr, te in sgk.split(next(iter(cfgs.values())), y, pat):
            isgk = StratifiedGroupKFold(n_splits=INNER, shuffle=True, random_state=100 + seed)
            scores = {}
            for cfg in cand:
                Bi = cfgs[cfg][tr]
                p = np.empty(len(tr), dtype=int)
                for itr, ite in isgk.split(Bi, y[tr], groups=pat[tr]):
                    p[ite] = fit_pred(cfg, Bi[itr], y[tr][itr], Bi[ite])
                scores[cfg] = float(balanced_accuracy_score(y[tr], p))
            best = max(scores.items(), key=lambda kv: kv[1])[0]
            chosen.append("|".join(best))
            pred[te] = fit_pred(best, cfgs[best][tr], y[tr], cfgs[best][te])
        r = {"seed": seed, "ba": float(balanced_accuracy_score(y, pred)),
             "kappa": float(cohen_kappa_score(y, pred)),
             "recall": {CLASSES[k]: float(v) for k, v in enumerate(
                 recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0))}}
        nested.append(r)
        print(f"nested outer seed {seed}: BA {r['ba']:.4f}", flush=True)
    out["nested"] = {"runs": nested,
                     "ba_mean": float(np.mean([r["ba"] for r in nested])),
                     "ba_sd": float(np.std([r["ba"] for r in nested], ddof=1)),
                     "chosen": chosen}
    out["baseline"] = {"config": "|".join(base_cfg), **base}
    best = max(out["results"].items(), key=lambda kv: kv[1]["ba_mean"])
    out["best"] = {"config": best[0], **best[1],
                   "paired_vs_bip": out["paired_vs_bip"][best[0]]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("best", best[0], round(best[1]["ba_mean"], 4), flush=True)
    print("nested", out["nested"]["ba_mean"], "±", out["nested"]["ba_sd"], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
