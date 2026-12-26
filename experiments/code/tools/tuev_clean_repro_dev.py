#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_clean_repro_dev.py — TUEV 6 类 clean vs all（同一模型、同一 val）用于对比图的数据层。

`tuev-clean-mixed-2026-11-17.md` 报过 all val .5901 / clean val .5895，但当时是临时脚本、
没有登记 run。本脚本用登记过的缓存重算并落盘：
  - 模型：morph224⊕morph2 = 1:1（与 exp180 锚点同口径），train 上 logreg(C=.5, balanced)；
  - 评估：官方 **val**，同一模型分别在全 val 与 clean val 上算 6 类 BA / 逐类 recall；
  - 另给 gped|pled 二分类（morph2）在 all/clean 上的 BA/AUC；
  - **官方 eval（test）不索引**；clean flag 复用 exp205 的 `tuev_mixed_flags.npz`（r=2.5）。
用法：`.venv/bin/python tools/tuev_clean_repro_dev.py --out runs/<rid>/tuev_clean_repro.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tuev_clean_pairwise import align_fast  # noqa: E402

BASE = "runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz"
MORPH = "runs/exp161-tuev-morph5s-20261114/morph5s.npz"
MORPH2 = "runs/exp163-tuev-morph2-20261114/morph2.npz"
FLAGS = "runs/exp205-tuev-clean-pairwise-20261117/tuev_mixed_flags.npz"
CLASSES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]


def clf(C=0.5):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=C, class_weight="balanced"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    d = np.load(BASE)
    y = d["y"].astype(int)
    fidx = d["file_idx"].astype(int)
    fsplits = np.array([str(s) for s in d["file_splits"]])
    ws = fsplits[fidx]
    tr, va = ws == "train", ws == "val"
    assert int((ws == "test").sum()) == 28305
    m25 = np.load(FLAGS)["m25"]
    Xm = align_fast(MORPH, "X_morph", d)
    Xm2 = align_fast(MORPH2, "X_morph2", d)
    X6 = np.concatenate([Xm, Xm2], axis=1)[va]
    Xt = np.concatenate([Xm, Xm2], axis=1)[tr]
    ytr, yva = y[tr], y[va]
    m = clf().fit(Xt, ytr)
    prob = m.predict_proba(X6)
    pred = m.classes_[prob.argmax(1)]
    clean = ~m25[va]

    def rep(mask):
        yy, pp = yva[mask], pred[mask]
        rec = recall_score(yy, pp, labels=list(range(1, 7)), average=None, zero_division=0)
        return {"n": int(mask.sum()), "ba": float(balanced_accuracy_score(yy, pp)),
                "recall_per_class": {c: float(rec[k]) for k, c in enumerate(CLASSES)}}

    out = {"schema": "tuev_clean_repro/v1",
           "scope": "TUEV 6 类 dev-only；同一模型在 val 的 all/clean 两个子集上评估；test 不索引",
           "model": "morph224⊕morph2 = 1:1, logreg(C=.5, balanced), train=68,270 窗",
           "clean_definition": "该窗事件中点 ±2.5 s 内无另一类事件中点（r=2.5）",
           "mixed_rate_val": float((~clean).mean()),
           "six_class": {"all": rep(np.ones(len(yva), dtype=bool)), "clean": rep(clean)}}
    # gped|pled 二分类
    Xp = Xm2
    mm = va & np.isin(y, [2, 3])
    mmtr = tr & np.isin(y, [2, 3])
    mdl = clf().fit(Xp[mmtr], (y[mmtr] == 3).astype(int))
    pb = mdl.predict_proba(Xp[mm])
    yb = (y[mm] == 3).astype(int)
    cl = ~m25[mm]
    pair = {}
    for tag, mask in (("all", np.ones(len(yb), dtype=bool)), ("clean", cl)):
        pr = (pb[mask, 1] >= .5).astype(int)
        pair[tag] = {"n": int(mask.sum()),
                     "ba": float(balanced_accuracy_score(yb[mask], pr)),
                     "auc": float(roc_auc_score(yb[mask], pb[mask, 1]))}
    out["gped_vs_pled"] = pair
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out["six_class"][k]["ba"] for k in ("all", "clean")}), flush=True)
    print("pair", pair, flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
