#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_twostage2_dev.py — 两阶段的“分阶段特征”：stage1 raw base，stage2 换 deriv/拼接（dev-only）。

动机：两阶段（C vs {A,F} → A vs F）在 raw base 上给 .6716，但 stage2 的 A–F AUC 只有 .729；
derivatives 上 F 召回曾到 .609。本实验固定 stage1 = raw base，试 stage2 特征：
  a) raw base；(b) deriv zsubj；(c) raw base ⊕ deriv zsubj。
决策：两阶段概率 argmax（0.5 阈值，不做阈值调优——`EXP-201` 显示调优会过拟合）。
LOSO(88) + 固定 70/30；**test 不参与**。
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030

def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))

def stages(X1, X2, y):
    s1 = clf().fit(X1, (y != 0).astype(int))
    m = (y == 1) | (y == 2)
    s2 = clf().fit(X2[m], (y[m] == 2).astype(int))
    return s1, s2

def pred_stages(s1, s2, x1, x2):
    p1 = s1.predict_proba(x1)[0, 1]
    p2 = s2.predict_proba(x2)[0, 1]
    return 0 if p1 < 0.5 else (1 if p2 < 0.5 else 2), p1, p2

def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0,1,2], average=None, zero_division=0)
    return {"ba": float(balanced_accuracy_score(y, pred)),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}

ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--deriv", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
R = np.load(a.raw); D = np.load(a.deriv); y = R["y"]
raw = np.concatenate([R["zsubj"], R["mean"]], axis=1); dv = D["zsubj"]
sets = {"stage2=raw": raw, "stage2=deriv": dv, "stage2=raw+deriv": np.concatenate([raw, dv], axis=1)}
n = len(y); out = {"schema":"adftd_twostage2_dev/v1","scope":"两阶段分阶段特征（stage1=raw base）；无 test","results":{}}
items = __import__("adftd_rf", fromlist=["subjects"]).subjects()
tr, te = split_7030(items); tr, te = np.array(tr), np.array(te)
# 70/30 stage1 AUC
s1, _ = stages(raw[tr], raw[tr], y[tr]); p1te = s1.predict_proba(raw[te])[:,1]
out["70_30_stage1_auc"] = float(roc_auc_score((y[te]!=0).astype(int), p1te))
for name, X2 in sets.items():
    pred = np.empty(n, dtype=int); P2 = np.empty(n)
    for i in range(n):
        m = np.arange(n)!=i
        s1, s2 = stages(raw[m], X2[m], y[m])
        pred[i], _, P2[i] = pred_stages(s1, s2, raw[i:i+1], X2[i:i+1])
    mm = y != 0
    out["results"][name] = {"loso": metrics(y, pred),
                            "stage2_auc_A_vs_F": float(roc_auc_score((y[mm]==2).astype(int), P2[mm]))}
    s1, s2 = stages(raw[tr], X2[tr], y[tr]); pr = [pred_stages(s1,s2,raw[i:i+1],X2[i:i+1])[0] for i in te]
    out["results"][name]["7030"] = metrics(y[te], np.array(pr))
    print(name, "LOSO", round(out["results"][name]["loso"]["ba"],4), out["results"][name]["loso"]["per_class_recall"],
          "70/30", round(out["results"][name]["7030"]["ba"],4), "A/F AUC", round(out["results"][name]["stage2_auc_A_vs_F"],3), flush=True)
out["elapsed_s"] = round(time.time()-t0,1)
p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, ensure_ascii=False, indent=1)+"\n", encoding="utf-8"); print("wrote", p)
