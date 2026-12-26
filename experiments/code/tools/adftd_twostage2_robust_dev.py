#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_twostage2_robust_dev.py — 两阶段分阶段特征的稳健性（dev-only）。

复核 `adftd_twostage2_dev.py` 的 LOSO .7573（stage2=deriv）：
  1. LOSO 被试 bootstrap CI；2. 20 次分层随机 70/30（与 3 类 logreg 同切分对照）。
**test 不参与**。"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES

def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))

def fit_pred(X1tr, X2tr, ytr, X1te, X2te, mode):
    if mode == "3class":
        s = clf().fit(X1tr, ytr)
        return int(s.predict(X1te)[0])
    s1 = clf().fit(X1tr, (ytr != 0).astype(int))
    m = (ytr == 1) | (ytr == 2)
    s2 = clf().fit(X2tr[m], (ytr[m] == 2).astype(int))
    p1 = s1.predict_proba(X1te)[0, 1]
    p2 = s2.predict_proba(X2te)[0, 1]
    return 0 if p1 < .5 else (1 if p2 < .5 else 2)

def boot_ci(y, pred, seed=0):
    rng = np.random.default_rng(seed); b=[]
    for _ in range(2000):
        j = rng.integers(0, len(y), len(y))
        b.append(balanced_accuracy_score(y[j], pred[j]))
    return [float(np.percentile(b,2.5)), float(np.percentile(b,97.5))]

ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--deriv", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); t0=time.time()
R=np.load(a.raw); D=np.load(a.deriv); y=R["y"]
raw=np.concatenate([R["zsubj"],R["mean"]],axis=1); dv=D["zsubj"]
variants={"3class":raw, "two_stage_raw":raw, "two_stage_deriv":dv, "two_stage_rawderiv":np.concatenate([raw,dv],axis=1)}
n=len(y); out={"schema":"adftd_twostage2_robust/v1","scope":"两阶段稳健性；无 test","loso":{},"repeated_7030":{}}
preds={}
for name,X2 in variants.items():
    pr=np.empty(n,dtype=int)
    for i in range(n):
        m=np.arange(n)!=i
        pr[i]=fit_pred(raw[m], X2[m], y[m], raw[i:i+1], X2[i:i+1], name)
    preds[name]=pr
    rec=recall_score(y,pr,labels=[0,1,2],average=None,zero_division=0)
    out["loso"][name]={"ba":float(balanced_accuracy_score(y,pr)),"ci95":boot_ci(y,pr),
                       "per_class_recall":{CLASSES[k]:float(rec[k]) for k in range(3)}}
    print(name,"LOSO",round(out["loso"][name]["ba"],4),"CI",[round(x,3) for x in out["loso"][name]["ci95"]],
          out["loso"][name]["per_class_recall"],flush=True)
sss=StratifiedShuffleSplit(n_splits=20,test_size=0.3,random_state=0)
rows={k:[] for k in variants}
for tr,te in sss.split(raw,y):
    for name,X2 in variants.items():
        pr=[fit_pred(raw[tr],X2[tr],y[tr],raw[i:i+1],X2[i:i+1],name) for i in te]
        rows[name].append(balanced_accuracy_score(y[te],pr))
for name,v in rows.items():
    v=np.array(v)
    out["repeated_7030"][name]={"mean":float(v.mean()),"sd":float(v.std(ddof=1))}
    print(name,"20x70/30",round(v.mean(),4),"±",round(v.std(ddof=1),4),flush=True)
for name in variants:
    if name!="3class":
        d=np.array(rows[name])-np.array(rows["3class"])
        out["repeated_7030"][name]["delta_vs_3class_mean"]=float(d.mean())
        out["repeated_7030"][name]["wins"]=int((d>0).sum())
out["elapsed_s"]=round(time.time()-t0,1)
p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(out,ensure_ascii=False,indent=1)+"\n",encoding="utf-8"); print("wrote",p)
