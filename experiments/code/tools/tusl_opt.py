#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_opt.py — TUSL 特化：R 先验分数进 F（patient-grouped CV）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.tusl_rf import anns, edf_segments, feats  # noqa: E402

def clf(kind):
    if kind=="lda": return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,class_weight="balanced",C=1.0))

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True); args=ap.parse_args(argv)
    X,y,pat=edf_segments(anns()); F=feats(X)
    slow=F[:,0:2,:].mean(axis=(1,2)); alpha=F[:,2,:].mean(1); beta=F[:,3,:].mean(1); amp=F.mean(axis=(1,2))
    R=np.stack([slow,alpha,beta,amp],axis=1)
    bp=F.reshape(len(F),-1); rel=(F-F.mean(axis=1,keepdims=True)).reshape(len(F),-1)
    out={}
    gkf=GroupKFold(n_splits=5)
    for name,mat,kind in [("bp95_lda",bp,"lda"),("bp95_logreg",bp,"logreg"),
                          ("bp95_r4_lda",np.concatenate([bp,R],1),"lda"),
                          ("bp95_r4_logreg",np.concatenate([bp,R],1),"logreg"),
                          ("rel_r4_logreg",np.concatenate([rel,R],1),"logreg")]:
        pred=np.empty(len(y),dtype=int)
        for a,b in gkf.split(mat,y,pat):
            m=clf(kind); m.fit(mat[a],y[a]); pred[b]=m.predict(mat[b])
        out[name]={"ba":float(balanced_accuracy_score(y,pred)),"kappa":float(cohen_kappa_score(y,pred)),
                   "weighted_f1":float(f1_score(y,pred,average="weighted"))}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True)
    (p/"tusl_opt.json").write_text(json.dumps({"n":len(y),"plans":out,"cv":"patient-grouped 5-fold","note":"TUSL dev exploration"},ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    for k,v in sorted(out.items(),key=lambda x:-x[1]["ba"]): print(k,round(v["ba"],4),round(v["kappa"],4),round(v["weighted_f1"],4))
    return 0
if __name__=="__main__": raise SystemExit(main())
