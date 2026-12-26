#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_hier.py — TUSL 分层：bckg vs (slow/seiz)，再 slow vs seiz。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.tusl_rf import anns,edf_segments,feats  # noqa: E402

def clf(): return make_pipeline(StandardScaler(),LDA(solver="lsqr",shrinkage="auto"))
def z(x): return (x-x.mean())/(x.std()+1e-9)
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True); args=ap.parse_args(argv)
    X,y,pat=edf_segments(anns()); F=feats(X); bp=F.reshape(len(F),-1)
    slow=F[:,0:2,:].mean(axis=(1,2)); alpha=F[:,2,:].mean(1); beta=F[:,3,:].mean(1); amp=F.mean(axis=(1,2))
    pred=np.empty(len(y),dtype=int); s1_pred=np.empty(len(y),dtype=int); s2_pred=np.empty(len(y),dtype=int)
    for a,b in GroupKFold(n_splits=5).split(bp,y,pat):
        # stage1 bckg=0 vs rest=1
        y1=(y[a]!=0).astype(int); m1=clf(); m1.fit(bp[a],y1); p1=m1.predict(bp[b])
        # R stage1 threshold on train
        r1=z(slow[a])-z(alpha[a]); th=np.quantile(r1,0.5); rp1=(z(slow[b])-z(alpha[b])>=th).astype(int)
        # stage2 slow=1 vs seiz=2 -> binary
        ma=a[y[a]!=0]; mb=b[y[b]!=0]; y2=(y[ma]==2).astype(int)
        m2=clf(); m2.fit(bp[ma],y2); p2_all=m2.predict(bp[b]); p2=p2_all[list(b).index(mb[0]):] if False else m2.predict(bp[mb])
        r2=z(amp[ma])+z(beta[ma]); th2=np.quantile(r2,0.5); rp2=(z(amp[mb])+z(beta[mb])>=th2).astype(int)
        # F combined
        for i, idx in enumerate(b):
            pred[idx] = 0 if p1[i] == 0 else (2 if p2_all[i] == 1 else 1)
        s1_pred[b]=p1; s2_pred[mb]=p2
    out={"n":len(y),"F":{"ba":float(balanced_accuracy_score(y,pred)),"kappa":float(cohen_kappa_score(y,pred)),
         "weighted_f1":float(f1_score(y,pred,average="weighted"))},
         "cv":"patient-grouped 5-fold","note":"TUSL hierarchical exploration"}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True)
    (p/"tusl_hier.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(out); return 0
if __name__=="__main__": raise SystemExit(main())
