#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_opt4.py — BCIC dev-only：把 R 的先验特征加入 F（test 7–9 不读）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs  # noqa: E402
from tools.bcic2a_rf import load, bandpower_trials, r_scores  # noqa: E402
from tools.bcic2a_opt import ea_whiten  # noqa: E402
from tools.bcic2a_opt3 import csp_band  # noqa: E402

FS=250.0; DEV=[1,2,3,4,5,6]

def clf(kind):
    if kind=="lda": return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True); args=ap.parse_args(argv)
    X,y,subj=load(); m=np.isin(subj,DEV); X,y,subj=X[m],y[m],subj[m]
    bp=bandpower_trials(X)
    mu=bandpass_epochs(X.astype(np.float64),FS,(8.0,13.0)).astype(np.float32)
    be=bandpass_epochs(X.astype(np.float64),FS,(13.0,30.0)).astype(np.float32)
    mu,be=ea_whiten(mu,subj),ea_whiten(be,subj)
    R=r_scores(bp)  # (n,4)
    # 额外先验特征：侧化/中线/非侧化
    li_mu=bp[:,2,10]-bp[:,2,6]; li_be=bp[:,3,10]-bp[:,3,6]
    mid_mu=bp[:,2,8]-bp[:,2,[6,10,12,15]].mean(1); mid_be=bp[:,3,8]-bp[:,3,[6,10,12,15]].mean(1)
    extra=np.stack([li_mu,li_be,mid_mu,mid_be,np.abs(li_mu)+np.abs(li_be)],axis=1)
    plans=["ea_csp_logreg","ea_csp_r4","ea_csp_r9","r9_logreg","ea_csp_r4_lda"]
    out={}
    for plan in plans:
        pred=np.empty(len(y),dtype=int); bas=[]
        for s in DEV:
            tr=np.where(subj!=s)[0]; te=np.where(subj==s)[0]
            A,B=csp_band(mu,tr,te,y); C,D=csp_band(be,tr,te,y)
            csp_tr,csp_te=np.concatenate([A,C],1),np.concatenate([B,D],1)
            if plan=="ea_csp_logreg": Ftr,Fte=csp_tr,csp_te; kind="logreg"
            elif plan=="ea_csp_r4": Ftr,Fte=np.concatenate([csp_tr,R[tr]],1),np.concatenate([csp_te,R[te]],1); kind="logreg"
            elif plan=="ea_csp_r9": Ftr,Fte=np.concatenate([csp_tr,R[tr],extra[tr]],1),np.concatenate([csp_te,R[te],extra[te]],1); kind="logreg"
            elif plan=="r9_logreg": Ftr,Fte=np.concatenate([R[tr],extra[tr]],1),np.concatenate([R[te],extra[te]],1); kind="logreg"
            else: Ftr,Fte=np.concatenate([csp_tr,R[tr]],1),np.concatenate([csp_te,R[te]],1); kind="lda"
            mdl=clf(kind); mdl.fit(Ftr,y[tr]); pred[te]=mdl.predict(Fte); bas.append(balanced_accuracy_score(y[te],pred[te]))
        out[plan]={"ba":float(np.mean(bas)),"kappa":float(cohen_kappa_score(y,pred)),"weighted_f1":float(f1_score(y,pred,average="weighted"))}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True)
    (p/"bcic2a_opt4.json").write_text(json.dumps({"dev_subjects":DEV,"plans":out,"note":"dev-only; test 7-9 not read"},ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    for k,v in sorted(out.items(),key=lambda x:-x[1]["ba"]): print(k,round(v["ba"],4),round(v["kappa"],4),round(v["weighted_f1"],4))
    return 0
if __name__=="__main__": raise SystemExit(main())
