#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_rep.py — TUSL 表示层对照：bandpower / covariance / tangent，nested patient CV。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'pipelines'))
from tools.tusl_rf import anns,edf_segments,feats  # noqa: E402
from pipelines.primitives import bandpass_epochs,covariance_features  # noqa: E402
FS=256.0
def clf(k):
    if k=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))
def tangent(X):
    n,ch,T=X.shape; iu=np.triu_indices(ch); out=np.empty((n,len(iu[0])))
    for i in range(n):
        C=X[i]@X[i].T/T; C+=1e-6*np.eye(ch); w,V=eigh(C); logC=V@np.diag(np.log(np.maximum(w,1e-9)))@V.T
        out[i]=logC[iu]
    return out
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    X,y,pat=edf_segments(anns()); F=feats(X)
    mats={
      'bp_all_lda':(F.reshape(len(F),-1),'lda'),'bp_all_logreg':(F.reshape(len(F),-1),'logreg'),
      'bp_delta_lda':(F[:,0,:],'lda'),'bp_theta_lda':(F[:,1,:],'lda'),'bp_alpha_lda':(F[:,2,:],'lda'),'bp_beta_lda':(F[:,3,:],'lda'),
      'cov_theta_lda':(covariance_features(bandpass_epochs(X,FS,(4,8))),'lda'),
      'tan_wide_lda':(tangent(bandpass_epochs(X,FS,(8,30))),'lda'),
      'tan_wide_logreg':(tangent(bandpass_epochs(X,FS,(8,30))),'logreg'),
    }
    outer=GroupKFold(n_splits=5); preds={k:np.empty(len(y),dtype=int) for k in ['max','top3']}; rows={}
    for k,(M,kind) in mats.items(): rows[k]=[]
    for a,b in outer.split(F,y,pat):
        inner=GroupKFold(n_splits=4); sc={k:[] for k in mats}
        for ia,ib in inner.split(F[a],y[a],pat[a]):
            for k,(M,kind) in mats.items():
                m=clf(kind); m.fit(M[a][ia],y[a][ia]); sc[k].append(balanced_accuracy_score(y[a][ib],m.predict(M[a][ib])))
        means={k:float(np.mean(v)) for k,v in sc.items()}; best=max(means,key=means.get); top3=sorted(means,key=means.get,reverse=True)[:3]
        probs={}
        for k,(M,kind) in mats.items():
            m=clf(kind); m.fit(M[a],y[a]); probs[k]=m.predict_proba(M[b])
        preds['max'][b]=probs[best].argmax(1); preds['top3'][b]=np.mean([probs[k] for k in top3],axis=0).argmax(1)
    out={'schema':'tusl_rep/v1','n':len(y),'cv':'nested patient 5-fold; test untouched','results':{k:met(y,v) for k,v in preds.items()}}
    for k,(M,kind) in mats.items():
        # single-plan nested estimate via outer predictions unavailable; omit
        pass
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'tusl_rep.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for k,v in out['results'].items(): print(k,round(v['ba'],4),round(v['kappa'],4),round(v['weighted_f1'],4))
    return 0
if __name__=='__main__': raise SystemExit(main())
