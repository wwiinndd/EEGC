#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_automl.py — BCIC dev-only：表示/选择策略 nested CV（test 7-9 不碰）。"""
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
from tools.bcic2a_rf import load,bandpower_trials,r_scores  # noqa: E402
from tools.bcic2a_opt3 import ea,csp_band  # noqa: E402
from pipelines.primitives import bandpass_epochs  # noqa: E402
FS=250.0; DEV=[1,2,3,4,5,6]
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
    X,y,subj=load(); m=np.isin(subj,DEV); X,y,subj=X[m],y[m],subj[m]
    rows=list(__import__('csv').DictReader(open('/home/argonaut/DataDisk/Action/BNCI2014_001/meta.csv',encoding='utf-8'))); sess=np.array([r['session'] for r in rows])[m]
    groups=np.array([f'{s}_{t}' for s,t in zip(subj,sess)])
    mu=ea(bandpass_epochs(X.astype(np.float64),FS,(8,13)).astype(np.float32),groups)
    be=ea(bandpass_epochs(X.astype(np.float64),FS,(13,30)).astype(np.float32),groups)
    R=r_scores(bandpower_trials(X)); wide=ea(bandpass_epochs(X.astype(np.float64),FS,(8,30)).astype(np.float32),groups); tang=tangent(wide)
    mats={
      'csp_lda':(None,'lda','csp'),'csp_logreg':(None,'logreg','csp'),
      'csp_r4_logreg':(None,'logreg','csp_r4'),
      'tangent_lda':(tang,'lda','flat'),'tangent_logreg':(tang,'logreg','flat'),
    }
    def get(pid,tr,te):
        _,kind,typ=mats[pid]
        if typ in ('csp','csp_r4'):
            A,B=csp_band(mu,tr,te,y); C,D=csp_band(be,tr,te,y)
            a,b=np.concatenate([A,C],1),np.concatenate([B,D],1)
            if typ=='csp_r4': a,b=np.concatenate([a,R[tr]],1),np.concatenate([b,R[te]],1)
            return a,b,kind
        return mats[pid][0][tr],mats[pid][0][te],kind
    outer=GroupKFold(n_splits=6); preds={k:np.empty(len(y),dtype=int) for k in ['max','top3']}
    for a,b in outer.split(X,y,subj):
        inner=GroupKFold(n_splits=3); sc={k:[] for k in mats}
        for ia,ib in inner.split(X[a],y[a],subj[a]):
            for k in mats:
                A,B,kind=get(k,a[ia],a[ib]); m=clf(kind); m.fit(A,y[a][ia]); sc[k].append(balanced_accuracy_score(y[a][ib],m.predict(B)))
        means={k:float(np.mean(v)) for k,v in sc.items()}; best=max(means,key=means.get); top3=sorted(means,key=means.get,reverse=True)[:3]
        probs={}
        for k in mats:
            A,B,kind=get(k,a,b); m=clf(kind); m.fit(A,y[a]); probs[k]=m.predict_proba(B)
        preds['max'][b]=probs[best].argmax(1); preds['top3'][b]=np.mean([probs[k] for k in top3],axis=0).argmax(1)
    out={'schema':'bcic2a_automl/v1','n':len(y),'dev_subjects':DEV,'test_subjects':[7,8,9],'cv':'leave-one-dev-subject outer; 3-fold inner; test untouched','results':{k:met(y,v) for k,v in preds.items()}}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'bcic2a_automl.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for k,v in out['results'].items(): print(k,round(v['ba'],4),round(v['kappa'],4),round(v['weighted_f1'],4))
    return 0
if __name__=='__main__': raise SystemExit(main())
