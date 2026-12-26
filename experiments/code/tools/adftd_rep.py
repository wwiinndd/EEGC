#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_rep.py — ADFTD A/F Stage2 表示层对照（train-only nested）。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'pipelines'))
from tools.adftd_rf import subjects,GROUP  # noqa: E402
from pipelines.primitives import bandpass_epochs,covariance_features  # noqa: E402
import mne
FS=500.0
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
    items=subjects(); train=[]; test=[]
    for g in sorted(GROUP.values()):
        gs=sorted([it for it in items if it['group']==g],key=lambda x:x['sid']); k=max(1,int(round(len(gs)*.7))); train+=gs[:k]; test+=gs[k:]
    tr=[it for it in train if it['group']!=GROUP['C']]
    Xbp=[]; Xcov=[]; Xtan=[]; y=[]; sid=[]
    for i,it in enumerate(tr):
        raw=mne.io.read_raw_eeglab(str(it['path']),preload=True,verbose='ERROR')
        data=raw.get_data().astype(np.float64); names=[c for c in raw.ch_names]
        # ADFTD 19 标准导
        CH=['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz']
        idx=[names.index(c) for c in CH if c in names]; data=data[idx]
        f,p=welch(data,fs=FS,nperseg=1024,noverlap=512,axis=-1)
        bp=np.stack([np.log10(p[:,(f>=lo)&(f<hi)].mean(axis=-1)+1e-12) for lo,hi in [(1,4),(4,8),(8,13),(13,30),(30,45)]],axis=0) # (5,ch)
        Xbp.append(bp.reshape(-1)); y.append(1 if it['group']==GROUP['F'] else 0); sid.append(it['sid'])
        Xcov.append(covariance_features(bandpass_epochs(data[None],FS,(4,8)))[0])
        Xtan.append(tangent(bandpass_epochs(data[None],FS,(8,30)))[0])
        if (i+1)%20==0: print('read',i+1,flush=True)
    Xbp=np.array(Xbp); Xcov=np.array(Xcov); Xtan=np.array(Xtan); y=np.array(y); sid=np.array(sid)
    mats={'bp':(Xbp,'lda'),'cov_theta':(Xcov,'lda'),'tan_wide':(Xtan,'lda'),'tan_wide_logreg':(Xtan,'logreg')}
    outer=GroupKFold(n_splits=5); preds={k:np.empty(len(y),dtype=int) for k in ['max','top3']}
    for a,b in outer.split(Xbp,y,sid):
        inner=GroupKFold(n_splits=4); sc={k:[] for k in mats}
        for ia,ib in inner.split(Xbp[a],y[a],sid[a]):
            for k,(M,kind) in mats.items():
                m=clf(kind); m.fit(M[a][ia],y[a][ia]); sc[k].append(balanced_accuracy_score(y[a][ib],m.predict(M[a][ib])))
        means={k:float(np.mean(v)) for k,v in sc.items()}; best=max(means,key=means.get); top3=sorted(means,key=means.get,reverse=True)[:3]
        probs={}
        for k,(M,kind) in mats.items():
            m=clf(kind); m.fit(M[a],y[a]); probs[k]=m.predict_proba(M[b])
        preds['max'][b]=probs[best].argmax(1); preds['top3'][b]=np.mean([probs[k] for k in top3],axis=0).argmax(1)
    out={'schema':'adftd_rep/v1','n':len(y),'cv':'A/F train-only nested patient 5-fold; test untouched','results':{k:met(y,v) for k,v in preds.items()}}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'adftd_rep.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for k,v in out['results'].items(): print(k,round(v['ba'],4),round(v['kappa'],4),round(v['weighted_f1'],4))
    return 0
if __name__=='__main__': raise SystemExit(main())
