#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_opt.py — TUEV 官方 refine：缓存特征 + OOF class-prior 权重优化。"""
from __future__ import annotations
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score,recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
BASE=Path('/home/argonaut/DataDisk/Event/TUEV/v2.0.1/TUEV_refine'); FS=500.0
BANDS=[(1,4),(4,8),(8,13),(13,30),(30,45)]; MAP={1:0,2:1,3:2,4:3,5:4,6:5}
def feats(sig):
    f,p=welch(sig,fs=FS,nperseg=256,noverlap=128,axis=-1)
    return np.stack([np.log10(p[:,(f>=lo)&(f<hi)].mean(1)+1e-12) for lo,hi in BANDS],axis=0).reshape(-1)
def load(split):
    X=[];y=[];g=[]
    for p in sorted((BASE/split).glob('*.pkl')):
        with open(p,'rb') as f:o=pickle.load(f)
        X.append(feats(o['signal'])); y.append(MAP.get(int(np.atleast_1d(o['label'])[0]),-1)); g.append(p.name.split('_')[0])
    X=np.array(X);y=np.array(y);g=np.array(g);m=y>=0;return X[m],y[m],g[m]
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',C=1.0))
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted')),
                      'recall':[float(recall_score(y,p,labels=[k],average='macro')) for k in range(6)]}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    print('load train',flush=True); Xtr,ytr,gtr=load('processed_train'); print(Xtr.shape,flush=True)
    print('load eval',flush=True); Xte,yte,gte=load('processed_eval'); print(Xte.shape,flush=True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'features.npz',Xtr=Xtr,ytr=ytr,gtr=gtr,Xte=Xte,yte=yte,gte=gte)
    oof=np.zeros((len(ytr),6))
    for a,b in GroupKFold(n_splits=5).split(Xtr,ytr,gtr):
        m=clf();m.fit(Xtr[a],ytr[a]);oof[b]=m.predict_proba(Xtr[b])
    base_pred=oof.argmax(1);base_ba=balanced_accuracy_score(ytr,base_pred)
    rng=np.random.default_rng(20261113); best=(1.0,base_ba,None)
    for _ in range(400):
        w=np.exp(rng.normal(0,.35,6)); w/=w.mean()
        ba=balanced_accuracy_score(ytr,(oof*w).argmax(1))
        if ba>best[1]: best=(best[0],ba,w)
    w=best[2] if best[2] is not None else np.ones(6)
    m=clf();m.fit(Xtr,ytr);proba=m.predict_proba(Xte)
    base=met(yte,proba.argmax(1)); tuned=met(yte,(proba*w).argmax(1))
    outd={'schema':'tuev_opt/v1','train':len(ytr),'eval':len(yte),'oof_base_ba':float(base_ba),
          'weights':[float(x) for x in w],'eval_base':base,'eval_tuned':tuned,
          'note':'class-prior weights tuned on train OOF only; eval once'}
    (out/'tuev_opt.json').write_text(json.dumps(outd,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(outd);return 0
if __name__=='__main__': raise SystemExit(main())
