#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_hier.py — HMC 分层：W vs sleep，再 N1/N2/N3/R；train-only patient CV。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.hmc_rf import one, BASE  # noqa: E402
def clf(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    subs=sorted({p.name[:-4] for p in BASE.glob('*.edf') if not p.name.endswith('_sleepscoring.edf')}); rec={}
    for i,s in enumerate(subs):
        r=one(s)
        if r: rec[s]=r
        if (i+1)%30==0: print('read',i+1,'keep',len(rec),flush=True)
    X=[];y=[];g=[]
    for s,(F,yy,em,eo) in rec.items():
        n=len(F); flat=F.reshape(n,-1); ctx=np.concatenate([np.vstack([flat[0],flat[:-1]]),flat,np.vstack([flat[1:],flat[-1]])],axis=1)
        X.append(ctx); y.append(yy); g.append(np.array([s]*n))
    X=np.concatenate(X); y=np.concatenate(y); g=np.concatenate(g)
    pred=np.empty(len(y),dtype=int); s1=np.empty(len(y),dtype=int); s2=np.empty(len(y),dtype=int)
    for a,b in GroupKFold(n_splits=5).split(X,y,g):
        y1=(y[a]!=0).astype(int); m1=clf(); m1.fit(X[a],y1); p1=m1.predict(X[b])
        ma=a[y[a]!=0]; mb=b[y[b]!=0]; y2=y[ma]-1; m2=clf(); m2.fit(X[ma],y2); p2_all=m2.predict(X[b])
        for i,idx in enumerate(b): pred[idx]=0 if p1[i]==0 else int(p2_all[i])+1
    out={'schema':'hmc_hier/v1','n':len(y),'patients':len(rec),'cv':'patient 5-fold; train-only; test untouched','result':met(y,pred)}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'hmc_hier.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(out); return 0
if __name__=='__main__': raise SystemExit(main())
