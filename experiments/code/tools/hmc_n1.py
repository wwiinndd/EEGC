#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_n1.py — HMC N1 vs 非 N1 二分类；train-only patient CV。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.hmc_rf import one, BASE  # noqa: E402
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    subs=sorted({p.name[:-4] for p in BASE.glob('*.edf') if not p.name.endswith('_sleepscoring.edf')}); rec={}
    for i,s in enumerate(subs):
        r=one(s)
        if r: rec[s]=r
        if (i+1)%40==0: print('read',i+1,flush=True)
    X=[];y=[];g=[]
    for s,(F,yy,em,eo) in rec.items():
        n=len(F); flat=F.reshape(n,-1); ctx=np.concatenate([np.vstack([flat[0],flat[:-1]]),flat,np.vstack([flat[1:],flat[-1]])],axis=1)
        X.append(ctx); y.append((yy==1).astype(int)); g.append(np.array([s]*n))
    X=np.concatenate(X); y=np.concatenate(y); g=np.concatenate(g)
    pred=np.empty(len(y),dtype=int); prob=np.empty(len(y))
    for a,b in GroupKFold(n_splits=5).split(X,y,g):
        m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0)); m.fit(X[a],y[a])
        prob[b]=m.predict_proba(X[b])[:,1]; pred[b]=(prob[b]>=.5).astype(int)
    out={'schema':'hmc_n1/v1','n':len(y),'n1_ratio':float(y.mean()),'cv':'patient 5-fold; train-only; test untouched',
         'ba':float(balanced_accuracy_score(y,pred)),'auc':float(roc_auc_score(y,prob))}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'hmc_n1.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(out); return 0
if __name__=='__main__': raise SystemExit(main())
