#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_context.py — HMC train-only：单 epoch vs ±1 epoch 上下文 vs EMG/EOG。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.hmc_rf import one  # noqa: E402
BASE=Path('/home/argonaut/DataDisk/hmc-sleep-staging-1.1/haaglanden-medisch-centrum-sleep-staging-database-1.1/recordings')
def clf(k):
    if k=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    subs=sorted({p.name[:-4] for p in BASE.glob('*.edf') if not p.name.endswith('_sleepscoring.edf')})
    rec={}
    for i,s in enumerate(subs):
        r=one(s)
        if r: rec[s]=r
        if (i+1)%30==0: print('read',i+1,'keep',len(rec),flush=True)
    # build context features per subject
    Xcur=[]; Xctx=[]; Xaug=[]; y=[]; g=[]
    for s,(F,yy,em,eo) in rec.items():
        n=len(F); flat=F.reshape(n,-1)
        ctx=np.concatenate([np.vstack([flat[0],flat[:-1]]),flat,np.vstack([flat[1:],flat[-1]])],axis=1)
        aug=np.concatenate([flat,em[:,None],eo[:,None]],axis=1)
        augctx=np.concatenate([ctx,em[:,None],eo[:,None]],axis=1)
        Xcur.append(flat); Xctx.append(ctx); Xaug.append(aug); y.append(yy); g.append(np.array([s]*n))
    Xcur=np.concatenate(Xcur); Xctx=np.concatenate(Xctx); Xaug=np.concatenate(Xaug); y=np.concatenate(y); g=np.concatenate(g)
    out={}
    for name,X in [('current_allband',Xcur),('context_pm1',Xctx),('current_emg_eog',Xaug)]:
        for k in ('lda','logreg'):
            pred=np.empty(len(y),dtype=int)
            for a,b in GroupKFold(n_splits=5).split(X,y,g):
                m=clf(k); m.fit(X[a],y[a]); pred[b]=m.predict(X[b])
            out[f'{name}_{k}']=met(y,pred)
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True)
    (p/'hmc_context.json').write_text(json.dumps({'n_epochs':len(y),'patients':len(rec),'cv':'patient 5-fold; train-only; test untouched','results':out},ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for k,v in sorted(out.items(),key=lambda x:-x[1]['ba']): print(k,round(v['ba'],4),round(v['kappa'],4),round(v['weighted_f1'],4))
    return 0
if __name__=='__main__': raise SystemExit(main())
