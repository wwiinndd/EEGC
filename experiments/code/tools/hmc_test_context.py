#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_test_context.py — HMC 固定 70/30：上下文 logreg test（开发估计）。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.hmc_rf import one, clf, BASE  # noqa: E402
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    subs=sorted({p.name[:-4] for p in BASE.glob('*.edf') if not p.name.endswith('_sleepscoring.edf')}); rec={}
    for i,s in enumerate(subs):
        r=one(s)
        if r: rec[s]=r
        if (i+1)%30==0: print('read',i+1,'keep',len(rec),flush=True)
    subs=sorted(rec); k=max(1,int(round(len(subs)*.7))); train=subs[:k]; test=subs[k:]
    def build(ss):
        X=[];y=[]
        for s in ss:
            F,yy,em,eo=rec[s]; flat=F.reshape(len(F),-1)
            ctx=np.concatenate([np.vstack([flat[0],flat[:-1]]),flat,np.vstack([flat[1:],flat[-1]])],axis=1)
            X.append(ctx); y.append(yy)
        return np.concatenate(X),np.concatenate(y)
    Xtr,ytr=build(train); Xte,yte=build(test)
    m=clf('logreg'); m.fit(Xtr,ytr); pred=m.predict(Xte)
    out={'schema':'hmc_test_context/v1','subjects':{'train':len(train),'test':len(test)},
         'n_epochs':{'train':len(ytr),'test':len(yte)},'test':met(yte,pred),
         'note':'±1 epoch context; fixed 70/30; test reused (development)'}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'hmc_test_context.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(out); return 0
if __name__=='__main__': raise SystemExit(main())
