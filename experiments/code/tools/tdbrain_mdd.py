#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_mdd.py — TDBrain MDD vs HEALTHY（restEC，固定 70/30）。"""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score,roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tools.tdbrain_rf import BASE, feats, clf  # noqa: E402
def met(y,p,proba): return {'ba':float(balanced_accuracy_score(y,p)),'auc':float(roc_auc_score(y,proba)),
                            'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    rows=list(csv.DictReader(open('data/imports/tdbrain/participants.csv',encoding='utf-8')))
    data=[]; seen=set()
    for r in rows:
        ind=r['indication'].strip().upper()
        if ind not in ('MDD','HEALTHY'): continue
        sid=r['TDBRAIN_ID']; d=BASE/sid/'ses-1'/'eeg'; fs=list(d.glob('*_task-restEC_eeg.bdf')) if d.is_dir() else []
        if not fs or sid in seen: continue
        seen.add(sid); data.append({'sid':sid,'y':0 if ind=='HEALTHY' else 1,'path':fs[0]})
    print('n',len(data),'healthy',sum(1 for d in data if d['y']==0),'MDD',sum(1 for d in data if d['y']==1),flush=True)
    y=np.array([d['y'] for d in data]); ids=np.array([d['sid'] for d in data])
    tr,te=train_test_split(np.arange(len(data)),test_size=.3,stratify=y,random_state=20261113)
    X={}
    for i,d in enumerate(data):
        X[d['sid']]=feats(d['path']).reshape(-1)
        if (i+1)%50==0: print('read',i+1,flush=True)
    M=np.array([X[d['sid']] for d in data])
    rows2=[]
    for kind in ('lda','logreg'):
        bas=[]
        for a,b in GroupKFold(n_splits=5).split(M[tr],y[tr],ids[tr]):
            m=clf(kind);m.fit(M[tr][a],y[tr][a]);bas.append(balanced_accuracy_score(y[tr][b],m.predict(M[tr][b])))
        rows2.append({'clf':kind,'cv_ba':float(np.mean(bas))})
    best=max(rows2,key=lambda r:r['cv_ba']);m=clf(best['clf']);m.fit(M[tr],y[tr]);proba=m.predict_proba(M[te])[:,1];pred=(proba>=.5).astype(int)
    out={'schema':'tdbrain_mdd/v1','n':len(data),'split':{'train':len(tr),'test':len(te),'healthy':int((y==0).sum()),'mdd':int((y==1).sum())},
         'plans':rows2,'selected':best,'test':met(y[te],pred,proba),'chance':.5,
         'note':'MDD vs HEALTHY; restEC; fixed 70/30 stratified; test once'}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'tdbrain_mdd.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(out);return 0
if __name__=='__main__': raise SystemExit(main())
