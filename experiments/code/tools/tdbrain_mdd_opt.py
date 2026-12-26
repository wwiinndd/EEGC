#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_mdd_opt.py — TDBrain MDD vs healthy：OOF class-prior 调权。"""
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
    y=np.array([d['y'] for d in data]); ids=np.array([d['sid'] for d in data])
    tr,te=train_test_split(np.arange(len(data)),test_size=.3,stratify=y,random_state=20261113)
    X={}
    for i,d in enumerate(data):
        X[d['sid']]=feats(d['path']).reshape(-1)
        if (i+1)%100==0: print('read',i+1,flush=True)
    M=np.array([X[d['sid']] for d in data]); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'features.npz',X=M,y=y,ids=ids,tr=tr,te=te)
    oof=np.zeros((len(tr),2))
    for a,b in GroupKFold(n_splits=5).split(M[tr],y[tr],ids[tr]):
        m=clf('logreg');m.fit(M[tr][a],y[tr][a]);oof[b]=m.predict_proba(M[tr][b])
    rng=np.random.default_rng(20261113); best=(1.0,balanced_accuracy_score(y[tr],oof.argmax(1)),None)
    for _ in range(400):
        w=np.exp(rng.normal(0,.3,2)); w/=w.mean(); ba=balanced_accuracy_score(y[tr],(oof*w).argmax(1))
        if ba>best[1]: best=(best[0],ba,w)
    w=best[2] if best[2] is not None else np.ones(2)
    m=clf('logreg');m.fit(M[tr],y[tr]);proba=m.predict_proba(M[te])
    base=met(y[te],proba.argmax(1),proba[:,1]); tuned=met(y[te],(proba*w).argmax(1),proba[:,1])
    outd={'schema':'tdbrain_mdd_opt/v1','n':len(data),'oof_base_ba':float(best[1]),'weights':[float(x) for x in w],
          'eval_base':base,'eval_tuned':tuned,'note':'class-prior weights on train OOF; eval once (development)'}
    (out/'tdbrain_mdd_opt.json').write_text(json.dumps(outd,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(outd);return 0
if __name__=='__main__': raise SystemExit(main())
