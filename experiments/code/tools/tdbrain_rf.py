#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_rf.py — TDBrain 2 类（HEALTHY vs 其他诊断）restEC R/F。"""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import mne
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score,roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pipelines.candidate_space import load_space  # noqa: E402
BASE=Path('/home/argonaut/DataDisk/TDBRAIN_Dataset_V3_1_Encr/TDBRAIN_Dataset_V3_1')
FS=500.0; BANDS={'delta':(1,4),'theta':(4,8),'alpha':(8,13),'beta':(13,30),'gamma':(30,45)}
CH=['Fp1','Fp2','F7','F3','Fz','F4','F8','FC3','FCz','FC4','T7','C3','Cz','C4','T8','CP3','CPz','CP4','P7','P3','Pz','P4','P8','O1','Oz','O2']
def clf(k):
    if k=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',C=1.0))
def feats(path):
    raw=mne.io.read_raw_bdf(str(path),preload=True,verbose='ERROR')
    names=raw.ch_names; idx=[names.index(c) for c in CH if c in names]; data=raw.get_data()[idx]
    f,p=welch(data,fs=FS,nperseg=1024,noverlap=512,axis=-1)
    return np.stack([np.log10(p[:,(f>=lo)&(f<hi)].mean(1)+1e-12) for lo,hi in BANDS.values()],axis=0) # (5,ch)
def met(y,p,proba):
    return {'ba':float(balanced_accuracy_score(y,p)),'auc':float(roc_auc_score(y,proba)),'kappa':float(cohen_kappa_score(y,p)),
            'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    rows=list(csv.DictReader(open('data/imports/tdbrain/participants.csv',encoding='utf-8')))
    data=[]; seen=set()
    for r in rows:
        ind=r['indication'].strip()
        if ind in ('','nan','UNKNOWN'): continue
        sid=r['TDBRAIN_ID']; d=BASE/sid/'ses-1'/'eeg'; fs=list(d.glob('*_task-restEC_eeg.bdf')) if d.is_dir() else []
        if not fs or sid in seen: continue
        seen.add(sid); y=0 if ind.upper()=='HEALTHY' else 1
        data.append({'sid':sid,'y':y,'path':fs[0],'ind':ind})
    print('labeled',len(data),'healthy',sum(1 for d in data if d['y']==0),'other',sum(1 for d in data if d['y']==1),flush=True)
    y=np.array([d['y'] for d in data]); ids=np.array([d['sid'] for d in data])
    tr,te=train_test_split(np.arange(len(data)),test_size=.3,stratify=y,random_state=20261113)
    X={}
    for i,d in enumerate(data):
        X[d['sid']]=feats(d['path'])
        if (i+1)%50==0: print('read',i+1,flush=True)
    space=load_space('spaces/tdbrain-2class-v1.yaml'); bidx={n:i for i,n in enumerate(BANDS)}
    mats={};mats_te={}
    for pl in space['plans']:
        if pl['family']=='bandpower5':
            mats[pl['id']]=np.array([X[d['sid']].reshape(-1) for d in data]); mats_te[pl['id']]=mats[pl['id']][te]
        else:
            mats[pl['id']]=np.array([X[d['sid']][bidx[pl['band']]] for d in data]); mats_te[pl['id']]=mats[pl['id']][te]
    rows2=[]
    for pl in space['plans']:
        M=mats[pl['id']]; bas=[]
        for a,b in GroupKFold(n_splits=5).split(M[tr],y[tr],ids[tr]):
            m=clf(pl['classifier']);m.fit(M[tr][a],y[tr][a]);bas.append(balanced_accuracy_score(y[tr][b],m.predict(M[tr][b])))
        rows2.append({'plan':pl['id'],'family':pl['family'],'band':pl['band'],'clf':pl['classifier'],'cv_ba':float(np.mean(bas))})
    best=max(rows2,key=lambda r:r['cv_ba']); pl=next(x for x in space['plans'] if x['id']==best['plan'])
    m=clf(pl['classifier']);m.fit(mats[pl['id']][tr],y[tr]);proba=m.predict_proba(mats_te[pl['id']])[:,1];pred=(proba>=.5).astype(int)
    out={'schema':'tdbrain_rf/v1','n':len(data),'split':{'train':len(tr),'test':len(te),'healthy':int((y==0).sum()),'other':int((y==1).sum())},
         'space':{'id':space['space_id'],'hash':space['hash']},'F':{'selected':best,'plans':rows2,'test':met(y[te],pred,proba)},
         'chance':.5,'note':'HEALTHY vs other non-unknown diagnosis; restEC; fixed 70/30 stratified; test once'}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'tdbrain_rf.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print('selected',best);print('eval',out['F']['test']);return 0
if __name__=='__main__': raise SystemExit(main())
