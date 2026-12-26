#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_pilot.py — TUSL 试点：固定 patient split，F 走 task space，R 用溯源规则。

- split: runs/exp084-tusl-pilot-20261113/split.json（8 患者 test，63 段；30 患者 train，236 段）
- F: `spaces/tusl-3class-v1.yaml` 的 6 个 plans；train 内患者 4 折选，test 一次
- R: R-TUSL-1（slow vs bckg，有来源）；R-TUSL-2（seiz，exploratory，标【推断】）
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'pipelines'))
from tools.tusl_rf import anns, edf_segments, feats, BANDS  # noqa: E402
from pipelines.candidate_space import load_space  # noqa: E402
from pipelines.primitives import bandpass_epochs, covariance_features  # noqa: E402

FS=256.0
BIDX={name:i for i,name in enumerate(['delta','theta','alpha','beta','gamma'])}

def clf(kind):
    if kind=='lda': return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))

def metrics(y,p):
    return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),
            'weighted_f1':float(f1_score(y,p,average='weighted')),
            'recall':[float(recall_score(y,p,labels=[k],average='macro')) for k in (0,1,2)]}

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    X,y,pat=edf_segments(anns()); F=feats(X)
    split=json.load(open('runs/exp084-tusl-pilot-20261113/split.json'))
    test_p=set(split['test_patients']); train_p=set(split['train_patients'])
    tr=np.array([p in train_p for p in pat]); te=np.array([p in test_p for p in pat])
    space=load_space('spaces/tusl-3class-v1.yaml')
    # precompute plan features
    mats={}
    for plan in space['plans']:
        b=plan['band']; fam=plan['family']
        if fam=='bandpower':
            mats[plan['id']]=F[:,BIDX[b],:].reshape(len(F),-1)
        elif fam=='covariance':
            lo,hi=dict(delta=(1,4),theta=(4,8),alpha=(8,13),beta=(13,30))[b]
            Xf=bandpass_epochs(X,FS,(lo,hi)); mats[plan['id']]=covariance_features(Xf)
        else:
            raise ValueError(fam)
    ytr=y[tr]; ptr=pat[tr]
    rows=[]
    for plan in space['plans']:
        mat=mats[plan['id']]
        bas=[]
        for a,b in GroupKFold(n_splits=4).split(mat[tr],ytr,ptr):
            m=clf(plan['classifier']); m.fit(mat[tr][a],ytr[a]); bas.append(balanced_accuracy_score(ytr[b],m.predict(mat[tr][b])))
        rows.append({'plan':plan['id'],'band':plan['band'],'family':plan['family'],'clf':plan['classifier'],'cv_ba':float(np.mean(bas))})
    best=max(rows,key=lambda r:r['cv_ba'])
    p=next(x for x in space['plans'] if x['id']==best['plan'])
    m=clf(p['classifier']); m.fit(mats[p['id']][tr],y[tr]); pred=m.predict(mats[p['id']][te])
    Fm=metrics(y[te],pred)
    # R
    slow=F[:,0:2,:].mean(axis=(1,2)); alpha=F[:,2,:].mean(1); beta=F[:,3,:].mean(1); amp=F.mean(axis=(1,2))
    z=lambda x:(x-x.mean())/(x.std()+1e-9)
    R=np.stack([z(alpha)-z(slow), z(slow)-z(alpha), z(amp)+.3*z(beta)],axis=1)
    rpred=R.argmax(axis=1)
    Rm=metrics(y[te],rpred[te])
    # train fit stats only for audit
    out={'schema':'tusl_pilot/v1','split':split,'space':{'id':space['space_id'],'hash':space['hash'],'plans':space['n_plans']},
         'F':{'selected':best,'test':Fm,'inner':rows},
         'R':{'rules':['R-TUSL-1 (active)','R-TUSL-2 (exploratory, 【推断】)'],'test':Rm},
         'note':'TUSL pilot; split fixed before test; F plans from task space; test once'}
    pth=Path(args.out); pth.mkdir(parents=True,exist_ok=True)
    (pth/'tusl_pilot.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print('selected',best); print('F test',Fm); print('R test',Rm); return 0

if __name__=='__main__': raise SystemExit(main())
