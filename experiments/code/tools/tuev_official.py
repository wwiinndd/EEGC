#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_official.py — TUEV 官方 refine train/eval 的 R/F。

⚠️ **eval 已在 exp099/exp100/exp127 用过**；重跑会再次读取 eval，除非有新的预注册，否则不要跑。

数据：TUEV_refine/processed_train|eval/*.pkl；signal (16,1000) @500Hz(2s)；
label 1=spsw,2=gped,3=pled,4=eyem,5=artf,6=bckg。
F: task space plans；train 内 patient CV 选，eval 一次。
"""
from __future__ import annotations
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score,recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pipelines.candidate_space import load_space  # noqa: E402
BASE=Path('/home/argonaut/DataDisk/Event/TUEV/v2.0.1/TUEV_refine')
FS=500.0; BANDS={'delta':(1,4),'theta':(4,8),'alpha':(8,13),'beta':(13,30),'gamma':(30,45)}
MAP={1:0,2:1,3:2,4:3,5:4,6:5}
def clf(k):
    if k=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',C=1.0))
def feats(sig):
    f,p=welch(sig,fs=FS,nperseg=256,noverlap=128,axis=-1)
    return np.stack([np.log10(p[:,(f>=lo)&(f<hi)].mean(1)+1e-12) for lo,hi in BANDS.values()],axis=0) # (5,16)
def load(split):
    X=[];y=[];g=[]
    for p in sorted((BASE/split).glob('*.pkl')):
        with open(p,'rb') as f:o=pickle.load(f)
        # 注意：g = 文件名首段。train 是患者 id（aaaaaXXX_...），但 eval 是**类名前缀**
        # （bckg_/spsw_/gped_/pled_），所以 eval 的 g 不能当患者 id 用（见 CORRECTION.md）。
        X.append(feats(o['signal'])); y.append(MAP.get(int(np.atleast_1d(o['label'])[0]),-1)); g.append(p.name.split('_')[0])
    X=np.array(X);y=np.array(y);g=np.array(g); m=y>=0
    return X[m],y[m],g[m]
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted')),
                      'recall':[float(recall_score(y,p,labels=[k],average='macro')) for k in range(6)]}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    print('loading train',flush=True); Xtr,ytr,gtr=load('processed_train'); print('train',Xtr.shape,flush=True)
    print('loading eval',flush=True); Xte,yte,gte=load('processed_eval'); print('eval',Xte.shape,flush=True)
    space=load_space('spaces/tuev-6class-v1.yaml'); bidx={n:i for i,n in enumerate(BANDS)}
    mats={};mats_te={}
    for pl in space['plans']:
        if pl['family']=='bandpower5':
            mats[pl['id']]=Xtr.reshape(len(Xtr),-1); mats_te[pl['id']]=Xte.reshape(len(Xte),-1)
        else:
            mats[pl['id']]=Xtr[:,bidx[pl['band']],:].reshape(len(Xtr),-1); mats_te[pl['id']]=Xte[:,bidx[pl['band']],:].reshape(len(Xte),-1)
    rows=[]
    for pl in space['plans']:
        bas=[]
        for a,b in GroupKFold(n_splits=5).split(mats[pl['id']],ytr,gtr):
            m=clf(pl['classifier']); m.fit(mats[pl['id']][a],ytr[a]); bas.append(balanced_accuracy_score(ytr[b],m.predict(mats[pl['id']][b])))
        rows.append({'plan':pl['id'],'family':pl['family'],'band':pl['band'],'clf':pl['classifier'],'cv_ba':float(np.mean(bas))})
    best=max(rows,key=lambda r:r['cv_ba']); pl=next(x for x in space['plans'] if x['id']==best['plan'])
    m=clf(pl['classifier']); m.fit(mats[pl['id']],ytr); pred=m.predict(mats_te[pl['id']])
    out={'schema':'tuev_official/v1','train':len(ytr),'eval':len(yte),
         'patients':{'train':len(set(gtr))},
         'eval_groups_note':'eval 文件名以类名开头，set(gte) 是类数(4)不是患者数；eval = 80 recording id / 159 EDF，患者身份不可恢复',
         'space':{'id':space['space_id'],'hash':space['hash']},'F':{'selected':best,'plans':rows,'eval':met(yte,pred)},
         'class_map':{'0':'spsw','1':'gped','2':'pled','3':'eyem','4':'artf','5':'bckg'},'chance':1/6,
         'note':'official TUEV refine train/eval; F selected train patient CV; eval once'}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'tuev_official.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print('selected',best); print('eval',out['F']['eval']); return 0
if __name__=='__main__': raise SystemExit(main())
