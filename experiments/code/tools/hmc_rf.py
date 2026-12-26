#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_rf.py — HMC sleep staging R/F：30 s epochs，5 类 W/N1/N2/N3/R。

- 151 被试；每被试 1 个信号 EDF（8 导）+ 1 个 scoring txt；
- 固定 70/30 被试划分；F 用 task space plans，train 内被试 5 折选；test 一次；
- R：睡眠频带/EMG 先验连续分数。
"""

from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import edfio
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pipelines.candidate_space import load_space  # noqa: E402
BASE=Path('/home/argonaut/DataDisk/hmc-sleep-staging-1.1/haaglanden-medisch-centrum-sleep-staging-database-1.1/recordings')
FS=256.0; SEG=30
BANDS={'delta':(0.5,4.0),'theta':(4.0,8.0),'alpha':(8.0,13.0),'sigma':(12.0,15.0),'beta':(15.0,30.0)}
EEG=['EEG F4-M1','EEG C4-M1','EEG O2-M1','EEG C3-M2']
CLS={'Sleep stage W':0,'Sleep stage N1':1,'Sleep stage N2':2,'Sleep stage N3':3,'Sleep stage R':4}

def scoring(path):
    rows=[]
    for line in open(path,errors='ignore'):
        p=[x.strip() for x in line.split(',')]
        if len(p)>=5 and p[4] in CLS:
            try: onset=float(p[2])
            except: continue
            rows.append((onset,CLS[p[4]]))
    return rows

def one(sub):
    edf=BASE/f'{sub}.edf'; sc=BASE/f'{sub}_sleepscoring.txt'
    rows=scoring(sc); e=edfio.read_edf(str(edf)); labels=[s.label for s in e.signals]
    idx=[labels.index(c) for c in EEG if c in labels]
    if len(idx)<4: return None
    data=np.stack([e.signals[i].data for i in idx]).astype(np.float64)
    emg_i=labels.index('EMG chin') if 'EMG chin' in labels else None
    eog_i=labels.index('EOG E1-M2') if 'EOG E1-M2' in labels else None
    emg=e.signals[emg_i].data.astype(np.float64) if emg_i is not None else None
    eog=e.signals[eog_i].data.astype(np.float64) if eog_i is not None else None
    Fs=[]; ys=[]; em=[]; eo=[]
    for onset,y in rows:
        a=int(onset*FS); b=a+SEG*int(FS)
        if b>data.shape[1]: continue
        x=data[:,a:b]
        f,psd=welch(x,fs=FS,nperseg=256,noverlap=128,axis=-1)
        Fs.append(np.stack([np.log10(psd[:, (f>=lo)&(f<hi)].mean(axis=-1)+1e-12) for lo,hi in BANDS.values()],axis=0))
        ys.append(y)
        em.append(float(np.log10(np.var(emg[a:b])+1e-12)) if emg is not None else 0.0)
        eo.append(float(np.log10(np.var(eog[a:b])+1e-12)) if eog is not None else 0.0)
    if not ys: return None
    return np.array(Fs), np.array(ys), np.array(em), np.array(eo)

def clf(kind):
    if kind=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))

def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),
                      'weighted_f1':float(f1_score(y,p,average='weighted')),
                      'recall':[float(recall_score(y,p,labels=[k],average='macro')) for k in range(5)]}

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    subs=sorted({p.name[:-4] for p in BASE.glob('*.edf') if not p.name.endswith('_sleepscoring.edf')})
    data={}
    for i,s in enumerate(subs):
        r=one(s)
        if r is not None: data[s]=r
        if (i+1)%20==0: print('read',i+1,'keep',len(data),flush=True)
    subs=sorted(data); k=max(1,int(round(len(subs)*.7))); train=subs[:k]; test=subs[k:]
    def stack(ss):
        F=np.concatenate([data[s][0] for s in ss]); y=np.concatenate([data[s][1] for s in ss])
        emg=np.concatenate([data[s][2] for s in ss]); eog=np.concatenate([data[s][3] for s in ss])
        g=np.concatenate([[s]*len(data[s][1]) for s in ss]); return F,y,emg,eog,g
    Ftr,ytr,emtr,eotr,gtr=stack(train); Fte,yte,emte,eote,gte=stack(test)
    space=load_space('spaces/hmc-sleep-5class-v2.yaml'); bidx={n:i for i,n in enumerate(BANDS)}
    mats={}; mats_te={}
    for p in space['plans']:
        if p['family']=='bandpower5':
            mats[p['id']]=Ftr.reshape(len(Ftr),-1); mats_te[p['id']]=Fte.reshape(len(Fte),-1)
        else:
            mats[p['id']]=Ftr[:,bidx[p['band']],:].reshape(len(Ftr),-1)
            mats_te[p['id']]=Fte[:,bidx[p['band']],:].reshape(len(Fte),-1)
    rows=[]
    for p in space['plans']:
        bas=[]
        for a,b in GroupKFold(n_splits=5).split(mats[p['id']],ytr,gtr):
            m=clf(p['classifier']); m.fit(mats[p['id']][a],ytr[a]); bas.append(balanced_accuracy_score(ytr[b],m.predict(mats[p['id']][b])))
        rows.append({'plan':p['id'],'band':p['band'],'clf':p['classifier'],'cv_ba':float(np.mean(bas))})
    best=max(rows,key=lambda r:r['cv_ba']); p=next(x for x in space['plans'] if x['id']==best['plan'])
    m=clf(p['classifier']); m.fit(mats[p['id']],ytr); pred=m.predict(mats_te[p['id']])
    Fm=met(yte,pred)
    # R scores (train z)
    def rscore(F,emg):
        d=F[:,0,:].mean(1); th=F[:,1,:].mean(1); al=F[:,2,2]; sg=F[:,3,:].mean(1)
        z=lambda x:(x-x.mean())/(x.std()+1e-9)
        return np.stack([z(al)+z(emg)-z(d), z(th)-z(al)-z(d), z(sg), z(d), -z(emg)+z(th)+z(al)],axis=1)
    Rtr=rscore(Ftr,emtr); Rte=rscore(Fte,emte)
    rpred=Rte.argmax(1); Rm=met(yte,rpred)
    out={'schema':'hmc_rf/v1','subjects':{'n':len(subs),'train':len(train),'test':len(test)},
         'n_epochs':{'train':int(len(ytr)),'test':int(len(yte))},'space':{'id':space['space_id'],'hash':space['hash']},
         'F':{'selected':best,'test':Fm,'inner':rows},'R':{'test':Rm,'rule':'sleep band/EMG priors'},
         'chance':.2,'note':'fixed 70/30 subject split; test once'}
    outd=Path(args.out); outd.mkdir(parents=True,exist_ok=True); (outd/'hmc_rf.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print('selected',best); print('F',Fm); print('R',Rm); return 0

if __name__=='__main__': raise SystemExit(main())
