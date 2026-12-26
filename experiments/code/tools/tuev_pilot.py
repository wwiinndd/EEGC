#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_pilot.py — TUEV 20 EDF 小规模 pilot：事件窗 + 背景，patient CV。"""
from __future__ import annotations
import argparse,json,random,sys
from pathlib import Path
import numpy as np
import edfio
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,cohen_kappa_score,f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
BASE=Path('/home/argonaut/DataDisk/Event/TUEV/v2.0.1/edf/train')
FS=256.0; BANDS=[(1,4),(4,8),(8,13),(13,30),(30,45)]
CH=['FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T3','T4','T5','T6','FZ','CZ','PZ']
LBL={1:1,2:2,3:3,4:4,5:5}  # spsw,gped,pled,eyem,artf
def clf(k):
    if k=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    recs=[p for p in BASE.rglob('*.rec') if p.stat().st_size>0]
    rng=random.Random(20261113); recs=rng.sample(recs,min(20,len(recs)))
    X=[];y=[];pat=[]
    for rec in recs:
        edf=rec.with_suffix('.edf')
        if not edf.exists(): continue
        events=[]
        for line in rec.read_text(errors='ignore').splitlines():
            p=[x.strip() for x in line.split(',')]
            if len(p)>=4 and p[3].isdigit() and int(p[3]) in LBL:
                events.append((int(p[0]),float(p[1]),float(p[2]),LBL[int(p[3])]))
        if not events: continue
        e=edfio.read_edf(str(edf)); labels=[s.label.replace('EEG ','').split('-')[0].upper() for s in e.signals]
        idx=[labels.index(c) for c in CH if c in labels]
        if len(idx)<10: continue
        data=np.stack([e.signals[i].data for i in idx]).astype(np.float64)
        pid=rec.parts[-2]
        used=[]
        for ch,a,b,lab in events:
            c=(a+b)/2; s=max(0,int((c-.5)*FS)); t=s+int(FS)
            if t>data.shape[1]: continue
            x=data[:,s:t]
            f,p=welch(x,fs=FS,nperseg=256,noverlap=128,axis=-1)
            X.append(np.stack([np.log10(p[:,(f>=lo)&(f<hi)].mean(1)+1e-12) for lo,hi in BANDS],axis=0).reshape(-1))
            y.append(lab); pat.append(pid); used.append((s,t))
        # background: equal count, random 1s not overlapping events
        for _ in range(len(used)):
            s=rng.randint(0,max(1,data.shape[1]-int(FS))); t=s+int(FS)
            if any(not (t<=a or s>=b) for a,b in used): continue
            x=data[:,s:t]; f,p=welch(x,fs=FS,nperseg=256,noverlap=128,axis=-1)
            X.append(np.stack([np.log10(p[:,(f>=lo)&(f<hi)].mean(1)+1e-12) for lo,hi in BANDS],axis=0).reshape(-1))
            y.append(0); pat.append(pid)
    X=np.array(X);y=np.array(y);pat=np.array(pat)
    out={'schema':'tuev_pilot/v1','n':len(y),'edfs':len(set(pat)),'classes':{str(k):int((y==k).sum()) for k in sorted(set(y))}}
    for k in ('lda','logreg'):
        pred=np.empty(len(y),dtype=int)
        for a,b in GroupKFold(n_splits=min(5,len(set(pat)))).split(X,y,pat):
            m=clf(k); m.fit(X[a],y[a]); pred[b]=m.predict(X[b])
        out[k]=met(y,pred)
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'tuev_pilot.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(out); return 0
if __name__=='__main__': raise SystemExit(main())
