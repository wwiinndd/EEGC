#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_automl.py — TUSL nested patient CV：自动比较 plan 选择/集成策略。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'pipelines'))
from tools.tusl_rf import anns, edf_segments, feats  # noqa: E402
from pipelines.candidate_space import load_space  # noqa: E402
from pipelines.primitives import bandpass_epochs, covariance_features  # noqa: E402
FS=256.0; BIDX={n:i for i,n in enumerate(['delta','theta','alpha','beta','gamma'])}

def clf(kind):
    if kind=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))

def metrics(y,p):
    return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),
            'weighted_f1':float(f1_score(y,p,average='weighted'))}

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    X,y,pat=edf_segments(anns()); F=feats(X); space=load_space('spaces/tusl-3class-v1.yaml')
    mats={}
    for pl in space['plans']:
        if pl['family']=='bandpower': mats[pl['id']]=F[:,BIDX[pl['band']],:].reshape(len(F),-1)
        else:
            lo,hi=dict(delta=(1,4),theta=(4,8),alpha=(8,13),beta=(13,30))[pl['band']]
            mats[pl['id']]=covariance_features(bandpass_epochs(X,FS,(lo,hi)))
    plans=[p['id'] for p in space['plans']]; kinds={p['id']:p['classifier'] for p in space['plans']}
    outer=GroupKFold(n_splits=5); preds={k:np.empty(len(y),dtype=int) for k in ['max','one_se','ens_all','ens_top3','fixed_theta','fixed_beta']}
    chosen=[]
    for a,b in outer.split(F,y,pat):
        # inner selection on train
        inner=GroupKFold(n_splits=4); scores={p:[] for p in plans}
        for ia,ib in inner.split(F[a],y[a],pat[a]):
            for p in plans:
                m=clf(kinds[p]); m.fit(mats[p][a][ia],y[a][ia]); scores[p].append(balanced_accuracy_score(y[a][ib],m.predict(mats[p][a][ib])))
        means={p:float(np.mean(v)) for p,v in scores.items()}; ses={p:float(np.std(v)/np.sqrt(len(v))) for p,v in scores.items()}
        best=max(means,key=means.get); thr=means[best]-ses[best]
        one_se=next(p for p in plans if means[p]>=thr)
        top3=sorted(means,key=means.get,reverse=True)[:3]
        chosen.append({'best':best,'one_se':one_se,'top3':top3})
        # fit on outer train, predict outer test; collect probe
        probs={}
        for p in plans:
            m=clf(kinds[p]); m.fit(mats[p][a],y[a]); probs[p]=m.predict_proba(mats[p][b])
        preds['max'][b]=probs[best].argmax(1)
        preds['one_se'][b]=probs[one_se].argmax(1)
        preds['ens_all'][b]=np.mean([probs[p] for p in plans],axis=0).argmax(1)
        preds['ens_top3'][b]=np.mean([probs[p] for p in top3],axis=0).argmax(1)
        preds['fixed_theta'][b]=probs['p01'].argmax(1)
        preds['fixed_beta'][b]=probs['p03'].argmax(1)
    out={'schema':'tusl_automl/v1','n':len(y),'patients':len(set(pat)),
         'cv':'nested patient 5-fold (inner 4-fold selection); no test',
         'space':space['space_id'],'results':{k:metrics(y,v) for k,v in preds.items()},
         'chosen_counts':{k:sum(1 for c in chosen if c[k]==p) for k in ['best','one_se'] for p in plans},
         'chosen':chosen}
    pth=Path(args.out); pth.mkdir(parents=True,exist_ok=True)
    (pth/'tusl_automl.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for k,v in sorted(out['results'].items(),key=lambda x:-x[1]['ba']): print(k,round(v['ba'],4),round(v['kappa'],4),round(v['weighted_f1'],4))
    return 0
if __name__=='__main__': raise SystemExit(main())
