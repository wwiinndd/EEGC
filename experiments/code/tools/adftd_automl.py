#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_automl.py — ADFTD Stage2（A vs F）nested CV 自动策略比较；test 不动。"""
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
from tools.adftd_rf import subjects,read_feats,GROUP  # noqa: E402
from pipelines.candidate_space import load_space  # noqa: E402
BIDX={'delta':0,'theta':1,'alpha':2,'beta':3,'gamma':4}
def clf(k):
    if k=='lda': return make_pipeline(StandardScaler(),LDA(solver='lsqr',shrinkage='auto'))
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',C=1.0))
def met(y,p): return {'ba':float(balanced_accuracy_score(y,p)),'kappa':float(cohen_kappa_score(y,p)),'weighted_f1':float(f1_score(y,p,average='weighted'))}
def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(argv)
    items=subjects(); train,test=[],[]
    for g in sorted(GROUP.values()):
        gs=sorted([it for it in items if it['group']==g],key=lambda x:x['sid']); k=max(1,int(round(len(gs)*.7))); train+=gs[:k]; test+=gs[k:]
    # only train A/F, file-level mean features
    tr=[it for it in train if it['group']!=GROUP['C']]
    F=[]; y=[]; pat=[]
    for it in tr:
        F.append(read_feats(it['path']).mean(axis=0)); y.append(1 if it['group']==GROUP['F'] else 0); pat.append(it['sid'])
    F=np.array(F); y=np.array(y); pat=np.array(pat)
    space=load_space('spaces/adftd-3class-v1.yaml')
    plans=[p for p in space['plans'] if p['family']=='bandpower']
    mats={p['id']:F[:,BIDX[p['band']],:].reshape(len(F),-1) for p in plans}
    def fitpred(pid,a,b):
        p=next(x for x in plans if x['id']==pid); m=clf(p['classifier']); m.fit(mats[pid][a],y[a]); return m.predict_proba(mats[pid][b])[:,1]
    outer=GroupKFold(n_splits=5); preds={k:np.empty(len(y),dtype=int) for k in ['max','one_se','ens_all','ens_top3','fixed_theta','fixed_beta']}
    for a,b in outer.split(F,y,pat):
        inner=GroupKFold(n_splits=4); scores={p['id']:[] for p in plans}
        for ia,ib in inner.split(F[a],y[a],pat[a]):
            for p in plans: scores[p['id']].append(balanced_accuracy_score(y[a][ib], (fitpred(p['id'],a[ia],a[ib])>=.5).astype(int)))
        means={k:float(np.mean(v)) for k,v in scores.items()}; ses={k:float(np.std(v)/np.sqrt(len(v))) for k,v in scores.items()}
        best=max(means,key=means.get); thr=means[best]-ses[best]; one=next(k for k in means if means[k]>=thr)
        top3=sorted(means,key=means.get,reverse=True)[:3]
        probs={p['id']:fitpred(p['id'],a,b) for p in plans}
        preds['max'][b]=(probs[best]>=.5).astype(int); preds['one_se'][b]=(probs[one]>=.5).astype(int)
        preds['ens_all'][b]=(np.mean(list(probs.values()),axis=0)>=.5).astype(int)
        preds['ens_top3'][b]=(np.mean([probs[k] for k in top3],axis=0)>=.5).astype(int)
        preds['fixed_theta'][b]=(probs['p01']>=.5).astype(int); preds['fixed_beta'][b]=(probs['p03']>=.5).astype(int)
    out={'schema':'adftd_automl/v1','n':len(y),'note':'Stage2 A vs F; train-only nested patient CV; test untouched',
         'space':space['space_id'],'results':{k:met(y,v) for k,v in preds.items()}}
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);(p/'adftd_automl.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for k,v in sorted(out['results'].items(),key=lambda x:-x[1]['ba']): print(k,round(v['ba'],4),round(v['kappa'],4),round(v['weighted_f1'],4))
    return 0
if __name__=='__main__': raise SystemExit(main())
