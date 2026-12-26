#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deap_trial_feats.py — DEAP trial 级特征/标签策略快速验证（无 DL）。"""
> ⚠️ 2026-11-12：`.dat` 的 valence/arousal 标签部分为 `9−x`，本工具用 `.dat` labels 的结果不可用于新实验；
> 见 `notes/deap-python-label-corruption-2026-11-12.md`。新代码请用 `.mat`/CSV labels（参考 `tools/deap_trial_feats_fixed.py`）。

from __future__ import annotations
import argparse, json, pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs

SFREQ=128; START=384
BANDS=[(1,4),(4,8),(8,13),(13,30),(30,45)]

def main(argv=None)->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="/home/argonaut/DataDisk/Emotion/DEAP/data_preprocessed_python")
    ap.add_argument("--dim",choices=("valence","arousal"),default="valence")
    ap.add_argument("--out",required=True)
    args=ap.parse_args(argv); col=0 if args.dim=="valence" else 1
    subs=[f"s{i:02d}" for i in range(1,25)]
    Fs=[]; ys=[]; ss=[]; rr=[]
    for s in subs:
        with open(Path(args.data_dir)/f"{s}.dat","rb") as fh: d=pickle.load(fh,encoding="latin1")
        X=np.asarray(d["data"],dtype=np.float64)[:,:32,START:START+60*SFREQ]
        r=np.asarray(d["labels"],dtype=float)[:,col]
        # 每 trial 的 5 频带 log power（通道平均）+ 前后不对称
        per_ch=[]
        for b in BANDS:
            per_ch.append(np.log(np.var(bandpass_epochs(X,SFREQ,b),axis=-1)+1e-12))  # (40,32)
        per_ch=np.stack(per_ch,axis=1)  # (40,5,32)
        P=per_ch.mean(axis=2)  # (40,5)
        # 前额不对称：F4-F3 (alpha), F8-F7 (beta)
        F3,F4,F7,F8=2,19,3,20
        dasm=per_ch[:,2,F4]-per_ch[:,2,F3]  # alpha
        rasm=per_ch[:,3,F8]-per_ch[:,3,F7]  # beta
        P=np.concatenate([P,dasm[:,None],rasm[:,None]],axis=1)  # (40,7)
        Fs.append(P); ys.append(r); ss.extend([s]*40); rr.extend(r.tolist())
    P=np.concatenate(Fs); y=np.concatenate(ys); ss=np.asarray(ss)
    res={"dim":args.dim,"n_trials":len(y),"pos_gt5":int((y>5).sum()),"neg_lt5":int((y<5).sum())}
    for pol in ("gt5","median"):
        if pol=="gt5":
            lab=(y>5).astype(int); m=np.ones(len(y),bool)
        else:
            lab=(y>np.median(y)).astype(int); m=np.ones(len(y),bool)
        Pm=P[m]; lm=lab[m]; sm=ss[m]
        for clf_name in ("lda","logreg_bal"):
            e0=[]
            for s in subs:
                ix=np.where(sm==s)[0]
                if len(set(lm[ix]))<2: continue
                k=min(5,min(Counter(lm[ix]).values()))
                if k<2: continue
                skf=StratifiedKFold(n_splits=k,shuffle=True,random_state=20261111)
                sc=[]
                for tr,te in skf.split(Pm[ix],lm[ix]):
                    clf=LogisticRegression(max_iter=2000,class_weight="balanced") if clf_name=="logreg_bal" else LDA(solver="lsqr",shrinkage="auto")
                    clf.fit(Pm[ix][tr],lm[ix][tr]); sc.append(balanced_accuracy_score(lm[ix][te],clf.predict(Pm[ix][te])))
                e0.append(float(np.mean(sc)))
            yp=np.empty(len(lm),dtype=int)
            for s in subs:
                tr=sm!=s; te=sm==s
                clf=LogisticRegression(max_iter=2000,class_weight="balanced") if clf_name=="logreg_bal" else LDA(solver="lsqr",shrinkage="auto")
                clf.fit(Pm[tr],lm[tr]); yp[te]=clf.predict(Pm[te])
            e2=float(balanced_accuracy_score(lm,yp))
            res[f"{pol}_{clf_name}"]={"E0":float(np.mean(e0)),"E2":e2}
            print(pol,clf_name,res[f"{pol}_{clf_name}"])
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    (out/"deap_trial_feats.json").write_text(json.dumps(res,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return 0

if __name__=="__main__": raise SystemExit(main())
