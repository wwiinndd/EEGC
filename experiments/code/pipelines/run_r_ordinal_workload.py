#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_r_ordinal_workload.py — AB-R-WORKLOAD 的序数求值器（r_ordinal_workload_v1）。

score = z(theta_mid) - z(alpha_mid) - z(beta_mid)；easy/med/diff 由两个阈值切分。
阈值只在训练折 inner LOSO 上按 BA(ITT) 选；目标标签 0。
"""
from __future__ import annotations
import argparse, json, sys, csv, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from primitives import bandpass_epochs  # noqa: E402
from subset_any import load_subset_any  # noqa: E402
from dataset_meta import resolve_sfreq, resolve_label_space  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

def ba_itt(y_true, y_pred, classes):
    vals=[]
    for c in classes:
        m=np.asarray(y_true)==c
        if m.any(): vals.append(float(np.mean([p==c for p,mm in zip(y_pred,m) if mm])))
    return float(np.mean(vals))

def main(argv=None)->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True); ap.add_argument("--split",required=True)
    ap.add_argument("--rules",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--labels",default=None); ap.add_argument("--sfreq",type=float,default=None)
    ap.add_argument("--subject-zscore",action="store_true")
    args=ap.parse_args(argv)
    rules=yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    ev=rules["evaluator"]; cal=ev["calibration"]
    bands=ev["features"]["band_ranges_hz"]; classes=list(ev["scoring"]["classes"])
    sfreq,_=resolve_sfreq(args.manifest,args.sfreq)
    labels,_=resolve_label_space(args.manifest,args.labels)
    if labels!=classes: raise SystemExit(f"labels {labels} != {classes}")
    doc=yaml.safe_load((ROOT/"data"/"dataset_task_map.yaml").read_text(encoding="utf-8"))
    dsid=json.loads(Path(args.manifest).read_text(encoding="utf-8"))["dataset_id"]
    names=None
    for ds in doc["datasets"]:
        if ds["id"]==dsid: names=ds["channels"]["names"]
    idx={c:i for i,c in enumerate(names)}
    mid=[idx[c] for c in ev["channels"]["midline"]]

    m,X,y,subj,sess,tid,_=load_subset_any(Path(args.manifest))
    X=np.asarray(X,dtype=np.float64); subj=np.asarray(subj); y=np.asarray(y)
    F=np.stack([np.log(np.var(bandpass_epochs(X,sfreq,tuple(bands[b])),axis=-1)+1e-12) for b in bands],axis=1)
    if args.subject_zscore:
        for _s in sorted(set(subj.tolist())):
            _ix=subj==_s
            _mu=F[_ix].mean(axis=0); _sd=F[_ix].std(axis=0); _sd=np.where(_sd<1e-12,1.0,_sd)
            F[_ix]=(F[_ix]-_mu)/_sd
    pos={b:i for i,b in enumerate(bands)}
    theta=F[:,pos["theta"],:][:,mid].mean(axis=1)
    alpha=F[:,pos["alpha"],:][:,mid].mean(axis=1)
    beta=F[:,pos["beta"],:][:,mid].mean(axis=1)
    raw=theta-alpha-beta
    split=json.loads(Path(args.split).read_text(encoding="utf-8"))
    folds=sorted({int(f["fold"]) for f in split["folds"]})
    grid=[float(x) for x in cal["thresholds"]["grid_percentiles"]]
    preds=[]; fold_params=[]
    for fold in folds:
        fd=next(f for f in split["folds"] if int(f["fold"])==fold)
        trm=np.isin(subj,fd["train_subjects"]); tem=np.isin(subj,fd["test_subjects"])
        subs=sorted(set(subj[trm].tolist()))
        # inner: 选阈值
        best=None
        for s in subs:
            itr=trm&(subj!=s); iva=trm&(subj==s)
            mu=raw[itr].mean(); sd=raw[itr].std() or 1.0
            z=(raw-mu)/sd
            for q1 in grid:
                for q2 in grid:
                    if q2<=q1: continue
                    t1=np.quantile(z[itr],q1); t2=np.quantile(z[itr],q2)
                    def lab(v): return "easy" if v<t1 else ("med" if v<t2 else "diff")
                    yp=[lab(v) for v in z[iva]]
                    ba=ba_itt(y[iva],yp,classes)
                    if best is None or ba>best[0]: best=(ba,q1,q2,t1,t2)
        ba,q1,q2,t1,t2=best if best else (0,0.3,0.6,0,0)
        # outer：用全部训练折重估 z（阈值用 inner 选出的 t1/t2 在训练分布上的分位）
        mu=raw[trm].mean(); sd=raw[trm].std() or 1.0
        zt=(raw[trm]-mu)/sd
        t1=np.quantile(zt,q1); t2=np.quantile(zt,q2)
        z=(raw-mu)/sd
        def lab(v): return "easy" if v<t1 else ("med" if v<t2 else "diff")
        for i in np.where(tem)[0]:
            preds.append({"trial_id":str(tid[i]),"subject_id":str(subj[i]),"fold":fold,
                          "y_true":str(y[i]),"y_pred":lab(z[i]),"score":float(z[i]),
                          "q1":q1,"q2":q2,"margin":0.0})
        fold_params.append({"fold":fold,"q1":q1,"q2":q2,"inner_ba":float(ba)})
    yt=[p["y_true"] for p in preds]; yp=[p["y_pred"] for p in preds]
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    with open(out/"predictions.jsonl","w",encoding="utf-8") as fh:
        for p in preds: fh.write(json.dumps(p,ensure_ascii=False,sort_keys=True)+"\n")
    metrics={"arm_id":"R","evaluator":"r_ordinal_workload_v1","n_trials":len(preds),
             "ba_itt":ba_itt(yt,yp,classes),"coverage":1.0,"labels":classes,
             "fold_params":fold_params,"evaluated_on_test":False,"test_used":False}
    (out/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    proc={"schema":"process/v1","arm":"R","run_dir":str(out),"deterministic":True,
          "inputs":{"manifest":args.manifest,"split":args.split,"rules":args.rules,
                    "rules_sha256":hashlib.sha256(Path(args.rules).read_bytes()).hexdigest()},
          "labels":{"used_source":True,"used_target":0,"used_target_unit":"none",
                    "selection_used_target":False,"test_used_for_selection":False,
                    "transductive_features":bool(args.subject_zscore)},
          "records":{"predictions":"predictions.jsonl","metrics":"metrics.json"}}
    (out/"process.json").write_text(json.dumps(proc,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"wrote {out}: n={len(preds)} BA(ITT)={metrics['ba_itt']:.4f} q1/q2={q1}/{q2}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
