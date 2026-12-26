#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""trial_combined_etest.py — trial 级数据集（DEAP/Workload）的 E3+E4 E-test 确认。

训练 manifest = G-dev，测试 manifest = E-test；逐被试 z-score（无标签），
随机 N 个测试 trial 的标签与源域一起重训 LDA，评估剩余 trial。
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402
from dataset_meta import resolve_sfreq, resolve_label_space  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]


def ba_itt(y_true, y_pred, classes):
    vals=[]
    for c in classes:
        m=np.asarray(y_true)==c
        if m.any(): vals.append(float(np.mean([p==c for p,mm in zip(y_pred,m) if mm])))
    return float(np.mean(vals))


def load(manifest):
    m,X,y,subj,sess,tid,_=load_subset_any(Path(manifest))
    sfreq,_=resolve_sfreq(Path(manifest),None)
    labels,_=resolve_label_space(Path(manifest),None)
    X=np.asarray(X,dtype=np.float64)
    F=np.stack([np.log(np.var(bandpass_epochs(X,sfreq,tuple(b)),axis=-1)+1e-12) for b in BANDS],axis=1)
    trials=[]
    with open(Path(m["source"]["meta"]["path"]),encoding="utf-8") as fh:
        for r in csv.DictReader(fh): trials.append(int(r["trial"]))
    trials=np.asarray(trials); subj=np.asarray(subj)
    keys=list(zip(subj.tolist(),trials.tolist())); groups=defaultdict(list)
    for i,k in enumerate(keys): groups[k].append(i)
    order=sorted(groups); clip_idx=[np.asarray(groups[k]) for k in order]
    s_c=np.asarray([k[0] for k in order]); y_c=np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    Fn=np.empty_like(F)
    for s in sorted(set(subj.tolist())):
        ix=subj==s; mu=F[ix].mean(axis=0); sd=F[ix].std(axis=0); sd=np.where(sd<1e-12,1.0,sd)
        Fn[ix]=(F[ix]-mu)/sd
    Fn=Fn.reshape(len(Fn),-1)
    return {"F":Fn,"y":np.asarray(y),"subj":subj,"clip_idx":clip_idx,"s_c":s_c,"y_c":y_c,
            "subj_clips":{s:np.array([i for i,k in enumerate(order) if k[0]==s]) for s in sorted(set(s_c))},
            "labels":labels,"sfreq":sfreq}


def main(argv=None)->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--train-manifest",required=True); ap.add_argument("--test-manifest",required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--seeds",default="20261110,20261111,20261112")
    ap.add_argument("--n",type=int,required=True)
    args=ap.parse_args(argv)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr=load(args.train_manifest); te=load(args.test_manifest)
    classes=te["labels"]
    tr_seg=np.concatenate([tr["clip_idx"][c] for c in range(len(tr["clip_idx"]))])
    Fn_tr_c=np.stack([tr["F"][ix].mean(axis=0) for ix in tr["clip_idx"]])
    tr_c=np.arange(len(tr["clip_idx"]))
    seeds=[int(x) for x in args.seeds.split(",")]
    results=[]
    for seed in seeds:
        per_v, per_f={},{}
        for s,clips in te["subj_clips"].items():
            rng=np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16],16))
            cal=rng.choice(clips,size=min(args.n,max(0,len(clips)-5)),replace=False)
            ev=np.array([c for c in clips if c not in set(cal.tolist())])
            cal_seg=np.concatenate([te["clip_idx"][c] for c in cal])
            X_tr=np.concatenate([tr["F"][tr_seg],te["F"][cal_seg]])
            y_tr=np.concatenate([tr["y"][tr_seg],te["y"][cal_seg]])
            clf=LDA(solver="lsqr",shrinkage="auto"); clf.fit(X_tr,y_tr)
            preds=[]
            for c in ev:
                p=clf.predict(te["F"][te["clip_idx"][c]])
                cnt=Counter(p); top=cnt.most_common()
                preds.append(None if (len(top)>1 and top[0][1]==top[1][1]) else top[0][0])
            per_v[s]=ba_itt([te["y_c"][c] for c in ev],preds,classes)
            Fn_te_c=np.stack([te["F"][ix].mean(axis=0) for ix in te["clip_idx"]])
            clf_f=LDA(solver="lsqr",shrinkage="auto")
            clf_f.fit(np.concatenate([Fn_tr_c,Fn_te_c[cal]]),np.concatenate([tr["y_c"][tr_c],te["y_c"][cal]]))
            per_f[s]=float(balanced_accuracy_score(te["y_c"][ev],clf_f.predict(Fn_te_c[ev])))
        results.append({"seed":seed,"vote":{"mean":float(np.mean(list(per_v.values()))),
                                            "per_subject":{k:round(float(v),4) for k,v in per_v.items()}},
                        "feature_mean":{"mean":float(np.mean(list(per_f.values()))),
                                        "per_subject":{k:round(float(v),4) for k,v in per_f.items()}}})
    res={"schema":"trial_combined_etest/v1","train_manifest":args.train_manifest,
         "test_manifest":args.test_manifest,"n_calibration_trials":args.n,
         "n_test_trials":int(len(te["y"])),"n_subjects":len(te["subj_clips"]),
         "labels":classes,"sfreq":te["sfreq"],"results":results}
    (out/"etest.json").write_text(json.dumps(res,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    lines=["# trial 级组合 E-test 确认","",
           f"train: `{args.train_manifest}`；test: `{args.test_manifest}`；N={args.n}", "",
           "| seed | vote | feature_mean |","|---:|---:|---:|"]
    for r in results: lines.append(f"| {r['seed']} | {r['vote']['mean']:.4f} | {r['feature_mean']['mean']:.4f} |")
    lines+=["",f"3 seeds 均值：vote **{np.mean([r['vote']['mean'] for r in results]):.4f}**，"
               f"feature_mean **{np.mean([r['feature_mean']['mean'] for r in results]):.4f}**"]
    (out/"etest.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    proc={"schema":"process/v1","arm":"E4","variant":"combined_E3+E4_etest","run_dir":str(out),
          "deterministic":False,"tool":"tools/trial_combined_etest.py",
          "inputs":{"train_manifest":args.train_manifest,"test_manifest":args.test_manifest,
                    "seeds":seeds,"n_calibration_trials":args.n},
          "protocol":{"tier":"E4_online_labeled","variant":"normalize_then_retrain","unit":"trial",
                      "aggregation_primary":"vote","aggregation_secondary":"feature_mean"},
          "labels":{"used_source":True,"used_target":args.n,"used_target_unit":"trial",
                    "selection_used_target":False,"test_used_for_selection":False,
                    "transductive_features":True},
          "records":{"etest_json":"etest.json","etest_md":"etest.md"}}
    (out/"process.json").write_text(json.dumps(proc,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
