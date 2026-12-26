#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_r_binary_rules.py — 臂 R 二分类求值器（r_binary_v1，DEAP valence/arousal）。

score = ua·sign·z_asym + w_bal·z_bal；high if score>=0 else low；|score|<margin 弃权。
校准（band∈{alpha,beta2}、ua∈{0,1}、sign∈{±1}、w_bal、margin）只在训练折 inner LOSO；
评估按 clip=trial 的多数投票（并列弃权，ITT 记错）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from primitives import bandpass_epochs  # noqa: E402
from subset_any import load_subset_any  # noqa: E402
from dataset_meta import resolve_sfreq, resolve_label_space  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def die(m):
    raise SystemExit(f"E_R_BINARY: {m}")


def sha256_file(p):
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def ba_itt(y_true, y_pred, classes):
    vals = []
    for c in classes:
        m = np.asarray(y_true) == c
        if m.any():
            vals.append(float(np.mean([p == c for p, mm in zip(y_pred, m) if mm])))
    return float(np.mean(vals))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--test-manifest", default=None)
    ap.add_argument("--outer-fold", type=int, default=None)
    ap.add_argument("--subject-zscore", action="store_true",
                    help="E3：先按被试做逐维 z-score（无标签，transductive）")
    ap.add_argument("--dimension", choices=("valence", "arousal"), required=True,
                    help="valence 只允许 use_asymmetry=1；arousal 允许 0/1，但禁止 (ua=0,w=0) 退化解")
    args = ap.parse_args(argv)

    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    ev = rules.get("evaluator") or {}
    if ev.get("kind") != "r_binary_v1":
        die("evaluator.kind 必须是 r_binary_v1")
    cal = ev["calibration"]
    bands_named = {b: tuple(float(x) for x in rng) for b, rng in ev["features"]["band_ranges_hz"].items()}
    asym_bands = list(cal["band"]["allowed"])
    classes = list(ev["scoring"]["classes"])
    pairs = ev["asymmetry"]["pairs"]
    bal_pairs = ev["global_features"]["spectral_balance"]
    sfreq, _ = resolve_sfreq(args.manifest, args.sfreq)
    labels, _ = resolve_label_space(args.manifest, args.labels)
    if labels != classes:
        die(f"labels {labels} != classes {classes}")
    m, X, y, subj, sess, tid, _ = load_subset_any(Path(args.manifest))
    _md = (m.get("selection") or {}).get("dimension")
    if _md and _md != args.dimension:
        die(f"--dimension {args.dimension} 与 manifest selection.dimension {_md} 不一致")
    X = np.asarray(X, dtype=np.float64); subj = np.asarray(subj)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    trials = np.asarray(trials)
    names = None
    doc = yaml.safe_load((ROOT / "data" / "dataset_task_map.yaml").read_text(encoding="utf-8"))
    dsid = json.loads(Path(args.manifest).read_text(encoding="utf-8")).get("dataset_id")
    for ds in doc.get("datasets", []):
        if ds.get("id") == dsid:
            names = (ds.get("channels") or {}).get("names")
    if not names:
        die(f"{dsid} 缺 channels.names")
    idx = {c: i for i, c in enumerate(names)}
    pair_idx = [(idx[a], idx[b]) for a, b in pairs]
    F = np.stack([np.log(np.var(bandpass_epochs(X, sfreq, bands_named[b]), axis=-1) + 1e-12)
                  for b in bands_named], axis=1)  # (n, bands, channels)
    if args.subject_zscore:
        for _s in sorted(set(subj.tolist())):
            _ix = subj == _s
            _mu = F[_ix].mean(axis=0); _sd = F[_ix].std(axis=0); _sd = np.where(_sd < 1e-12, 1.0, _sd)
            F[_ix] = (F[_ix] - _mu) / _sd
    bpos = {b: list(bands_named).index(b) for b in bands_named}
    # 不对称：每 band 一列
    v = np.stack([F[:, bpos[b], :][:, [a for a, _ in pair_idx]].mean(axis=1)
                  - F[:, bpos[b], :][:, [b2 for _, b2 in pair_idx]].mean(axis=1) for b in asym_bands], axis=1)
    gm = F.mean(axis=2)
    bal = np.mean([gm[:, bpos[a]] - gm[:, bpos[b]] for a, b in bal_pairs], axis=0)

    def zstats(x, mask):
        mu = x[mask].mean(axis=0); sd = x[mask].std(axis=0); sd = np.where(sd < 1e-12, 1.0, sd)
        return mu, sd

    def score(z_v, z_b, ua, sign, w):
        return ua * sign * z_v + w * z_b

    def clip_label(preds):
        """统一 clip 投票：None 不参与类票；无有效票或类票并列 → 弃权。"""
        vals = [p for p in preds if p is not None]
        if not vals:
            return None
        cnt = Counter(vals); top = cnt.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            return None
        return top[0][0]

    clip_keys = sorted(set(zip(subj.tolist(), trials.tolist())))
    clip_ix = {k: np.where((subj == k[0]) & (trials == k[1]))[0] for k in clip_keys}
    subj_clips = {s: [k for k in clip_keys if k[0] == s] for s in sorted(set(subj.tolist()))}
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    test_manifest = Path(args.test_manifest) if args.test_manifest else None
    # 训练/测试
    if test_manifest is None:
        folds = sorted({int(f["fold"]) for f in split["folds"]})
        if args.outer_fold is not None:
            folds = [args.outer_fold]
    else:
        folds = [1]

    all_preds = []
    fold_params = []
    for fold in folds:
        if test_manifest is None:
            fd = next(f for f in split["folds"] if int(f["fold"]) == fold)
            tr_sub = set(fd["train_subjects"]); te_sub = set(fd["test_subjects"])
            trm = np.isin(subj, sorted(tr_sub)); tem = np.isin(subj, sorted(te_sub))
        else:
            fd = split["folds"][0]
            tr_sub = set(fd["train_subjects"])
            trm = np.isin(subj, sorted(tr_sub))
            tem = None
        # inner LOSO
        subs = sorted(set(subj[trm].tolist()))
        uas = (1,) if args.dimension == "valence" else (0, 1)
        combos = [(b, ua, sg, w, mg) for b in range(len(asym_bands)) for ua in uas
                  for sg in (1, -1) for w in (0.0, 0.5, 1.0, 2.0) for mg in (0.0, 0.05, 0.1, 0.2, 0.3)
                  if not (ua == 0 and w == 0.0)]
        acc = {c: [] for c in combos}; cov = {c: [] for c in combos}
        for s in subs:
            itr = trm & (subj != s)
            mu_v, sd_v = zstats(v, itr); mu_b, sd_b = zstats(bal[:, None], itr)
            zv = (v - mu_v) / sd_v; zb = (bal - mu_b[0]) / sd_b[0]
            sclips = subj_clips[s]
            yt = [Counter(y[clip_ix[k]]).most_common(1)[0][0] for k in sclips]
            for c in combos:
                bi, ua, sg, w, mg = c
                sc = score(zv[:, bi], zb, ua, sg, w)
                yp = []
                for k in sclips:
                    ix = clip_ix[k]
                    preds = np.where(sc[ix] >= 0, "high", "low")
                    preds = np.where(np.abs(sc[ix]) < mg, None, preds)
                    yp.append(clip_label(preds.tolist()))
                acc[c].append(ba_itt(yt, yp, classes))
                cov[c].append(float(np.mean([p is not None for p in yp])))
        best = None
        for c, vals in acc.items():
            if not vals: continue
            key = (float(np.mean(vals)), float(np.mean(cov[c])), -c[4])
            if best is None or key > best[0]:
                best = (key, c)
        (bi, ua, sg, w, mg) = best[1]
        mu_v, sd_v = zstats(v, trm); mu_b, sd_b = zstats(bal[:, None], trm)
        zv = (v - mu_v) / sd_v; zb = (bal - mu_b[0]) / sd_b[0]
        if test_manifest is None:
            mask = tem
            pv = {"band": asym_bands[bi], "use_asymmetry": ua, "sign": sg, "w_bal": w, "margin": mg}
        else:
            # 跨 manifest：test X 需重算特征
            m2, X2, y2, subj2, sess2, tid2, _ = load_subset_any(test_manifest)
            _md2 = (m2.get("selection") or {}).get("dimension")
            if _md2 and _md2 != args.dimension:
                die(f"--dimension {args.dimension} 与 test manifest selection.dimension {_md2} 不一致")
            X2 = np.asarray(X2, dtype=np.float64)
            F2 = np.stack([np.log(np.var(bandpass_epochs(X2, sfreq, bands_named[b]), axis=-1) + 1e-12)
                           for b in bands_named], axis=1)
            v2 = np.stack([F2[:, bpos[b], :][:, [a for a, _ in pair_idx]].mean(axis=1)
                           - F2[:, bpos[b], :][:, [b2 for _, b2 in pair_idx]].mean(axis=1) for b in asym_bands], axis=1)
            gm2 = F2.mean(axis=2)
            bal2 = np.mean([gm2[:, bpos[a]] - gm2[:, bpos[b]] for a, b in bal_pairs], axis=0)
            zv = (v2 - mu_v) / sd_v; zb = (bal2 - mu_b[0]) / sd_b[0]
            subj_arr, y_arr, trials_arr, tid_arr = np.asarray(subj2), np.asarray(y2), None, np.asarray(tid2)
            trials2 = []
            with open(Path(m2["source"]["meta"]["path"]), encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    trials2.append(int(row["trial"]))
            trials_arr = np.asarray(trials2)
            mask = np.ones(len(y_arr), dtype=bool)
            pv = {"band": asym_bands[bi], "use_asymmetry": ua, "sign": sg, "w_bal": w, "margin": mg}
        sc = score(zv[:, bi], zb, ua, sg, w)
        pred = np.where(sc >= 0, "high", "low")
        pred = np.where(np.abs(sc) < mg, None, pred)
        if test_manifest is None:
            for i in np.where(mask)[0]:
                all_preds.append({"trial_id": str(tid[i]), "subject_id": str(subj[i]), "fold": fold,
                                  "y_true": str(y[i]), "y_pred": None if pred[i] is None else str(pred[i]),
                                  "clip_trial": int(trials[i]), "score": float(sc[i]), **pv})
        else:
            for i in range(len(y_arr)):
                all_preds.append({"trial_id": str(tid_arr[i]), "subject_id": str(subj_arr[i]), "fold": fold,
                                  "y_true": str(y_arr[i]), "y_pred": None if pred[i] is None else str(pred[i]),
                                  "clip_trial": int(trials_arr[i]), "score": float(sc[i]), **pv})
        params = pv
        fold_params.append({"fold": fold, **pv})
    # 聚合 clip 级 vote
    by = defaultdict(list)
    for p in all_preds:
        by[(p["subject_id"], p["clip_trial"])].append(p)
    y_true_c, y_pred_c = [], []
    for k, ps in by.items():
        y_pred_c.append(clip_label([p["y_pred"] for p in ps]))
        y_true_c.append(Counter(p["y_true"] for p in ps).most_common(1)[0][0])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in all_preds:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    metrics = {"arm_id": "R", "dimension": args.dimension, "n_segments": len(all_preds), "n_clips": len(by),
               "clip_vote_ba_itt": ba_itt(y_true_c, y_pred_c, classes),
               "coverage": float(np.mean([p is not None for p in y_pred_c])),
               "labels": classes, "params": None,
               "fold_params": fold_params,
               "evaluated_on_test": bool(test_manifest is not None),
               "calibration_used_test_labels": False,
               "test_manifest": str(test_manifest) if test_manifest else None}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "R", "run_dir": str(out), "deterministic": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "inputs": {"manifest": args.manifest, "split": args.split, "rules": args.rules,
                       "rules_sha256": sha256_file(args.rules), "test_manifest": args.test_manifest},
            "labels": {"used_source": True, "used_target": 0, "used_target_unit": "none",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": bool(args.subject_zscore),
                       "note": "R 二分类：规则来自文献；校准用训练折标签；目标标签 0；--subject-zscore 时用目标无标签特征"},
            "records": {"predictions": "predictions.jsonl", "metrics": "metrics.json"},
            "per_trial_fields": ["band", "use_asymmetry", "sign", "w_bal", "margin", "score"]}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}: n_segments={len(all_preds)} clips={len(by)} BA(clip vote)={metrics['clip_vote_ba_itt']:.4f} params={params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
