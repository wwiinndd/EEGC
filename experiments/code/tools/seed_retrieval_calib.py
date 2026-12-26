#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_retrieval_calib.py — 记忆库检索式校准（E4-retrieval，预注册候选 §8.1.6）。

从 feature_bank 读取目标被试的无标签 clip 特征，用**不用标签**的策略选 N 个 clip：
  - random：随机（E4 基线）；
  - kcenter：farthest-first 多样性；
  - uncertainty：源域分类器对段预测的熵最高（主动学习）；
  - centroid：最接近目标被试整体 clip 质心（典型样本）。
选中后才揭示这 N 个 clip 的标签（预算 = N），重训 LDA，评估剩余 clip。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from feature_bank import load_bank  # noqa: E402


def ba_itt(y_true, y_pred):
    vals = []
    for c in sorted(set(y_true)):
        m = np.asarray(y_true) == c
        vals.append(float(np.mean([p == c for p, mm in zip(y_pred, m) if mm])))
    return float(np.mean(vals))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--n-grid", default="10,20")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    spec, F, idx = load_bank(Path(args.bank))
    F = np.asarray(F, dtype=np.float64)
    subs = np.asarray([r["key"]["subject"] for r in idx])
    y = np.asarray([r["label"] for r in idx])
    keys = [f"{r['key']['subject']}|{r['key']['session']}|{int(r['key']['trial']):02d}" for r in idx]
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    clip_keys = sorted(groups)
    clip_idx = [np.asarray(groups[k]) for k in clip_keys]
    clip_subj = np.asarray([k.split("|")[0] for k in clip_keys])
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    F_c = np.stack([F[ix].mean(axis=0) for ix in clip_idx])
    subj_clips = {s: np.where(clip_subj == s)[0] for s in sorted(set(clip_subj))}
    print(f"bank={args.bank} rows={len(y)} clips={len(clip_keys)} subjects={len(subj_clips)}")

    def pick(strategy, s, n, seed):
        cand = subj_clips[s]
        if strategy == "random":
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
            return rng.choice(cand, size=min(n, len(cand)), replace=False)
        if strategy == "kcenter":
            chosen = [int(cand[np.argmin(np.linalg.norm(F_c[cand] - F_c[cand].mean(axis=0), axis=1))])]
            while len(chosen) < min(n, len(cand)):
                d = np.min(np.linalg.norm(F_c[cand][:, None, :] - F_c[chosen][None, :, :], axis=2), axis=1)
                # 排除已选
                for c in chosen:
                    d[np.where(cand == c)[0]] = -1
                chosen.append(int(cand[int(np.argmax(d))]))
            return np.asarray(chosen)
        if strategy == "centroid":
            cent = F_c[cand].mean(axis=0)
            order = np.argsort(np.linalg.norm(F_c[cand] - cent, axis=1))
            return cand[order[:min(n, len(cand))]]
        if strategy == "uncertainty":
            tr = np.concatenate([clip_idx[c] for c in range(len(clip_keys)) if clip_subj[c] != s])
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(F[tr], y[tr])
            ent = []
            for c in cand:
                prob = clf.predict_proba(F[clip_idx[c]])
                ent.append(float(np.mean(-(prob * np.log(prob + 1e-12)).sum(axis=1))))
            order = np.argsort(ent)[::-1]
            return cand[order[:min(n, len(cand))]]
        raise SystemExit(f"unknown strategy {strategy}")

    def run(strategy, n, seed):
        per_vote, per_fm = {}, {}
        for s in sorted(subj_clips):
            cal = np.asarray(pick(strategy, s, n, seed), dtype=int)
            ev = np.asarray([c for c in subj_clips[s] if c not in set(cal.tolist())], dtype=int)
            tr_clips = np.asarray([c for c in range(len(clip_keys)) if clip_subj[c] != s])
            tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
            cal_seg = np.concatenate([clip_idx[c] for c in cal])
            X_tr = np.concatenate([F[tr_seg], F[cal_seg]])
            yy_tr = np.concatenate([y[tr_seg], y[cal_seg]])
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(X_tr, yy_tr)
            preds = []
            for c in ev:
                p = clf.predict(F[clip_idx[c]])
                cnt = Counter(p); top = cnt.most_common()
                preds.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
            per_vote[s] = ba_itt([y_c[c] for c in ev], preds)
            # feature_mean：源域 clip 均值 + 选中 clip 均值
            clf_fm = LDA(solver="lsqr", shrinkage="auto")
            clf_fm.fit(np.concatenate([F_c[tr_clips], F_c[cal]]), np.concatenate([y_c[tr_clips], y_c[cal]]))
            per_fm[s] = float(balanced_accuracy_score(y_c[ev], clf_fm.predict(F_c[ev])))
        return {"strategy": strategy, "n": n, "seed": seed,
                "vote": {"mean": float(np.mean(list(per_vote.values()))),
                         "per_subject": {k: round(float(v), 4) for k, v in per_vote.items()}},
                "feature_mean": {"mean": float(np.mean(list(per_fm.values()))),
                                 "per_subject": {k: round(float(v), 4) for k, v in per_fm.items()}}}

    seeds = [int(x) for x in args.seeds.split(",")]
    grid = [int(x) for x in args.n_grid.split(",")]
    res = {"schema": "seed_retrieval_calib/v1", "bank": args.bank,
           "feature_spec_hash": spec["feature_spec_hash"],
           "strategies": ["random", "kcenter", "uncertainty", "centroid"],
           "curve": [run(st, n, sd) for n in grid for st in ("random", "kcenter", "uncertainty", "centroid")
                     for sd in (seeds if st == "random" else [seeds[0]])]}
    (out / "retrieval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    lines = ["# SEED 记忆库检索式校准（E4-retrieval）", "",
             f"bank: `{args.bank}`；feature_spec_hash={spec['feature_spec_hash'][:12]}", "",
             "| N | strategy | vote | feature_mean |", "|---:|---|---:|---:|"]
    for r in res["curve"]:
        lines.append(f"| {r['n']} | {r['strategy']} | {r['vote']['mean']:.4f} | {r['feature_mean']['mean']:.4f} |")
    (out / "retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "E4-retrieval", "run_dir": str(out), "deterministic": False,
            "tool": "tools/seed_retrieval_calib.py",
            "inputs": {"bank": args.bank, "seeds": seeds, "n_grid_clips": grid},
            "protocol": {"tier": "E4_online_labeled", "variant": "retrieval", "unit": "clip",
                         "aggregation_primary": "vote", "aggregation_secondary": "feature_mean"},
            "labels": {"used_source": True, "used_target": max(grid), "used_target_unit": "clip",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True,
                       "note": "选择只用无标签特征/源域模型；选中后才揭示 N 个标签"},
            "records": {"retrieval_json": "retrieval.json", "retrieval_md": "retrieval.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
