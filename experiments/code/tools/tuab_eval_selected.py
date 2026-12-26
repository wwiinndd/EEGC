#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_eval_selected.py — 对 train-only 选出的 TUAB plan 做一次 eval 验证。

注意：TUAB eval 已被 B/E3/F 使用过；这里只作**开发估计**，不是干净确认。
固定 plan（不根据 eval 再选）；eval 只跑一次。

用法：
  .venv-analysis/bin/python tools/tuab_eval_selected.py \
    --cache runs/exp068-tuab-win20-20261112-2145/features.npz \
    --features bp115_asym --clf logreg --agg mean \
    --out runs/exp068-tuab-win20-20261112-2145/eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.tuab_trainopt import build_bank  # noqa: E402
from tools.tuab_rf import make_clf, patient_of  # noqa: E402


def aggregate(recs, prob, how="mean"):
    by = {}
    for r, p in zip(recs, prob):
        by.setdefault(r, []).append(float(p))
    out = {}
    for r, v in by.items():
        v = np.sort(np.asarray(v))[::-1]
        out[r] = float(v.mean() if how == "mean" else v[0] if how == "max" else v[:3].mean())
    return out


def metrics(recs, y, prob, how="mean"):
    agg = aggregate(recs, prob, how)
    ymap = {r: int(t) for r, t in zip(recs, y)}
    rr = sorted(agg)
    yt = [ymap[r] for r in rr]
    pp = [agg[r] for r in rr]
    yp = [int(p >= 0.5) for p in pp]
    return {
        "ba": float(balanced_accuracy_score(yt, yp)),
        "auc": float(roc_auc_score(yt, pp)),
        "recall_normal": float(recall_score(yt, yp, pos_label=0)),
        "recall_abnormal": float(recall_score(yt, yp, pos_label=1)),
        "n_recordings": len(rr),
        "n_patients": len({patient_of(r) for r in rr}),
    }, rr, yt, pp


def boot_ci(recs, y, prob, how="mean", n_boot=2000, seed=20261112):
    rng = np.random.default_rng(seed)
    ymap = {r: int(t) for r, t in zip(recs, y)}
    agg = aggregate(recs, prob, how)
    by_pat = {}
    for r in agg:
        by_pat.setdefault(patient_of(r), []).append(r)
    pats = sorted(by_pat)
    bas, aucs = [], []
    for _ in range(n_boot):
        pick = [pats[rng.integers(len(pats))] for _ in pats]
        rr = [r for p in pick for r in by_pat[p]]
        yt = [ymap[r] for r in rr]
        pp = [agg[r] for r in rr]
        if len(set(yt)) < 2:
            continue
        yp = [int(p >= 0.5) for p in pp]
        bas.append(balanced_accuracy_score(yt, yp))
        aucs.append(roc_auc_score(yt, pp))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else [None, None]
    return {"ba_ci95": q(bas), "auc_ci95": q(aucs), "n_boot_ok": len(bas)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TUAB selected plan eval（开发估计）")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", default="bp115_asym")
    ap.add_argument("--clf", default="logreg", choices=("logreg", "lda"))
    ap.add_argument("--agg", default="mean", choices=("mean", "max", "top3"))
    args = ap.parse_args(argv)
    z = np.load(args.cache)
    Xtr, ytr = z["Xtr"].astype(np.float64), z["ytr"]
    Xte, yte, rte = z["Xte"].astype(np.float64), z["yte"], z["rte"]
    bank_tr = build_bank(Xtr)
    bank_te = build_bank(Xte)
    if args.features not in bank_tr:
        raise SystemExit(f"未知特征族 {args.features}; 可用 {sorted(bank_tr)}")
    clf = make_clf(args.clf)
    clf.fit(bank_tr[args.features], ytr)
    prob = clf.predict_proba(bank_te[args.features])[:, 1]
    m, rr, yt, pp = metrics(rte, yte, prob, args.agg)
    m.update(boot_ci(rte, yte, prob, args.agg))
    m.update({"plan": f"{args.features}_{args.clf}_{args.agg}", "caveat": "eval 已被 B/E3/F 使用过；开发估计"})
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "tuab_eval.json").write_text(json.dumps(m, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r, t, p in zip(rr, yt, pp):
            f.write(json.dumps({"recording": r, "patient": patient_of(r), "y_true": t, "prob": round(p, 6)}, ensure_ascii=False) + "\n")
    print(f"SUMMARY: {m['plan']} BA={m['ba']:.4f} CI={m['ba_ci95']} AUC={m['auc']:.4f} "
          f"recall normal/abn={m['recall_normal']:.3f}/{m['recall_abnormal']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
