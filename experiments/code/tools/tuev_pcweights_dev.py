#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_pcweights_dev.py — TUEV 逐类决策权重（全量训练，OOF 选权重，val 只报）。

背景：`tuev_rare_dev.py` 里逐类决策权重在 **cap 8k/类** 的基线上 OOF .5897 / val .6087
（cap 基线 .5776/.5501）；但 cap 只是计算限制，不能拿来当对外口径。
本脚本把同一招用在**全量训练**的 1:1 基线上：
  - 5 折 prefix-GroupKFold 的 OOF 概率 + 全 train 的 val 概率（与 exp180 逐位同口径）；
  - 坐标上升在 **OOF** 上选 6 个类权重（每类候选 {0.5,0.75,1,1.5,2}，3 轮），val 只报一次；
  - 同时报「inverse prior」解析校正作对照；
  - 官方 eval（test）不索引。
用法：`.venv/bin/python tools/tuev_pcweights_dev.py --out runs/<rid>/tuev_pcweights.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tuev_clean_pairwise import align_fast  # noqa: E402

BASE = "runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz"
MORPH = "runs/exp161-tuev-morph5s-20261114/morph5s.npz"
MORPH2 = "runs/exp163-tuev-morph2-20261114/morph2.npz"
CLASSES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]
LABELS = list(range(1, 7))
BASELINE_OOF, BASELINE_VAL = 0.6011136397322799, 0.6104187908745775


def clf(C=0.5):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=C, class_weight="balanced"))


def metrics(y, p) -> dict:
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, p)),
            "kappa": float(cohen_kappa_score(y, p)),
            "weighted_f1": float(f1_score(y, p, average="weighted")),
            "recall_per_class": {c: float(recall_score(y, p, labels=[k], average="macro",
                                                       zero_division=0))
                                 for c, k in zip(CLASSES, LABELS)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    d = np.load(BASE)
    y = d["y"].astype(int)
    fidx = d["file_idx"].astype(int)
    fsplits = np.array([str(s) for s in d["file_splits"]])
    pref = np.array([str(p) for p in d["file_prefixes"]])
    Xbase = np.concatenate([d["X_bp80"], d["X_se16"], d["X_slope16"], d["X_tot16"]], axis=1)
    Xm = align_fast(MORPH, "X_morph", d)
    Xm2 = align_fast(MORPH2, "X_morph2", d)
    ws = fsplits[fidx]
    tr, va = ws == "train", ws == "val"
    assert int((ws == "test").sum()) == 28305
    blocks = {"base128": Xbase, "morph224": Xm, "morph2_166": Xm2}
    ytr, yva = y[tr], y[va]
    groups = pref[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), ytr, groups=groups))
    oof, valp, classes = {}, {}, None
    for name, Xf in blocks.items():
        Xt = Xf[tr]
        prob = np.zeros((int(tr.sum()), 6))
        for ti, vi in splits:
            m = clf().fit(Xt[ti], ytr[ti])
            prob[vi] = m.predict_proba(Xt[vi])
            classes = m.classes_
        oof[name] = prob
        valp[name] = clf().fit(Xt, ytr).predict_proba(Xf[va])
        print(f"{name} done {time.time()-t0:.0f}s", flush=True)
    p_oof = 0.5 * oof["morph224"] + 0.5 * oof["morph2_166"]
    p_val = 0.5 * valp["morph224"] + 0.5 * valp["morph2_166"]
    base = {"oof": metrics(ytr, classes[p_oof.argmax(1)]),
            "val": metrics(yva, classes[p_val.argmax(1)])}
    print("baseline OOF %.4f val %.4f" % (base["oof"]["ba"], base["val"]["ba"]), flush=True)

    # 坐标上升（OOF）
    w = np.ones(6)
    best = float(balanced_accuracy_score(ytr, classes[p_oof.argmax(1)]))
    hist = [best]
    for _p in range(3):
        for c in range(6):
            cur = w[c]
            for cand in (0.5, 0.75, 1.0, 1.5, 2.0):
                w2 = w.copy(); w2[c] = cand
                ba = float(balanced_accuracy_score(ytr, classes[(p_oof * w2).argmax(1)]))
                if ba > best + 1e-9:
                    best, cur = ba, cand
            w[c] = cur
        hist.append(best)
    qv = p_val * w
    prior = np.array([(ytr == c).mean() for c in LABELS])
    inv = p_val / prior
    out = {"schema": "tuev_pcweights_dev/v1",
           "scope": "TUEV 6 类 dev-only；全量训练；权重只在 OOF 上选，val 只报；test 不索引",
           "baseline": base, "anchor": {"oof": BASELINE_OOF, "val": BASELINE_VAL},
           "per_class_weights": {
               "weights": {CLASSES[k]: float(w[k]) for k in range(6)},
               "oof_ba": best, "oof_history": hist,
               "oof": metrics(ytr, classes[(p_oof * w).argmax(1)]),
               "val": metrics(yva, classes[qv.argmax(1)])},
           "inverse_prior": {
               "oof": metrics(ytr, classes[(p_oof / prior / (p_oof / prior).sum(1, keepdims=True)).argmax(1)]),
               "val": metrics(yva, classes[(inv / inv.sum(1, keepdims=True)).argmax(1)])}}
    d_oof = out["per_class_weights"]["oof"]["ba"] - BASELINE_OOF
    d_val = out["per_class_weights"]["val"]["ba"] - BASELINE_VAL
    # 配对 bootstrap（val 患者前缀聚类）：BA(加权) − BA(基线)
    pref_va = pref[fidx][va]
    base_pred = classes[p_val.argmax(1)]
    w_pred = classes[qv.argmax(1)]
    rng = np.random.default_rng(0)
    ups = np.unique(pref_va)
    diffs = []
    for _ in range(1000):
        pick = rng.choice(ups, size=len(ups), replace=True)
        idx = np.concatenate([np.where(pref_va == u)[0] for u in pick])
        if len(np.unique(yva[idx])) < 2:
            continue
        diffs.append(balanced_accuracy_score(yva[idx], w_pred[idx])
                     - balanced_accuracy_score(yva[idx], base_pred[idx]))
    out["val_paired_bootstrap"] = {
        "n_prefixes": int(len(ups)), "n_boot": len(diffs),
        "delta_point": float(balanced_accuracy_score(yva, w_pred)
                             - balanced_accuracy_score(yva, base_pred)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "note": "按 val 患者前缀重抽；用于判断 +0.6 pp 是否只是噪声"}
    out["improved"] = bool(d_oof > 0 and d_val > 0)
    out["delta"] = {"oof": d_oof, "val": d_val}
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("per-class w", dict(zip(CLASSES, w.round(2))), flush=True)
    print("OOF %.4f (Δ%+.4f) val %.4f (Δ%+.4f) improved %s" % (
        out["per_class_weights"]["oof"]["ba"], d_oof,
        out["per_class_weights"]["val"]["ba"], d_val, out["improved"]), flush=True)
    print("inverse prior: OOF %.4f val %.4f" % (
        out["inverse_prior"]["oof"]["ba"], out["inverse_prior"]["val"]["ba"]), flush=True)
    print("wrote", p, f"({out['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
