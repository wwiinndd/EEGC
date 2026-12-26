#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_rare_dev.py — TUEV 第七轮（dev-only）：稀有类 spsw 的三招（类权重 / 逐类决策权重 / spsw 专家覆盖）。

背景：决策层的通用招（OvO/先验/类对专家）已证伪（`tuev-decision-layer-2026-11-17.md`）。
剩下唯一没试的非 DL 杠杆是**稀有类 spsw**（train 仅 416 窗，占 0.6%；val 229 窗）。
本轮：
  A. **训练期类权重**：把 spsw 的 class_weight 提到 ×{2,4,8}，三块特征重训 OOF → OOF 选 w → val；
  B. **决策期逐类权重**：对基线 6 类概率做 p_c·w_c 的坐标上升（OOF 上每类 ×{0.5,0.75,1,1.5,2}，
     多轮直到不升），val 只报一次；
  C. **spsw 专家覆盖**：二分类 spsw vs rest（morph2，balanced），基线 top-1≠spsw 且专家概率 > t 时改写为 spsw；
     t 在 OOF 上从 {0.5,0.6,0.7,0.8,0.9} 里选。
判据：OOF 与 val 的 BA 同时高于基线（.6011 / .6104）。
约束：只用官方 train/val；test 不索引。
用法：`.venv/bin/python tools/tuev_rare_dev.py --out runs/<rid>/tuev_rare.json`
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


def clf(C=0.5, spsw_w=None):
    cw = "balanced" if spsw_w is None else {1: spsw_w, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0}
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=C, class_weight=cw))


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
    # 计算受限：只用 morph224⊕morph2（390 维），训练集每类上限 8,000 窗（rng seed 0），
    # 见 protocol；全量 1:1 锚点（.6011/.6104）单列。
    blocks = {"morph1:1": np.concatenate([Xm, Xm2], axis=1)}
    ytr, yva = y[tr], y[va]
    groups = pref[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), ytr, groups=groups))

    rng0 = np.random.default_rng(0)
    CAP = 8000

    def cap_idx(idx):
        keep = []
        for c in LABELS:
            rows = idx[ytr[idx] == c]
            if len(rows) > CAP:
                rows = rng0.choice(rows, size=CAP, replace=False)
                rows.sort()
            keep.append(rows)
        return np.concatenate(keep)

    def oof_val(make_clf):
        oof, valp, classes = {}, {}, None
        for name, Xf in blocks.items():
            Xt = Xf[tr]
            prob = np.zeros((int(tr.sum()), 6))
            for ti, vi in splits:
                idx = cap_idx(ti)
                m = make_clf().fit(Xt[idx], ytr[idx])
                prob[vi] = m.predict_proba(Xt[vi])
                classes = m.classes_
            oof[name] = prob
            idx = cap_idx(np.arange(len(ytr)))
            valp[name] = make_clf().fit(Xt[idx], ytr[idx]).predict_proba(Xf[va])
        return oof["morph1:1"], valp["morph1:1"], classes

    p_oof, p_val, classes = oof_val(lambda: clf())
    res = {"schema": "tuev_rare_dev/v1",
           "scope": "TUEV 6 类 dev-only；OOF 选型、val 只报；test 不索引",
           "baseline_repro": {"oof": metrics(ytr, classes[p_oof.argmax(1)]),
                              "val": metrics(yva, classes[p_val.argmax(1)])},
           "protocol": {"baseline_oof": BASELINE_OOF, "baseline_val": BASELINE_VAL}}
    print("baseline OOF %.4f val %.4f" % (res["baseline_repro"]["oof"]["ba"],
                                          res["baseline_repro"]["val"]["ba"]), flush=True)

    # ---------- A. 训练期 spsw 类权重 ----------
    grid_a = []
    store = {}
    for w_ in (2.0, 4.0, 8.0):
        q_oof, q_val, cls = oof_val(lambda w_=w_: clf(spsw_w=w_))
        ba_oof = float(balanced_accuracy_score(ytr, cls[q_oof.argmax(1)]))
        grid_a.append({"spsw_weight": w_, "oof_ba": ba_oof})
        store[w_] = (q_oof, q_val, cls)
        print(f"spsw weight {w_}: OOF {ba_oof:.4f} ({time.time()-t0:.0f}s)", flush=True)
    best_w = max(grid_a, key=lambda r: r["oof_ba"])["spsw_weight"]
    q_oof_b, q_val_b, cls_b = store[best_w]
    res["spsw_class_weight"] = {
        "grid": grid_a, "chosen": best_w,
        "oof": metrics(ytr, cls_b[q_oof_b.argmax(1)]),
        "val": metrics(yva, cls_b[q_val_b.argmax(1)]),
    }
    print("chosen spsw w", best_w, "OOF %.4f val %.4f" % (
        res["spsw_class_weight"]["oof"]["ba"], res["spsw_class_weight"]["val"]["ba"]), flush=True)

    # ---------- B. 逐类决策权重坐标上升（OOF）----------
    w = np.ones(6)
    best_ba = float(balanced_accuracy_score(ytr, classes[p_oof.argmax(1)]))
    hist = [best_ba]
    for _pass in range(3):
        for c in range(6):
            cur = w[c]
            for cand in (0.5, 0.75, 1.0, 1.5, 2.0):
                w2 = w.copy(); w2[c] = cand
                q = p_oof * w2
                ba = float(balanced_accuracy_score(ytr, classes[q.argmax(1)]))
                if ba > best_ba + 1e-9:
                    best_ba, cur = ba, cand
            w[c] = cur
        hist.append(best_ba)
    qv = p_val * w
    res["per_class_weights"] = {"weights": {CLASSES[k]: float(w[k]) for k in range(6)},
                                "oof_ba": best_ba, "oof_ba_history": hist,
                                "val": metrics(yva, classes[qv.argmax(1)])}
    print("per-class weights", dict(zip(CLASSES, w.round(2))),
          "OOF %.4f val %.4f" % (best_ba, res["per_class_weights"]["val"]["ba"]), flush=True)

    # ---------- C. spsw 专家覆盖 ----------
    X2 = Xm2
    rng = np.random.default_rng(0)
    # OOF 专家
    ex_oof = np.zeros(len(ytr))
    for ti, vi in splits:
        it = np.where(np.isin(ytr[ti], LABELS))[0]
        m = clf().fit(X2[tr][ti][it], (ytr[ti][it] == 1).astype(int))
        ex_oof[vi] = m.predict_proba(X2[tr][vi])[:, 1]
    ex_full = clf().fit(X2[tr], (ytr == 1).astype(int))
    ex_val = ex_full.predict_proba(X2[va])[:, 1]

    def override(p, ex, t):
        out = classes[p.argmax(1)].copy()
        m = (out != 1) & (ex >= t)
        out[m] = 1
        return out, int(m.sum())

    best_t, best_oof_ba = None, None
    grid_c = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        pr, n = override(p_oof, ex_oof, t)
        ba = float(balanced_accuracy_score(ytr, pr))
        grid_c.append({"t": t, "oof_ba": ba, "n_override": n})
        if best_oof_ba is None or ba > best_oof_ba:
            best_t, best_oof_ba = t, ba
    pr_val, n_val = override(p_val, ex_val, best_t)
    res["spsw_expert_override"] = {"grid": grid_c, "chosen_t": best_t,
                                   "oof": metrics(ytr, override(p_oof, ex_oof, best_t)[0]),
                                   "val": metrics(yva, pr_val),
                                   "n_override_val": n_val}
    print("spsw expert t", best_t, "OOF %.4f val %.4f (n_val %d)" % (
        best_oof_ba, res["spsw_expert_override"]["val"]["ba"], n_val), flush=True)

    # ---------- 汇总 ----------
    methods = {
        "spsw_class_weight": (res["spsw_class_weight"]["oof"]["ba"],
                              res["spsw_class_weight"]["val"]["ba"]),
        "per_class_weights": (res["per_class_weights"]["oof_ba"],
                              res["per_class_weights"]["val"]["ba"]),
        "spsw_expert_override": (res["spsw_expert_override"]["oof"]["ba"],
                                 res["spsw_expert_override"]["val"]["ba"]),
    }
    res["summary"] = {k: {"oof": v[0], "val": v[1],
                          "oof_delta": v[0] - BASELINE_OOF, "val_delta": v[1] - BASELINE_VAL}
                      for k, v in methods.items()}
    res["improved_methods"] = [k for k, v in res["summary"].items()
                               if v["oof_delta"] > 0 and v["val_delta"] > 0]
    res["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("IMPROVED:", res["improved_methods"], flush=True)
    print("wrote", p, f"({res['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
