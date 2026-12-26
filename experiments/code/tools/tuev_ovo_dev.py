#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_ovo_dev.py — TUEV 第六轮（dev-only）：OvO 概率耦合 / 先验—权重校正 / gped|pled 专家覆盖。

背景：
 - 6 类锚点 = morph224⊕morph2 等权：train OOF **.6011** / val **.6104**（exp180）；
 - `notes/tuev-clean-pairwise-2026-11-17.md`：gped vs pled **分离得开**（患者独立 holdout BA .772/AUC .875），
   但 6 类模型里这两类召回只有 .57/.45 → 说明瓶颈在**多类决策结构**，不在类对可分性。
本轮三个办法都只改「决策层」，不动特征/预处理：
  A. **OvO + 概率耦合**：15 个类对二分类 logreg（morph2 166 维），用迭代耦合法合成 6 类概率；
  B. **先验/权重校正**：对 6 类概率做 p_c ∝ p_c^β · w_c，β/w 在 **train OOF** 上选；
  C. **gped|pled 专家覆盖**：基线 6 类 top-2 ∈ {gped,pled} 的窗，交给二分类专家裁决。

预注册口径（跑前写死）：
  - 数据/特征：exp143 的 5 s 窗缓存（16 双极 200 Hz）；特征块 base128 / morph224 / morph2_166；
    **官方 eval（test）完全不索引**，只在 train/val 上工作；
  - 基线：`morph224:morph2 = 1:1`（exp180 的锚点）；train 内 5 折（GroupKFold by 患者前缀）算 OOF；
  - 所有超参/选择只看 OOF；val 只报一次；每方法给出 val BA 与逐类 recall；
  - 判据：val BA 比基线（.6104）高 且 OOF BA 比基线（.6011）高 → 算「提升」。
用法：`.venv/bin/python tools/tuev_ovo_dev.py --out runs/<rid>/tuev_ovo.json`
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


def couple(P: dict, K=6, iters=30) -> np.ndarray:
    """P[(a,b)] = p(b | {a,b}) 的数组（对全部样本）；返回 (n,K) 类概率。

    迭代式（Hastie–Tibshirani 的简单不动点）：p_c ← (1/(K−1))·Σ_{j≠c} r_{cj}，再归一化，
    其中 r_{cj} = P(c|{c,j}) 由 P 直接给出。
    """
    n = len(next(iter(P.values())))
    p = np.full((n, K), 1.0 / K)
    for _ in range(iters):
        q = np.zeros((n, K))
        for (a, b), pab in P.items():
            paba = 1.0 - pab                     # P(a | {a,b})
            q[:, a] += paba
            q[:, b] += pab
        q /= (K - 1)
        p = q / q.sum(axis=1, keepdims=True)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=8000, help="OvO 每个类每对最多用多少窗")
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
    groups = pref[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    print(f"train {tr.sum()} val {va.sum()}; test not indexed ({time.time()-t0:.0f}s)", flush=True)

    oof, valp, classes = {}, {}, None
    for name, Xf in blocks.items():
        prob = np.zeros((int(tr.sum()), 6))
        Xt = Xf[tr]
        for ti, vi in splits:
            m = clf().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi])
            classes = m.classes_
        oof[name] = prob
        valp[name] = clf().fit(Xt, y[tr]).predict_proba(Xf[va])
        print(f"{name}: OOF BA {balanced_accuracy_score(y[tr], classes[prob.argmax(1)]):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    res = {"schema": "tuev_ovo_dev/v1",
           "scope": "TUEV 6 类 dev-only；train 5 折(prefix) OOF 选型，val 只报；test 不索引",
           "protocol": {"baseline": "morph224:morph2 = 1:1",
                        "oof_baseline": BASELINE_OOF, "val_baseline": BASELINE_VAL,
                        "selection": "只看 OOF", "cap_per_class_per_pair": args.cap},
           "results": {}}
    ytr, yva = y[tr], y[va]
    p_oof = 0.5 * oof["morph224"] + 0.5 * oof["morph2_166"]
    p_val = 0.5 * valp["morph224"] + 0.5 * valp["morph2_166"]
    res["results"]["baseline_1:1"] = {"oof": metrics(ytr, classes[p_oof.argmax(1)]),
                                      "val": metrics(yva, classes[p_val.argmax(1)])}
    print("baseline OOF %.4f val %.4f" % (res["results"]["baseline_1:1"]["oof"]["ba"],
                                          res["results"]["baseline_1:1"]["val"]["ba"]), flush=True)

    # ---------- B. 先验/权重校正 p_c ∝ p_c^β · w_c，选在 OOF ----------
    prior = np.array([(ytr == c).mean() for c in LABELS])

    def adjust(p, beta, w):
        q = np.power(np.clip(p, 1e-12, None), beta) * w
        return q / q.sum(axis=1, keepdims=True)

    best_b = None
    grid = []
    for beta in (0.5, 0.75, 1.0, 1.25):
        for prior_mode, w in (("none", np.ones(6)),
                              ("inv_prior", 1.0 / prior),
                              ("equal_inv", (1.0 / 6) / prior)):
            q = adjust(p_oof, beta, w)
            ba = float(balanced_accuracy_score(ytr, classes[q.argmax(1)]))
            grid.append({"beta": beta, "prior_mode": prior_mode, "oof_ba": ba})
            if best_b is None or ba > best_b["oof_ba"]:
                best_b = {"beta": beta, "prior_mode": prior_mode, "w": w, "oof_ba": ba}
    qv = adjust(p_val, best_b["beta"], best_b["w"])
    res["prior_correction"] = {"grid": grid, "best": {k: best_b[k] for k in
                                                     ("beta", "prior_mode", "oof_ba")},
                               "val": metrics(yva, classes[qv.argmax(1)])}
    print("prior_corr best", best_b["beta"], best_b["prior_mode"],
          "OOF %.4f" % best_b["oof_ba"],
          "val %.4f" % res["prior_correction"]["val"]["ba"], flush=True)

    # ---------- C. gped|pled 专家覆盖 ----------
    rng = np.random.default_rng(0)
    cap = args.cap
    X2 = Xm2
    # OOF 专家：每个 fold 内训练
    expert_oof = np.zeros(len(ytr))
    for ti, vi in splits:
        rows_tr = np.where(np.isin(ytr[ti], [2, 3]))[0]
        rows_va = np.where(np.isin(ytr[vi], [2, 3]))[0]
        if len(rows_va) == 0:
            continue
        # 类内下采样
        sel = []
        for c in (2, 3):
            idx = rows_tr[ytr[ti][rows_tr] == c]
            if len(idx) > cap:
                idx = rng.choice(idx, size=cap, replace=False)
            sel.append(idx)
        idx = np.concatenate(sel)
        m = clf().fit(X2[tr][ti][idx], (ytr[ti][idx] == 3).astype(int))
        expert_oof[rows_va] = m.predict_proba(X2[tr][vi][rows_va])[:, 1]
    # 全 train 专家 → val
    rows_tr = np.where(np.isin(ytr, [2, 3]))[0]
    sel = []
    for c in (2, 3):
        idx = rows_tr[ytr[rows_tr] == c]
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        sel.append(idx)
    idx = np.concatenate(sel)
    expert_full = clf().fit(X2[tr][idx], (ytr[idx] == 3).astype(int))
    expert_val = expert_full.predict_proba(X2[va])[:, 1]

    def override(p, expert):
        """把 top-2 落在 {gped,pled} 的窗改由二分类专家裁决（输出用 1..6 的原始标签）。"""
        out = classes[p.argmax(axis=1)].copy()
        top2 = np.argsort(-p, axis=1)[:, :2]
        is_pair = np.array([set(t) == {1, 2} for t in top2])   # 列索引 1,2 = gped,pled
        out[is_pair] = np.where(expert[is_pair] >= .5, 3, 2)    # 3=pled, 2=gped
        return out, is_pair

    pred_ov, mask_oof = override(p_oof, expert_oof)
    # 只在 gped/pled 窗上换判决：别的窗保持原判决
    _, mask_val = override(p_val, expert_val)
    res["expert_override"] = {
        "oof": metrics(ytr, pred_ov),
        "val": metrics(yva, override(p_val, expert_val)[0]),
        "n_override_oof": int(mask_oof.sum()), "n_override_val": int(mask_val.sum()),
        "note": "只在基线 top-2 ∈ {gped,pled} 的窗上用二分类专家改写判决",
    }
    print("expert_override OOF %.4f val %.4f (n_val %d)" % (
        res["expert_override"]["oof"]["ba"], res["expert_override"]["val"]["ba"],
        int(mask_val.sum())), flush=True)

    # ---------- A. OvO + 概率耦合（morph2）----------
    pairs = [(a, b) for i, a in enumerate(LABELS) for b in LABELS[i + 1:]]
    # OOF 的配对概率：每 fold 训练 → 预测该 fold 所有窗
    P_oof = {p: np.full(int(tr.sum()), np.nan) for p in pairs}
    for ti, vi in splits:
        for (a, b) in pairs:
            ia = np.where(ytr[ti] == a)[0]
            ib = np.where(ytr[ti] == b)[0]
            if len(ia) == 0 or len(ib) == 0:
                continue
            if len(ia) > cap:
                ia = rng.choice(ia, size=cap, replace=False)
            if len(ib) > cap:
                ib = rng.choice(ib, size=cap, replace=False)
            idx = np.concatenate([ia, ib])
            m = clf().fit(X2[tr][ti][idx], (ytr[ti][idx] == b).astype(int))
            P_oof[(a, b)][vi] = m.predict_proba(X2[tr][vi])[:, 1]
        print(f"  ovo fold done ({time.time()-t0:.0f}s)", flush=True)
    P_val = {}
    for (a, b) in pairs:
        ia = np.where(ytr == a)[0]
        ib = np.where(ytr == b)[0]
        if len(ia) > cap:
            ia = rng.choice(ia, size=cap, replace=False)
        if len(ib) > cap:
            ib = rng.choice(ib, size=cap, replace=False)
        idx = np.concatenate([ia, ib])
        m = clf().fit(X2[tr][idx], (ytr[idx] == b).astype(int))
        P_val[(a, b)] = m.predict_proba(X2[va])[:, 1]
    # 补齐 NaN（某 fold 缺类时）：用 0.5
    for k in P_oof:
        P_oof[k] = np.nan_to_num(P_oof[k], nan=0.5)
    p_oof_ovo = couple({(a - 1, b - 1): P_oof[(a, b)] for (a, b) in pairs})
    p_val_ovo = couple({(a - 1, b - 1): P_val[(a, b)] for (a, b) in pairs})
    cls6 = np.array(LABELS)
    res["results"]["ovo_coupling_morph2"] = {
        "oof": metrics(ytr, cls6[p_oof_ovo.argmax(1)]),
        "val": metrics(yva, cls6[p_val_ovo.argmax(1)]),
    }
    print("ovo OOF %.4f val %.4f" % (res["results"]["ovo_coupling_morph2"]["oof"]["ba"],
                                     res["results"]["ovo_coupling_morph2"]["val"]["ba"]), flush=True)

    # ---------- 组合：OvO 概率再做权重校正（OOF 选）----------
    best_o = None
    for beta in (0.5, 0.75, 1.0, 1.25):
        for pm, w in (("none", np.ones(6)), ("inv_prior", 1.0 / prior),
                      ("equal_inv", (1.0 / 6) / prior)):
            q = adjust(p_oof_ovo, beta, w)
            ba = float(balanced_accuracy_score(ytr, cls6[q.argmax(1)]))
            if best_o is None or ba > best_o["oof_ba"]:
                best_o = {"beta": beta, "prior_mode": pm, "w": w, "oof_ba": ba}
    qv2 = adjust(p_val_ovo, best_o["beta"], best_o["w"])
    p_oof_adj = adjust(p_oof_ovo, best_o["beta"], best_o["w"])
    res["results"]["ovo_plus_prior"] = {
        "oof": metrics(ytr, cls6[p_oof_adj.argmax(1)]),
        "val": metrics(yva, cls6[qv2.argmax(1)]),
        "chosen": {k: best_o[k] for k in ("beta", "prior_mode", "oof_ba")},
    }
    print("ovo+prior OOF %.4f val %.4f" % (res["results"]["ovo_plus_prior"]["oof"]["ba"],
                                           res["results"]["ovo_plus_prior"]["val"]["ba"]),
          flush=True)

    # ---------- 汇总判据 ----------
    def gain(r):
        return {"oof_delta": float(r["oof"]["ba"] - BASELINE_OOF),
                "val_delta": float(r["val"]["ba"] - BASELINE_VAL)}

    summary = {"baseline": {"oof": BASELINE_OOF, "val": BASELINE_VAL}}
    for k, v in res["results"].items():
        if k == "baseline_1:1":
            continue
        summary[k] = {"oof": v["oof"]["ba"], "val": v["val"]["ba"], **gain(v)}
    pc = res["prior_correction"]
    summary["prior_correction"] = {"oof": pc["best"]["oof_ba"], "val": pc["val"]["ba"],
                                   "oof_delta": float(pc["best"]["oof_ba"] - BASELINE_OOF),
                                   "val_delta": float(pc["val"]["ba"] - BASELINE_VAL)}
    summary["expert_override"] = {**{k: res["expert_override"][k]["ba"] for k in ("oof", "val")},
                                  **gain(res["expert_override"])}
    res["summary"] = summary
    improved = [k for k, v in summary.items()
                if isinstance(v, dict) and v.get("oof_delta", 0) > 0 and v.get("val_delta", 0) > 0]
    res["improved_methods"] = improved
    res["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("IMPROVED:", improved, flush=True)
    print("wrote", p, f"({res['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
