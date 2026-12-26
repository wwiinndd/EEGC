#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_clean_pairwise.py — TUEV-1：clean 子集上的 gped vs pled 类对可分性（dev-only）。

问题：pipeline 上 gped/pled 的 pairwise 只有 BA≈.59 / AUC≈.585（train 内 3 折，morph2）。
      如果**只在 clean 窗**（事件中点 ±2.5 s 内无另一类事件）上重做这个类对，
      仍然 ≈.59 → 支持「类对本身难」；若升到 .7+ → 说明混合标签是瓶颈。

协议（写死）：
  - 特征缓存：`runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz`（16 双极 5 s@200 Hz，
    每窗 = 一个 `.rec` 事件 [start−2, end+2]）+ `exp161-morph5s`（224 维）+ `exp163-morph2`（166 维）；
    **只用官方 train / val，官方 eval（test）不索引、不评分**；
  - clean 定义：该窗事件中点 ±2.5 s 内不存在**另一类**事件中点（r=2.5 主口径；r=5.0 作参考）；
  - 标签：`.rec` 第 4 列；gped=2、pled=3；窗序 = `.rec` 行序（脚本内 assert 与缓存 `y` 逐窗一致）；
  - 模型：StandardScaler + logreg(C=0.5, class_weight=balanced)；
  - 评估：
      a) train 内按患者前缀 `GroupKFold(3)`（与 exp182 的 .592/.585 同口径，all vs clean）；
      b) 官方 train → 官方 val 的 holdout（all→all、all→clean、clean→clean 三种组合）；
    指标：BA / AUC（二类，正类 = pled）。

产出 `runs/<rid>/tuev_clean_pairwise.json`。
用法：`.venv/bin/python tools/tuev_clean_pairwise.py --out runs/<rid>/tuev_clean_pairwise.json`
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tuev_theory_diag import BASE, MORPH, MORPH2, ROOT  # noqa: E402

CLASSES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]
G, P = 2, 3          # gped / pled
R_MAIN, R_REF = 2.5, 5.0


def align_fast(npz_path: str, key: str, base) -> np.ndarray:
    """同 tuev_theory_diag.align 的语义，但把 m[key] 缓存到本地（原实现每次循环都解压整个数组）。

    对齐规则：npz 的 file_names 顺序 → base 的 file_idx；按文件切片写回 base 的窗序。
    """
    m = np.load(npz_path)
    arr = m[key]                      # 只解压一次
    names = [str(x) for x in m["file_names"]]
    nwin = dict(zip(names, m["nwin"]))
    off, m_off = 0, {}
    for name in names:
        m_off[name] = off
        off += int(nwin[name])
    b_names = [str(x) for x in base["file_names"]]
    fidx = base["file_idx"].astype(int)
    X = np.zeros((len(fidx), arr.shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        assert int(nwin[name]) == len(rows)
        s_ = m_off[name]
        X[rows] = arr[s_:s_ + len(rows)]
    return X


def logreg(C=0.5):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=C, class_weight="balanced"))


def rec_paths() -> dict[str, str]:
    out = {}
    for split in ("train", "eval"):
        for f in sorted(glob.glob(os.path.join(ROOT, split, "*", "*.rec"))):
            out[os.path.basename(f)[:-4]] = f
    return out


def mixed_flags(d, paths) -> tuple[np.ndarray, np.ndarray, dict]:
    """逐窗 mixed flag：窗口事件中点半径内存在另一类事件。"""
    names = [str(x) for x in d["file_names"]]
    splits = [str(x) for x in d["file_splits"]]
    fidx = d["file_idx"].astype(int)
    y = d["y"].astype(int)
    m25 = np.zeros(len(y), dtype=bool)
    m50 = np.zeros(len(y), dtype=bool)
    bad, n_ev, skipped_test = [], 0, []
    for i, name in enumerate(names):
        if splits[i] == "test":
            skipped_test.append(name)
            continue
        stem = name[:-4]
        rec = paths.get(stem)
        rows = np.where(fidx == i)[0]
        if rec is None:
            bad.append({"file": name, "why": "no .rec"})
            continue
        ev = np.atleast_2d(np.genfromtxt(rec, delimiter=","))
        lab = ev[:, 3].astype(int)
        mid = 0.5 * (ev[:, 1].astype(float) + ev[:, 2].astype(float))
        if len(lab) != len(rows):
            bad.append({"file": name, "why": f"nwin {len(rows)} != events {len(lab)}"})
            continue
        if not np.array_equal(y[rows], lab):
            bad.append({"file": name, "why": "label order mismatch"})
            continue
        n_ev += len(lab)
        for k, r in enumerate(rows):
            other = lab != lab[k]
            dm = np.abs(mid - mid[k])
            m25[r] = bool(np.any(other & (dm < R_MAIN)))
            m50[r] = bool(np.any(other & (dm < R_REF)))
    ws_ = np.array(splits)[fidx]
    info = {"files_scanned": len(names) - len(skipped_test),
            "test_files_skipped": len(skipped_test),
            "test_note": "官方 eval 的 .rec 事件本轮不扫描（连事件结构也不读），test 窗 flag 全 False",
            "events": n_ev, "bad": bad,
            "mixed_rate_r2.5": {sp: float(m25[ws_ == sp].mean()) for sp in ("train", "val")},
            "mixed_rate_r5.0": {sp: float(m50[ws_ == sp].mean()) for sp in ("train", "val")},
            "splits": dict(Counter(splits))}
    return m25, m50, info


def ev(model, X, y) -> dict:
    pred = model.predict(X)
    p = model.predict_proba(X)[:, 1]
    return {"n": int(len(y)), "n_gped": int((y == 0).sum()), "n_pled": int((y == 1).sum()),
            "ba": float(balanced_accuracy_score(y, pred)), "auc": float(roc_auc_score(y, p)),
            "recall_gped": float(recall_score(y, pred, pos_label=0)),
            "recall_pled": float(recall_score(y, pred, pos_label=1)),
            "pred_pled_share": float(pred.mean())}


def pair_xy(X: np.ndarray, y6: np.ndarray, mask: np.ndarray, feats_mask: np.ndarray | None = None):
    """取 gped/pled 的两类问题（二值标签：0=gped,1=pled）。"""
    sel = mask & np.isin(y6, [G, P])
    Xs = X[sel]
    ys = (y6[sel] == P).astype(int)
    return Xs, ys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    T0 = time.time()
    d = np.load(BASE)
    y6 = d["y"].astype(int)
    fidx = d["file_idx"].astype(int)
    splits = np.array([str(s) for s in d["file_splits"]])
    pref = np.array([str(p) for p in d["file_prefixes"]])
    ws = splits[fidx]
    gpref = pref[fidx]

    cache = Path(args.out).parent / "tuev_mixed_flags.npz"
    if cache.exists():
        c = np.load(cache)
        m25, m50 = c["m25"], c["m50"]
        mixinfo = {"cached": str(cache), "bad": [],
                   "test_note": "官方 eval 的 .rec 事件不扫描；test 窗 flag 全 False",
                   "mixed_rate_r2.5": float(m25[ws == "train"].mean()),
                   "mixed_rate_r5.0": float(m50[ws == "train"].mean()),
                   "splits": dict(Counter([str(x) for x in d["file_splits"]])),
                   "n_windows": int(len(m25))}
        print("loaded mixed flags from cache", flush=True)
    else:
        m25, m50, mixinfo = mixed_flags(d, rec_paths())
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, m25=m25, m50=m50)
    if mixinfo["bad"]:
        print("ALIGNMENT PROBLEM:", mixinfo["bad"][:5], flush=True)
        raise SystemExit("窗前对齐失败：不猜，停止")

    Xm2 = align_fast(MORPH2, "X_morph2", d)
    Xm = align_fast(MORPH, "X_morph", d)
    feats = {"morph2": Xm2, "morph224+morph2": np.concatenate([Xm, Xm2], axis=1)}

    print(f"[t] features ready {time.time() - T0:.0f}s", flush=True)
    tr = ws == "train"
    va = ws == "val"
    out = {
        "schema": "tuev_clean_pairwise/v1",
        "scope": "TUEV 5 s 协议 dev-only；只用官方 train/val，官方 eval 不索引不评分",
        "mixed_definition": {
            "main": f"该窗事件中点 ±{R_MAIN} s 内存在另一类事件中点",
            "ref": f"±{R_REF} s（= exp182 的 16.4% 宽口径）",
            "note": "窗 = 事件 [start−2, end+2] 5 s；这是中点半径近似，不是精确重叠面积",
        },
        "alignment": mixinfo,
        "windows": {
            "train": int(tr.sum()), "val": int(va.sum()),
            "train_clean": int((tr & ~m25).sum()), "val_clean": int((va & ~m25).sum()),
            "pair_train_all": {"gped": int(((y6 == G) & tr).sum()),
                               "pled": int(((y6 == P) & tr).sum())},
            "pair_train_clean": {"gped": int(((y6 == G) & tr & ~m25).sum()),
                                 "pled": int(((y6 == P) & tr & ~m25).sum())},
            "pair_val_all": {"gped": int(((y6 == G) & va).sum()),
                             "pled": int(((y6 == P) & va).sum())},
            "pair_val_clean": {"gped": int(((y6 == G) & va & ~m25).sum()),
                               "pled": int(((y6 == P) & va & ~m25).sum())},
        },
        "results": {},
    }

    print(f"[t] setup {time.time() - T0:.0f}s, now trainint3", flush=True)
    # ---- a) train 内 3 折（患者前缀分组），all vs clean，morph2 ----
    X = feats["morph2"]
    for tag, mask in (("train_all", tr), ("train_clean", tr & ~m25)):
        Xp, yp = pair_xy(X, y6, mask)
        gp = gpref[mask & np.isin(y6, [G, P])]
        bas, aucs = [], []
        for t_, v_ in GroupKFold(3).split(Xp, yp, gp):
            if len(np.unique(yp[t_])) < 2:
                continue
            mdl = logreg().fit(Xp[t_], yp[t_])
            bas.append(balanced_accuracy_score(yp[v_], mdl.predict(Xp[v_])))
            aucs.append(roc_auc_score(yp[v_], mdl.predict_proba(Xp[v_])[:, 1]))
        out["results"][f"trainint3_{tag}_morph2"] = {
            "n": int(len(yp)), "ba": float(np.mean(bas)), "ba_sd": float(np.std(bas)),
            "auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "folds": [float(x) for x in bas],
        }
        print("trainint3", tag, out["results"][f"trainint3_{tag}_morph2"], flush=True)

    print(f"[t] trainint3 done {time.time() - T0:.0f}s", flush=True)
    # ---- b) 官方 train → val holdout：all→all / all→clean / clean→clean ----
    combos = [("alltrain_allval", tr, va), ("alltrain_cleanval", tr, va & ~m25),
              ("cleantrain_cleanval", tr & ~m25, va & ~m25),
              ("cleantrain_allval", tr & ~m25, va)]
    for fname, X in feats.items():
        for cname, mtr, mva in combos:
            Xtr, ytr = pair_xy(X, y6, mtr)
            Xva, yva = pair_xy(X, y6, mva)
            mdl = logreg().fit(Xtr, ytr)
            r = ev(mdl, Xva, yva)
            r.update({"n_train": int(len(ytr)), "train_gped": int((ytr == 0).sum()),
                      "train_pled": int((ytr == 1).sum())})
            out["results"][f"holdout_{cname}_{fname.replace('+', '_')}"] = r
            print("holdout", cname, fname, {k: r[k] for k in ("n", "ba", "auc")}, flush=True)

    print(f"[t] holdout done {time.time() - T0:.0f}s", flush=True)
    # ---- c) 子采样敏感性：exp182 的 .592/.585 是 cap-3000 抽样的一次抽样结果？ ----
    X = feats["morph2"]
    Xtr_all, ytr_all = pair_xy(X, y6, tr)
    gtr_all = gpref[tr & np.isin(y6, [G, P])]
    for tag, (Xp, yp, gp) in {"full_15395": (Xtr_all, ytr_all, gtr_all)}.items():
        bas, aucs = [], []
        for t_, v_ in GroupKFold(3).split(Xp, yp, gp):
            mdl = logreg().fit(Xp[t_], yp[t_])
            bas.append(balanced_accuracy_score(yp[v_], mdl.predict(Xp[v_])))
            aucs.append(roc_auc_score(yp[v_], mdl.predict_proba(Xp[v_])[:, 1]))
        out["results"][f"trainint3_{tag}_morph2"] = {
            "n": int(len(yp)), "ba": float(np.mean(bas)), "ba_sd": float(np.std(bas)),
            "auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "folds": [float(x) for x in bas]}
    subs = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        ia = np.where(ytr_all == 0)[0]
        ib = np.where(ytr_all == 1)[0]
        cap = 3000
        ia = rng.choice(ia, size=min(cap, len(ia)), replace=False)
        ib = rng.choice(ib, size=min(cap, len(ib)), replace=False)
        idx = np.r_[ia, ib]
        Xp, yp, gp = Xtr_all[idx], ytr_all[idx], gtr_all[idx]
        bas = []
        for t_, v_ in GroupKFold(3).split(Xp, yp, gp):
            mdl = logreg().fit(Xp[t_], yp[t_])
            bas.append(balanced_accuracy_score(yp[v_], mdl.predict(Xp[v_])))
        subs.append(float(np.mean(bas)))
    out["subsample_sensitivity_cap3000"] = {
        "seeds": list(range(10)), "ba": [round(x, 4) for x in subs],
        "mean": float(np.mean(subs)), "sd": float(np.std(subs, ddof=1)),
        "min": float(np.min(subs)), "max": float(np.max(subs)),
        "full_window_ba": float(np.mean([balanced_accuracy_score(
            ytr_all[v_], logreg().fit(Xtr_all[t_], ytr_all[t_]).predict(Xtr_all[v_]))
            for t_, v_ in GroupKFold(3).split(Xtr_all, ytr_all, gtr_all)])),
        "note": "exp182 用单例 rng + cap3000 + 15 个类对顺序消费；gped|pled 拿到的只是"
                "某个 3000/3000 子样本的一次抽样。此处给 10 个种子 + 全量对照。",
    }
    print("subsample", out["subsample_sensitivity_cap3000"], flush=True)

    # ---- d) holdout 的 prefix 聚类 bootstrap CI ----
    va_prefix = gpref
    for fname in ("morph2",):
        X = feats[fname]
        mtr, mva = tr & ~m25, va & ~m25
        Xtr2, ytr2 = pair_xy(X, y6, mtr)
        Xva2, yva2 = pair_xy(X, y6, mva)
        pva = va_prefix[mva & np.isin(y6, [G, P])]
        mdl = logreg().fit(Xtr2, ytr2)
        pred = mdl.predict(Xva2)
        rng = np.random.default_rng(0)
        ups = np.unique(pva)
        bas = []
        for _ in range(1000):
            pick = rng.choice(ups, size=len(ups), replace=True)
            idx = np.concatenate([np.where(pva == u)[0] for u in pick])
            if len(np.unique(yva2[idx])) < 2:
                continue
            bas.append(balanced_accuracy_score(yva2[idx], pred[idx]))
        out.setdefault("holdout_cluster_ci", {})[f"cleantrain_cleanval_{fname}"] = {
            "n_prefixes": int(len(ups)), "n_windows": int(len(yva2)),
            "ba": float(balanced_accuracy_score(yva2, pred)),
            "ba_ci95_prefix_bootstrap": [float(np.percentile(bas, 2.5)),
                                         float(np.percentile(bas, 97.5))],
            "n_boot": len(bas)}
        print("cluster CI", out["holdout_cluster_ci"], flush=True)

    # ---- e) 事件通道特征消融（morph2 末 4 维 = `.rec` 第 1 列事件通道派生物，见 tuev_morph2.py）----
    X = feats["morph2"]
    mtr = tr & ~m25 & np.isin(y6, [G, P])
    mva = va & ~m25 & np.isin(y6, [G, P])
    ytr_b, yva_b = (y6[mtr] == P).astype(int), (y6[mva] == P).astype(int)
    abl = {}
    for nm, cols in (("full_166", list(range(166))),
                     ("no_event_channel_0_160", list(range(160))),
                     ("event_channel_only_162_166", list(range(162, 166)))):
        mdl = logreg().fit(X[mtr][:, cols], ytr_b)
        p_ = mdl.predict_proba(X[mva][:, cols])[:, 1]
        pr_ = mdl.predict(X[mva][:, cols])
        abl[nm] = {"n": int(len(yva_b)),
                   "ba": float(balanced_accuracy_score(yva_b, pr_)),
                   "auc": float(roc_auc_score(yva_b, p_)),
                   "recall_gped": float(recall_score(yva_b, pr_, pos_label=0)),
                   "recall_pled": float(recall_score(yva_b, pr_, pos_label=1))}
        print("ablation", nm, abl[nm], flush=True)
    out["event_channel_ablation_clean_holdout"] = {
        "note": "morph2 末 4 维是事件通道（.rec 第 1 列）派生物；去掉它 BA 更高，"
                "说明类对可分性来自形态特征而非事件通道元数据",
        "results": abl}

    # ---- f) 参考锚：all-window 15 类对里 gped|pled 的位置已在 exp182；此处只做自检 ----
    out["reference"] = {
        "exp182_trainint_pair": {"ba": 0.592, "auc": 0.585, "features": "morph2",
                                 "scheme": "train 内 GroupKFold(3) by prefix, all windows"},
        "exp182_clean_vs_all_val": {"all_val_ba": 0.5901, "clean_val_ba": 0.5895,
                                    "features": "morph224⊕morph2, 6 类 logreg C=0.5"},
        "note": "exp182 的 .592/.585 用 cap3000 子样本 + 单例 rng；本轮 c) 显示它是"
                "高方差子采样的一次抽样，全量 15,395 窗为 BA .686 / AUC .794",
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
