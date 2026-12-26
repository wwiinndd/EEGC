#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_split_dev.py — TUSL-1：固定 seed 的 **patient-level 6:2:2**（dev-only）。

回答「换成分层、固定 seed 的 patient-level 60/20/20 + train-only 归一化后，
TUSL 3 类（bckg/slow/seiz）的 BA 是多少；和 nested .6718 / 固定 test .5714 怎么比」。

协议（本脚本写死，跑前声明；不读 test，参 INV-035）：
  - 数据：`/home/argonaut/DataDisk/Epolepsy/TUSL/edf`，复用 `tools/tusl_rf.py` 的
    `anns()` + `edf_segments()`（19 导、10 s、256 Hz 原生）；
  - 划分：**患者（folder）级**，患者按 id 排序后按「患者主导类」分层 60/20/20，
    `random_state=seed`；主口径 seed=0，敏感性 seed=0..4；
  - 归一化：三种（全部只用 **train** 统计量）——
      `none`：不做；
      `z_global`：train 段全部样本×通道的标量 mean/std（干净的 CSBrain 全局 z）；
      `z_channel`：train 段 **逐通道** mean/std；
  - 特征：5 频带 log bandpower（welch nperseg=512, noverlap=256）+ rel（减段内通道均值）
    + stats（通道均值/标准差/8 对左右不对称）；
  - 分类器：logreg(C=1, class_weight=balanced) / LDA(lsqr, shrinkage=auto)，均包 StandardScaler
    （scaler 只在 train 上 fit）；
  - 指标：**段级**与**患者级**（患者内段概率均值 → argmax）的 BA / Kappa / weighted F1
    + 逐类 recall（患者级）。

产出：`runs/<rid>/tusl_split.json`（+ 本目录 arm.json）。
用法：`.venv/bin/python tools/tusl_split_dev.py --out runs/<rid>/tusl_split.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import BANDS, CH, FS, anns, bank, edf_segments, feats  # noqa: E402

CLASSES = ["bckg", "slow", "seiz"]


def split_patients(pat: np.ndarray, y: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """患者级分层 60/20/20；分层键 = 患者主导类。"""
    pats = np.sort(np.unique(pat))
    dom = []
    for p in pats:
        cnt = np.bincount(y[pat == p], minlength=3)
        dom.append(int(cnt.argmax()))
    dom = np.asarray(dom)
    tr, rest = train_test_split(np.arange(len(pats)), test_size=0.4, random_state=seed,
                                stratify=dom)
    va, te = train_test_split(rest, test_size=0.5, random_state=seed, stratify=dom[rest])
    masks = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        masks[name] = np.isin(pat, pats[idx])
    return {"pats": pats, "dom": dom, "idx": {"train": tr, "val": va, "test": te},
            "masks": masks}


def norm_params(X: np.ndarray, tr: np.ndarray, mode: str):
    """只用 train 段估计归一化统计量。"""
    if mode == "none":
        return None
    if mode == "z_global":
        sub = X[tr]
        return float(sub.mean()), float(sub.std() + 1e-9)
    if mode == "z_channel":
        sub = X[tr]
        return sub.mean(axis=(0, 2), keepdims=True), sub.std(axis=(0, 2), keepdims=True) + 1e-9
    raise ValueError(mode)


def apply_norm(X: np.ndarray, par, mode: str) -> np.ndarray:
    if par is None:
        return X
    if mode == "z_global":
        return (X - par[0]) / par[1]
    return (X - par[0]) / par[1]


def clf(kind: str):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def scores(y: np.ndarray, pred: np.ndarray, unit: str) -> dict:
    return {"unit": unit, "n": int(len(y)),
            "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(recall_score(y, pred, labels=[k],
                                                                average=None, zero_division=0)[0])
                                 for k in range(3)}}


def patient_labels(pat: np.ndarray, y: np.ndarray) -> dict[str, int]:
    """患者级标签 = 段标签的**主导类**（并列取较小类号）。

    TUSL 的真实单位是 10 s 段；一个患者常有多个类（本数据 38 人里只有 9 人是单一类），
    因此「患者级标签」只是聚合口径，不是真值——笔记里必须写明。
    """
    lab = {}
    for p in np.sort(np.unique(pat)):
        cnt = np.bincount(y[pat == p], minlength=3)
        lab[str(p)] = int(cnt.argmax())
    return lab


def patient_pred(pat: np.ndarray, y: np.ndarray, prob: np.ndarray, mask: np.ndarray,
                 plab: dict[str, int]):
    """患者内段概率均值 → argmax；只用 mask 内的段。标签用患者主导类。"""
    yt, yp, ids = [], [], []
    for p in np.sort(np.unique(pat[mask])):
        rows = mask & (pat == p)
        if rows.sum() == 0:
            continue
        yt.append(plab[str(p)])
        yp.append(int(prob[rows].mean(axis=0).argmax()))
        ids.append(str(p))
    return np.asarray(yt), np.asarray(yp), ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--main-seed", type=int, default=0)
    args = ap.parse_args(argv)

    X, y, pat = edf_segments(anns())
    plab = patient_labels(pat, y)
    pats_all = np.sort(np.unique(pat))
    purity = {
        "patients": int(len(pats_all)),
        "pure_single_class": int(sum(
            1 for p in pats_all if len(set(y[pat == p].tolist())) == 1)),
        "dominant_label_counts": {CLASSES[c]: int(sum(1 for v in plab.values() if v == c))
                                  for c in range(3)},
        "segments_per_patient": {str(k): int(v) for k, v in sorted(
            __import__("collections").Counter(
                [int((pat == p).sum()) for p in pats_all]).items())},
        "note": "TUSL 的真实评测单位是段；患者级标签=主导类，仅作聚合口径，不是真值",
    }
    print(f"segments {len(y)} patients {len(pats_all)} shapes {X.shape} "
          f"pure {purity['pure_single_class']}", flush=True)
    F = feats(X)
    banks_raw = bank(F)  # bp95 / rel95 / stats（归一化前特征，用于 none 口径与描述）

    modes = ["none", "z_global", "z_channel"]
    plans = [("bp95_logreg", "bp95", "logreg"), ("bp95_lda", "bp95", "lda"),
             ("rel95_logreg", "rel95", "logreg"), ("stats_lda", "stats", "lda")]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    runs = []
    for seed in seeds:
        sp = split_patients(pat, y, seed)
        m = sp["masks"]
        if seed == args.main_seed:
            split_desc = {
                "train_patients": [str(p) for p in sp["pats"][sp["idx"]["train"]]],
                "val_patients": [str(p) for p in sp["pats"][sp["idx"]["val"]]],
                "test_patients": [str(p) for p in sp["pats"][sp["idx"]["test"]]],
                "segments": {k: int(v.sum()) for k, v in m.items()},
                "class_counts": {k: {CLASSES[c]: int(np.bincount(y[v], minlength=3)[c])
                                     for c in range(3)} for k, v in m.items()},
                "patient_dominant_counts": {
                    "train": {CLASSES[c]: int(np.bincount(sp["dom"][sp["idx"]["train"]],
                                                         minlength=3)[c]) for c in range(3)},
                    "val": {CLASSES[c]: int(np.bincount(sp["dom"][sp["idx"]["val"]],
                                                       minlength=3)[c]) for c in range(3)},
                    "test": {CLASSES[c]: int(np.bincount(sp["dom"][sp["idx"]["test"]],
                                                        minlength=3)[c]) for c in range(3)}},
            }
        for mode in modes:
            par = norm_params(X, sp["masks"]["train"], mode)
            Xn = apply_norm(X, par, mode)
            Fn = feats(Xn) if mode != "none" else F
            B = bank(Fn)
            for pid, key, kind in plans:
                mdl = clf(kind).fit(B[key][m["train"]], y[m["train"]])
                pred_all = mdl.predict(B[key])
                prob_all = mdl.predict_proba(B[key])
                seg_ev = scores(y[m["val"]], pred_all[m["val"]], "segment/val")
                pt_ev = None
                yp, pp, _ = patient_pred(pat, y, prob_all, m["val"], plab)
                pt_ev = scores(yp, pp, "patient/val")
                runs.append({"seed": seed, "norm": mode, "plan": pid,
                             "val_segment": seg_ev, "val_patient": pt_ev})
                print(f"seed {seed} {mode:9s} {pid:14s} "
                      f"val seg {seg_ev['ba']:.4f} pat {pt_ev['ba']:.4f}", flush=True)

    # 汇总：主 seed 明细 + 跨 seed 均值/标准差（select 只用 val，不能看 test）
    def agg(key_metric: str):
        out = {}
        for (mode, pid) in {(r["norm"], r["plan"]) for r in runs}:
            for unit in ("val_segment", "val_patient"):
                v = [r[unit]["ba"] for r in runs if r["norm"] == mode and r["plan"] == pid]
                out.setdefault(f"{mode}|{pid}", {})[unit + "_mean"] = float(np.mean(v))
                out[f"{mode}|{pid}"][unit + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        return out

    main = [r for r in runs if r["seed"] == args.main_seed]
    best = max(main, key=lambda r: r["val_patient"]["ba"])
    out = {
        "schema": "tusl_split_dev/v1",
        "scope": "TUSL 3 类 dev-only；20% 患者 test 组本轮完全未评分（只保留给将来的预注册 test）",
        "data": {"segments": int(len(y)), "patients": int(len(np.unique(pat))),
                 "channels": len(CH), "fs": FS, "window_s": 10.0,
                 "bands": BANDS, "channel_order": CH},
        "protocol": {"split_unit": "patient(folder)", "stratify_key": "患者主导类",
                     "ratios": [0.6, 0.2, 0.2], "seeds": seeds, "main_seed": args.main_seed,
                     "norm_fit": "train only", "norm_modes": modes,
                     "classifiers": ["logreg(C=1,balanced)", "LDA(lsqr,shrinkage=auto)"],
                     "feature_plans": [p[0] for p in plans]},
        "patient_label_caveat": purity,
        "split_seed_main": split_desc,
        "results": runs,
        "aggregate_across_seeds": agg("ba"),
        "selected_by_val_patient": {"seed": best["seed"], "norm": best["norm"],
                                    "plan": best["plan"],
                                    "val_patient": best["val_patient"],
                                    "val_segment": best["val_segment"]},
        "anchors_not_directly_comparable": {
            "nested_patient_grouped_5fold_segment": 0.6718,
            "fixed_test_8patients_segment": 0.5714,
            "note": "nested .6718 是段级 patient-grouped 5 折 CV（无独立 test）；"
                    ".5714 是固定 8 患者 test（已用尽）。本实验只报 dev，不产生最终数字。",
        },
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=False) + "\n",
                 encoding="utf-8")
    print("selected(by val patient BA):", out["selected_by_val_patient"], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
