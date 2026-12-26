#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_repr2_dev.py — ADFTD 第九轮：段长 / 相对功率 / 被试自适应频带 / 段级模型（dev-only）。

背景：
  - 特征库（频带比值、谱斜率、alpha 峰、Hjorth、慢化分位、区域相干）与 EA 黎曼切空间
    在 `runs/exp224-adftd-ftrbank-20261118` 全部未超过 base（zsubj⊕mean，LOSO .6601）；
  - 已排除的关键变量：1 s vs 10 s（1 s 更好）、双极、空间滤波、层级、熵、+grad。
  - 本轮只换"同一表示族内的三个结构变量"，不动数据/标签/划分：
    1. **段长**：1 / 2 / 4 / 10 s（2 s、4 s 从未测过；1 s 与 10 s 之间可能有更好折中）；
    2. **归一化族**：raw mean、被试内 z、相对功率（rel：每段减 5 带均值）、zsubj⊕mean；
    3. **被试自适应频带**：以每被试枕-顶 alpha 峰 f0 定义 theta/alpha/beta 边界
       （固定频带会错过 alpha 峰频的个体差异；AD 的 alpha 慢化本身就是信号）；
    4. **段级模型**：被试内 z 后的段特征池化训练 logreg，被试级 = 段概率/对数几率均值，
       并与被试级特征模型做概率融合。
  **test 不参与**；分类器固定 logreg(C=1, balanced)（分类器调参另文）。
用法：`.venv/bin/python tools/adftd_repr2_dev.py --out runs/<rid>/adftd_repr2.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

SEG = 256
SEGS = [1, 2, 4, 10]


def clf(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=C))


def bandpower_from_psd(f, psd, bands):
    out = np.empty((psd.shape[0], len(bands), psd.shape[1]), dtype=np.float32)
    for b, (lo, hi) in enumerate(bands):
        out[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return out


def adaptive_bands(f0: float):
    a_lo, a_hi = max(4.0, f0 - 2.0), min(13.5, f0 + 2.0)
    return [(1.0, 4.0), (max(4.0, f0 - 6.0), a_lo), (a_lo, a_hi),
            (a_hi, min(45.0, a_hi + 15.0)), (min(45.0, a_hi + 15.0), 45.0)]


def zsubj(A: np.ndarray) -> np.ndarray:
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    return ((A - mu) / sd).mean(axis=0).reshape(-1)


def rel(A: np.ndarray) -> np.ndarray:
    R = A - A.mean(axis=1, keepdims=True)
    return R.mean(axis=0).reshape(-1)


def zrel(A: np.ndarray) -> np.ndarray:
    R = A - A.mean(axis=1, keepdims=True)
    return zsubj(R)


def subject_repr(path: Path) -> dict:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    if len(idx) != len(CH):
        raise SystemExit(f"{path.name}: 缺导")
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()
    out: dict[str, np.ndarray] = {}
    seg_feats: dict[int, np.ndarray] = {}
    for seg_s in SEGS:
        n = data.shape[1] // (seg_s * SEG)
        X = data[:, : n * seg_s * SEG].reshape(len(CH), n, seg_s * SEG).transpose(1, 0, 2)
        f, psd = welch(X, fs=FS_TGT, nperseg=min(seg_s * SEG, 1024), noverlap=0, axis=-1)
        A = bandpower_from_psd(f, psd, BANDS)
        seg_feats[seg_s] = A
        out[f"A{seg_s}"] = A
        out[f"zsubj_{seg_s}"] = zsubj(A)
        out[f"mean_{seg_s}"] = A.mean(axis=0).reshape(-1)
        out[f"rel_{seg_s}"] = rel(A)
        out[f"zrel_{seg_s}"] = zrel(A)
        out[f"base_{seg_s}"] = np.concatenate([out[f"zsubj_{seg_s}"], out[f"mean_{seg_s}"]])
        if seg_s == 1:
            # 自适应频带：用 1 s 段 PSD 的被试均值，f0 = 枕/顶/后颞 7–13 Hz 峰
            psd_m = psd.mean(axis=0)                     # (ch, nf)
            sel = [CH.index(c) for c in ["O1", "O2", "P3", "P4", "T5", "T6"]]
            fm = (f >= 7) & (f <= 13)
            f0 = float(f[fm][np.argmax(psd_m[sel][:, fm].mean(axis=0))])
            bands_ad = adaptive_bands(f0)
            Aad = bandpower_from_psd(f, psd, bands_ad)
            out["f0"] = np.array([f0])
            out["zsubj_ad"] = zsubj(Aad)
            out["mean_ad"] = Aad.mean(axis=0).reshape(-1)
            out["base_ad"] = np.concatenate([out["zsubj_ad"], out["mean_ad"]])
            out["bands_ad"] = np.array(bands_ad, dtype=np.float64)
    # 段级模型原料：1 s 段的被试内 z（逐段），保存 (n,95) float32
    A1 = seg_feats[1]
    mu = A1.mean(axis=(0, 2), keepdims=True)
    sd = A1.std(axis=(0, 2), keepdims=True) + 1e-9
    out["seg_z_1"] = ((A1 - mu) / sd).reshape(len(A1), -1).astype(np.float32)
    return out


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def loso_pred(X, y):
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pr


def agg_seg_prob(per, y, tr, te, agg="logit"):
    """段级模型：训练集段特征池化 → 被试级段概率（或 logit）均值。"""
    Xtr = np.concatenate([per[i]["seg_z_1"] for i in tr])
    ytr = np.concatenate([[y[i]] * len(per[i]["seg_z_1"]) for i in tr])
    mdl = clf().fit(Xtr, ytr)
    probs = [mdl.predict_proba(per[i]["seg_z_1"]) for i in range(len(y))]
    subj = np.empty((len(y), 3))
    for i, prob in enumerate(probs):
        if agg == "logit":
            s = np.log(np.clip(prob, 1e-6, 1))
            s = s - s.mean(axis=1, keepdims=True)
            subj[i] = s.mean(axis=0)
        else:
            subj[i] = prob.mean(axis=0)
    return subj, mdl


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-seg", action="store_true", help="跳过段级模型（耗时，单独跑）")
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    ys = np.array([it["group"] for it in items])
    print(f"subjects {len(items)}", flush=True)
    per = []
    for k, it in enumerate(items, 1):
        per.append(subject_repr(it["path"]))
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} repr, {time.time() - t0:.0f}s", flush=True)
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_repr2_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only：段长/归一化/自适应频带/段级模型；无 test 评分",
           "protocol": {"fs": FS_TGT, "segments_s": SEGS, "bands": BANDS,
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "adaptive_band_anchor": "1 s 段 PSD 均值、O1/O2/P3/P4/T5/T6 的 7–13 Hz 峰 f0",
                        "transductive": ["zsubj", "zrel", "seg_z_1 (段级 z)", "自适应频带 f0"]},
           "results": {}, "f0": {}, "paid": {}}

    sets = {}
    for seg_s in SEGS:
        sets[f"zsubj+mean@{seg_s}s"] = np.stack([p[f"base_{seg_s}"] for p in per])
    for key, name in (("rel", "rel@1s"), ("zrel", "zrel@1s")):
        sets[name] = np.stack([p[f"{key}_1"] for p in per])
    sets["zsubj@1s"] = np.stack([p["zsubj_1"] for p in per])
    sets["mean@1s"] = np.stack([p["mean_1"] for p in per])
    sets["zsubj+mean+rel@1s"] = np.stack([np.concatenate([p["base_1"], p["rel_1"]]) for p in per])
    sets["adaptive(zsubj+mean)@1s"] = np.stack([p["base_ad"] for p in per])
    sets["adaptive zsubj@1s"] = np.stack([p["zsubj_ad"] for p in per])

    for name, X in sets.items():
        pred30 = clf().fit(X[tr], ys[tr]).predict(X[te])
        pl = loso_pred(X, ys)
        out["results"][name] = {"dim": int(X.shape[1]), "7030": metrics(ys[te], pred30),
                                "loso": metrics(ys, pl)}
        print(f"{name:26s} dim {X.shape[1]:3d} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f}", flush=True)

    out["f0"] = {"values": [float(p["f0"][0]) for p in per],
                 "mean": float(np.mean([p["f0"][0] for p in per])),
                 "sd": float(np.std([p["f0"][0] for p in per]))}

    if args.skip_seg:
        out["elapsed_s"] = round(time.time() - t0, 1)
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        np.savez_compressed(p.parent / "repr2.npz",
                            **{k.replace("@", "_"): v for k, v in sets.items()}, y=ys)
        print("wrote", p, "(skip-seg)", flush=True)
        return 0

    # 段级模型（严格 LOSO：只用其余被试的段训练；训练集每被试最多抽 120 段；段级 z 由被试自身无标签段得到）
    rng = np.random.default_rng(0)
    seg_prob_oof = np.empty((len(ys), 3))
    for i in range(len(ys)):
        m = np.arange(len(ys)) != i
        Xl, yl = [], []
        for j in np.where(m)[0]:
            Z = per[j]["seg_z_1"]
            take = Z if len(Z) <= 120 else Z[rng.choice(len(Z), 120, replace=False)]
            Xl.append(take)
            yl.append(np.full(len(take), ys[j]))
        mdl = clf().fit(np.concatenate(Xl), np.concatenate(yl))
        prob = mdl.predict_proba(per[i]["seg_z_1"])
        s_ = np.log(np.clip(prob, 1e-6, 1))
        s_ = s_ - s_.mean(axis=1, keepdims=True)
        seg_prob_oof[i] = s_.mean(axis=0)
        if (i + 1) % 10 == 0:
            print(f"  seg-model fold {i + 1}/{len(ys)}", flush=True)
    seg_pred = seg_prob_oof.argmax(axis=1)
    out["results"]["segmodel_loso@1s"] = {"dim": "段级（每被试≤120段训练）", "loso": metrics(ys, seg_pred)}
    print("strict seg-model LOSO", round(out["results"]["segmodel_loso@1s"]["loso"]["ba"], 4),
          flush=True)

    # 融合：被试级 base 模型概率 × 段级模型概率（LOSO OOF）
    baseX = sets["zsubj+mean@1s"]
    base_prob = np.empty((len(ys), 3))
    for i in range(len(ys)):
        m = np.arange(len(ys)) != i
        mdl = clf().fit(baseX[m], ys[m])
        base_prob[i] = mdl.predict_proba(baseX[i:i + 1])[0]
    for w in (0.25, 0.5, 0.75):
        fused = w * np.log(np.clip(base_prob, 1e-6, 1)) + (1 - w) * np.log(
            np.clip(seg_prob_oof, 1e-6, 1))
        pred = fused.argmax(axis=1)
        out["results"][f"fuse_base{w}_seg{round(1 - w, 2)}"] = {"loso": metrics(ys, pred)}
        print(f"fuse w={w} LOSO {out['results'][f'fuse_base{w}_seg{round(1 - w, 2)}']['loso']['ba']:.4f}",
              flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "repr2.npz",
                        **{k.replace("@", "_"): v for k, v in sets.items()}, y=ys)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
