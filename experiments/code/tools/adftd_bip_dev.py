#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_bip_dev.py — ADFTD 第五轮：把 TUSL 上的「纵向双极」搬到 ADFTD（dev-only）。

背景：TUSL 上「纵向双极（8 对 10-20 链）」把段级 BA 从 .6876 推到 .7438（`EXP-174`）。
ADFTD 现在的最好是 zsubj⊕mean（参考电极数据，LOSO .6601）。本轮只换参考：
  1. `ref`：原始参考（19 导）→ zsubj⊕mean（= 当前最好，作基线）；
  2. `bip`：纵向双极 8 对 → 同样 zsubj⊕mean；
  3. `ref+bip`：两块拼接；
  4. 分类器 logreg / SVM；划分 70/30（同 adftd_rf）与 LOSO(88)；嵌套 LOSO 选 {ref, bip, ref+bip}。
无 test 评分。用法：`.venv/bin/python tools/adftd_bip_dev.py --out runs/<rid>/adftd_bip.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030, subject_feats  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]  # Fp1-F3 … P4-O2


def clf(kind: str):
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale", class_weight="balanced"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def proba(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    d = m.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def bip_feats(raw19: np.ndarray) -> np.ndarray:
    """raw19: (nseg, 19, 256) → 双极后 5 带 log bandpower (nseg,5,8)。"""
    segs = np.stack([raw19[:, a] - raw19[:, b] for a, b in PAIRS], axis=1)
    f, p = welch(segs.astype(np.float64), fs=FS_TGT, nperseg=256, noverlap=0, axis=-1)
    out = np.empty((len(segs), len(BANDS), len(PAIRS)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        out[:, b] = np.log10(p[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return out


def raw_and_bip(path):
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
    n = data.shape[1] // 256
    segs = data[:, : n * 256].reshape(len(idx), n, 256).transpose(1, 0, 2)
    f, p = welch(segs, fs=FS_TGT, nperseg=256, noverlap=0, axis=-1)
    ref = np.empty((n, len(BANDS), len(CH)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        ref[:, b] = np.log10(p[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return ref, bip_feats(segs)


def zmean(A: np.ndarray) -> np.ndarray:
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    z = ((A - mu) / sd).mean(axis=0).reshape(-1)
    return np.concatenate([z, A.mean(axis=0).reshape(-1)])


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = subjects()
    print(f"subjects {len(items)}", flush=True)
    refs, bips = [], []
    for k, it in enumerate(items, 1):
        r, b = raw_and_bip(it["path"])
        refs.append(r)
        bips.append(b)
        if k % 20 == 0:
            print(f"  feats {k}/{len(items)}", flush=True)
    ys = np.array([it["group"] for it in items])
    parts = {
        "ref": np.stack([zmean(a) for a in refs]),
        "bip": np.stack([zmean(a) for a in bips]),
    }
    parts["ref+bip"] = np.concatenate([parts["ref"], parts["bip"]], axis=1)
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_bip_dev/v1",
           "scope": "ADFTD 3 类 dev-only；参考方式（原始 vs 纵向双极 vs 拼接）；70/30 + LOSO + 嵌套 LOSO；无 test",
           "protocol": {"segment": "1 s / 256 Hz", "features": "zsubj⊕mean（参考）/ zsubj⊕mean（双极 8 对）",
                        "bipolar_pairs": [f"{CH[a]}-{CH[b]}" for a, b in PAIRS]},
           "results": {}}
    loso = {}
    for name, X in parts.items():
        for kind in ("logreg", "svm"):
            r30 = metrics(ys[te], clf(kind).fit(X[tr], ys[tr]).predict(X[te]))
            pl = np.empty(len(ys), dtype=int)
            for i in range(len(ys)):
                m = np.arange(len(ys)) != i
                pl[i] = int(clf(kind).fit(X[m], ys[m]).predict(X[i:i + 1])[0])
            rl = metrics(ys, pl)
            out["results"][f"{name}_{kind}"] = {"7030": r30, "loso": rl}
            if kind == "logreg":
                loso[name] = pl
            print(f"{name:10s} {kind:6s} 70/30 {r30['ba']:.4f} LOSO {rl['ba']:.4f}", flush=True)

    # 嵌套 LOSO：内层 5 折选 {ref, bip, ref+bip}（logreg）
    pred = np.empty(len(ys), dtype=int)
    chosen = []
    for i in range(len(ys)):
        outer = np.arange(len(ys)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        scores = {}
        for name, X in parts.items():
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], ys[idx], groups=idx):
                p[ite] = clf("logreg").fit(X[idx][itr], ys[idx][itr]).predict(X[idx][ite])
            scores[name] = float(balanced_accuracy_score(ys[idx], p))
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        X = parts[best]
        pred[i] = int(clf("logreg").fit(X[outer], ys[outer]).predict(X[i:i + 1])[0])
    out["nested"] = {"loso": metrics(ys, pred)}
    from collections import Counter
    out["nested"]["chosen"] = dict(Counter(chosen))
    rng = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        j = rng.integers(0, len(ys), len(ys))
        if len(np.unique(ys[j])) < 2:
            continue
        d.append(balanced_accuracy_score(ys[j], pred[j])
                 - balanced_accuracy_score(ys[j], loso["ref"][j]))
    out["nested"]["paired_vs_ref"] = {
        "delta": float(balanced_accuracy_score(ys, pred)
                       - balanced_accuracy_score(ys, loso["ref"])),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    # bip 相对 ref 的配对差
    d2 = []
    for _ in range(2000):
        j = rng.integers(0, len(ys), len(ys))
        if len(np.unique(ys[j])) < 2:
            continue
        d2.append(balanced_accuracy_score(ys[j], loso["bip"][j])
                  - balanced_accuracy_score(ys[j], loso["ref"][j]))
    out["bip_vs_ref"] = {"delta": float(balanced_accuracy_score(ys, loso["bip"])
                                       - balanced_accuracy_score(ys, loso["ref"])),
                         "ci95": [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]}
    best_fixed = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])
    out["best_fixed"] = {"config": best_fixed[0], **best_fixed[1]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("nested", round(out["nested"]["loso"]["ba"], 4), out["nested"]["chosen"],
          "paired vs ref", out["nested"]["paired_vs_ref"], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
