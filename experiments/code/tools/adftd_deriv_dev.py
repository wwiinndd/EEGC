#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_deriv_dev.py — ADFTD 第十一轮：官方 derivatives（预处理+去噪）数据源（dev-only）。

背景：ADFTD 的 raw 通道含眼动/肌电/吞咽伪迹（数据集 README 明说 raw 未去伪迹），
官方 `derivatives/` 已做 0.5–45 Hz 带通、A1-A2 重参考、ASR、ICA+ICLabel 去眼/颌伪迹。
现有全部结果都用 raw。本轮把**数据源**作为唯一变量：
  - 同一管线（1 s / 256 Hz / 5 带 log bandpower / zsubj⊕mean / logreg / 70-30 + LOSO）；
  - 对比 raw base（缓存 `runs/exp224-.../feats.npz`，LOSO .6601）与 derivatives base；
  - 另给 derivatives 的 rel / zrel / 自适应频带，以及 raw⊕deriv 拼接；
  - 嵌套 LOSO 在 {raw, deriv, raw+deriv, deriv_ad} 里选，给无选择偏差估计；配对 bootstrap。
**test 不参与**。
用法：`.venv/bin/python tools/adftd_deriv_dev.py --raw-feats runs/exp224.../feats.npz --out <json>`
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402
from adftd_repr2_dev import adaptive_bands, bandpower_from_psd, rel, zrel, zsubj  # noqa: E402

SEG = 256
DERIV = Path("/home/argonaut/DataDisk/ADFTD/derivatives")


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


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


def paired_ci(y, pa, pb, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        d.append(balanced_accuracy_score(y[j], pa[j]) - balanced_accuracy_score(y[j], pb[j]))
    return {"delta": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def deriv_feats(path: Path) -> dict[str, np.ndarray]:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    if len(idx) != len(CH):
        raise SystemExit(f"{path.name}: 缺导 {sorted(set(CH) - set(names))}")
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()
    n = data.shape[1] // SEG
    X = data[:, : n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)
    f, psd = welch(X, fs=FS_TGT, nperseg=SEG, noverlap=0, axis=-1)
    A = bandpower_from_psd(f, psd, BANDS)
    psd_m = psd.mean(axis=0)
    sel = [CH.index(c) for c in ["O1", "O2", "P3", "P4", "T5", "T6"]]
    fm = (f >= 7) & (f <= 13)
    f0 = float(f[fm][np.argmax(psd_m[sel][:, fm].mean(axis=0))])
    Aad = bandpower_from_psd(f, psd, adaptive_bands(f0))
    return {
        "zsubj": zsubj(A), "mean": A.mean(axis=0).reshape(-1),
        "rel": rel(A), "zrel": zrel(A),
        "ad": np.concatenate([zsubj(Aad), Aad.mean(axis=0).reshape(-1)]),
        "f0": np.array([f0]),
        "A": A,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-feats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    ys = np.array([it["group"] for it in items])
    d = np.load(args.raw_feats)
    assert np.array_equal(d["y"], ys), "raw 特征缓存与被试顺序不一致"
    raw_base = np.concatenate([d["zsubj"], d["mean"]], axis=1)
    print(f"raw feats loaded {raw_base.shape}", flush=True)

    per = []
    for k, it in enumerate(items, 1):
        p = DERIV / it["sid"] / "eeg" / f"{it['sid']}_task-eyesclosed_eeg.set"
        per.append(deriv_feats(p))
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} deriv, {time.time() - t0:.0f}s", flush=True)
    D = {key: np.stack([p[key] for p in per]) for key in per[0] if key != "A"}

    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    sets = {
        "raw base": raw_base,
        "deriv base": np.concatenate([D["zsubj"], D["mean"]], axis=1),
        "deriv zsubj": D["zsubj"],
        "deriv rel": D["rel"],
        "deriv zrel": D["zrel"],
        "deriv adaptive": D["ad"],
        "raw+deriv base": np.concatenate([raw_base, D["zsubj"], D["mean"]], axis=1),
        "raw+deriv adaptive": np.concatenate([raw_base, D["ad"]], axis=1),
    }
    out = {"schema": "adftd_deriv_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only：官方 derivatives 预处理数据源；无 test 评分",
           "protocol": {"fs": FS_TGT, "segment": "1 s", "bands": BANDS,
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "data_deriv_notes": "0.5–45 Hz 带通、A1-A2 重参考、ASR、ICA+ICLabel 去眼/颌伪迹",
                        "transductive": ["zsubj", "zrel", "自适应频带 f0"]},
           "f0_deriv": {"mean": float(D["f0"].mean()), "sd": float(D["f0"].std())},
           "results": {}, "nested": {}, "paid": {}}
    preds = {}
    for name, X in sets.items():
        pred30 = clf().fit(X[tr], ys[tr]).predict(X[te])
        pl = loso_pred(X, ys)
        preds[name] = pl
        out["results"][name] = {"dim": int(X.shape[1]), "7030": metrics(ys[te], pred30),
                                "loso": metrics(ys, pl)}
        print(f"{name:20s} dim {X.shape[1]:3d} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f}", flush=True)

    out["paid"]["vs_raw_base_loso"] = {
        name: paired_ci(ys, pl, preds["raw base"]) for name, pl in preds.items()
        if name != "raw base"}

    cand = ["raw base", "deriv base", "raw+deriv base", "deriv adaptive"]
    pred_n = np.empty(len(ys), dtype=int)
    chosen = []
    for i in range(len(ys)):
        outer = np.arange(len(ys)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for name in cand:
            X = sets[name]
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], ys[idx], groups=idx):
                p[ite] = clf().fit(X[idx][itr], ys[idx][itr]).predict(X[idx][ite])
            sc[name] = float(balanced_accuracy_score(ys[idx], p))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred_n[i] = int(clf().fit(sets[best][outer], ys[outer]).predict(sets[best][i:i + 1])[0])
    from collections import Counter
    out["nested"] = {"loso": metrics(ys, pred_n), "chosen_counts": dict(Counter(chosen)),
                     "paired_vs_raw_base": paired_ci(ys, pred_n, preds["raw base"])}
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4), out["nested"]["chosen_counts"],
          flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "deriv_feats.npz",
                        **{k: v for k, v in D.items()}, y=ys,
                        sid=np.array([it["sid"] for it in items]))
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
