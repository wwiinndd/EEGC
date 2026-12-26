#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_adv_dev.py — ADFTD 第十二轮：复杂性/熵 + 连通性/图度量 + 细粒度频带候选（dev-only）。

动机（文献线索）：
  - AD/FTD 的经典 EEG 标志不只是频带功率，还有**信号复杂性下降**（排列熵、Higuchi 维数）与
    **功能连通性改变**（PLI/wPLI、图度量）；Latifoğlu 2025 用 cross-permutation entropy（AD/FTD 3 类），
    综述强调 AD 的 α 连通性下降、FTD 的额颞功率比改变。
  - 我们此前只试过频带功率及其派生（比值/区域/梯度/熵/相干），**未试过复杂性度量、PLI 图度量、
    频带相关矩阵切空间**。

本轮新增（全部被试级、无标签、可复现）：
  1. complexity：PE(m=3)、PE(m=5)、Higuchi FD，逐导 → 3×19；
  2. cross-PE：5 区平均信号两两联合排列熵（10 对）；
  3. 连通性：4 个频带的 PLI（19×19）→ 图度量（平均强度/加权聚类/全局效率），共 12 维；
  4. α 频带相关矩阵的 log-Euclidean 切空间（190 维，转导无关、仅用自身信号）；
  5. HGB（HistGradientBoosting）在 base⊕ratio 上的非线性对照。
口径：1 s/256 Hz 段特征与 zsubj⊕mean 保持不变；70/30 + LOSO(88) + 嵌套 LOSO（外层留一、
内层 5 折按被试选候选）。**test 不参与**。
用法：`.venv/bin/python tools/adftd_adv_dev.py --out runs/<rid>/adftd_adv.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import factorial
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.sparse.csgraph import shortest_path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, bandpower, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

REGIONS = {
    "frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "central": ["C3", "C4", "Cz"],
    "parietal": ["P3", "P4", "Pz"],
    "occipital": ["O1", "O2"],
    "temporal": ["T3", "T4", "T5", "T6"],
}
RPAIRS = [(i, j) for i in range(len(REGIONS)) for j in range(i + 1, len(REGIONS))]
FS_DS = 64.0
FS_PLI = 128.0


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def pe(x: np.ndarray, m: int = 3, delay: int = 1) -> float:
    """归一化排列熵（0–1）。"""
    n = len(x) - (m - 1) * delay
    idx = np.arange(n)[:, None] + np.arange(m)[None, :] * delay
    emb = x[idx]
    order = np.argsort(emb, axis=1)
    base = m
    code = np.zeros(n, dtype=np.int64)
    for k in range(m):
        code = code * base + order[:, k]
    counts = np.bincount(code, minlength=base ** m)
    p = counts[counts > 0] / n
    h = -(p * np.log(p)).sum() / np.log(factorial(m))
    return float(h)


def higuchi_fd(x: np.ndarray, kmax: int = 8) -> float:
    """Higuchi 分形维数（k=1..kmax 的 log L(k) ~ -D log k 斜率）。"""
    n = len(x)
    L = []
    ks = np.arange(1, kmax + 1)
    for k in ks:
        Lk = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 3:
                continue
            seg = x[idx]
            length = np.abs(np.diff(seg)).sum() * (n - 1) / ((len(seg) - 1) * k)
            Lk.append(length)
        L.append(np.mean(Lk) if Lk else np.nan)
    L = np.asarray(L)
    ok = np.isfinite(L) & (L > 0)
    if ok.sum() < 3:
        return float("nan")
    slope = np.polyfit(np.log(1.0 / ks[ok]), np.log(L[ok]), 1)[0]
    return float(slope)


def bandpass(data: np.ndarray, lo: float, hi: float, fs: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def pli_graph(data: np.ndarray, fs: float) -> np.ndarray:
    """4 个频带的 PLI 图度量：每带 3 维（强度/聚类/全局效率）。data (ch,T)。"""
    out = []
    for lo, hi in BANDS[:4]:
        ph = np.angle(hilbert(bandpass(data, lo, hi, fs), axis=-1)).astype(np.float64)
        n = ph.shape[1]
        acc = np.zeros((len(CH), len(CH)))
        step = 8192
        for s in range(0, n, step):
            p = ph[:, s:s + step]
            d = p[:, None, :] - p[None, :, :]           # (ch,ch,t)
            acc += np.sign(np.sin(d)).sum(axis=2)
        P = np.abs(acc / n)
        np.fill_diagonal(P, 0.0)
        strength = float(P.sum(axis=1).mean())
        # 加权聚类（Onnela）
        w = P
        k = (w > 0).sum(axis=1)
        clus = 0.0
        for i in range(len(CH)):
            if k[i] < 2:
                continue
            acc_c = 0.0
            for j in range(len(CH)):
                for l in range(len(CH)):
                    if j != i and l != i and j != l:
                        acc_c += (w[i, j] * w[i, l] * w[j, l]) ** (1.0 / 3.0)
            clus += acc_c / (k[i] * (k[i] - 1))
        clus /= len(CH)
        # 全局效率（距离 = 1/w）
        W = P.copy()
        D = np.where(W > 0, 1.0 / np.maximum(W, 1e-9), 0.0)
        sp = shortest_path(D, directed=False, unweighted=False)
        sp = np.where(np.isfinite(sp) & (sp > 0), sp, 0.0)
        eff = 0.0
        cnt = 0
        for i in range(len(CH)):
            for j in range(i + 1, len(CH)):
                if sp[i, j] > 0:
                    eff += 1.0 / sp[i, j]
                cnt += 1
        eff = eff / max(cnt, 1)
        out.extend([strength, clus, eff])
    return np.asarray(out, dtype=np.float64)


def corr_tangent_alpha(data: np.ndarray, fs: float) -> np.ndarray:
    """α 频带相关矩阵的 log-Euclidean 切空间（上三角 190 维）。"""
    x = bandpass(data, *BANDS[2], fs)
    C = np.corrcoef(x)
    C = (C + C.T) / 2 + 1e-6 * np.eye(len(CH))
    w, v = np.linalg.eigh(C)
    L = (v * np.log(np.clip(w, 1e-12, None))[None, :]) @ v.T
    iu = np.triu_indices(len(CH))
    return L[iu]


def subj_features(path: Path) -> dict[str, np.ndarray]:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)          # (19,T) @256
    raw.close()

    seg_len = int(FS_TGT)
    n1 = data.shape[1] // seg_len
    X1 = data[:, :n1 * seg_len].reshape(len(CH), n1, seg_len).transpose(1, 0, 2)
    A = bandpower(X1, 256).astype(np.float64)          # (n,5,19)，与 adftd_1s_dev 同口径
    z = ((A - A.mean(axis=(0, 2), keepdims=True))
         / (A.std(axis=(0, 2), keepdims=True) + 1e-9)).mean(axis=0).reshape(-1)
    mean = A.mean(axis=0).reshape(-1)

    # 降采样到 64 Hz 做复杂性
    ds = data[:, ::4]
    comp = []
    for ch in range(len(CH)):
        x = ds[ch] - ds[ch].mean()
        comp.append([pe(x, 3), pe(x, 5), higuchi_fd(x, 8)])
    comp = np.asarray(comp, dtype=np.float64)          # (19,3)
    complexity = np.concatenate([comp[:, 0], comp[:, 1], comp[:, 2]])

    # 区域平均信号 → cross-PE（10 对）
    regions = np.stack([ds[[CH.index(c) for c in cols]].mean(axis=0)
                        for cols in REGIONS.values()])  # (5, T_ds)
    codes = []
    for r in regions:
        x = r - r.mean()
        m = 3
        n = len(x) - 2
        emb = np.stack([x[:n], x[1:1 + n], x[2:2 + n]], axis=1)
        order = np.argsort(emb, axis=1)
        codes.append(order[:, 0] * 9 + order[:, 1] * 3 + order[:, 2])
    codes = np.stack(codes)
    cpe = []
    for i, j in RPAIRS:
        joint = codes[i] * 27 + codes[j]
        cnt = np.bincount(joint, minlength=729)
        p = cnt[cnt > 0] / cnt.sum()
        cpe.append(float(-(p * np.log(p)).sum() / np.log(729)))
    cpe = np.asarray(cpe)

    # PLI 图度量（128 Hz）
    d128 = data[:, ::2]
    graph = pli_graph(d128, FS_PLI)

    # α 相关矩阵切空间
    tan_alpha = corr_tangent_alpha(d128, FS_PLI)

    return {"base": np.concatenate([z, mean]), "zsubj": z, "mean": mean,
            "complexity": complexity, "cpe": cpe, "graph": graph, "tan_alpha": tan_alpha}


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def loso_pred(X, y, mk=clf):
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(mk().fit(X[m], y[m]).predict(X[i:i + 1])[0])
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


CAND = [
    ("base", ("base",)),
    ("base+comp", ("base", "complexity")),
    ("base+cpe", ("base", "cpe")),
    ("base+graph", ("base", "graph")),
    ("base+comp+cpe+graph", ("base", "complexity", "cpe", "graph")),
    ("base+tan_alpha", ("base", "tan_alpha")),
    ("tan_alpha", ("tan_alpha",)),
    ("graph", ("graph",)),
    ("comp", ("complexity",)),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只抽前 N 个被试做冒烟")
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    if args.limit:
        items = items[: args.limit]
    y = np.array([it["group"] for it in items])
    print(f"subjects {len(items)}", flush=True)
    per = []
    for k, it in enumerate(items, 1):
        per.append(subj_features(it["path"]))
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    parts = {key: np.stack([p[key] for p in per]) for key in per[0]}
    print("dims " + ", ".join(f"{k}{v.shape}" for k, v in parts.items()), flush=True)
    if args.limit:
        return 0
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_adv_dev/v1",
           "scope": "ADFTD 3 类 dev-only：复杂性/熵 + PLI 图度量 + α 切空间；无 test 评分",
           "protocol": {"segment": "1 s / 256 Hz（base）；复杂性在 64 Hz、PLI 在 128 Hz（降采样）",
                        "features": {"complexity": "PE3/PE5/HiguchiFD 逐导（57）",
                                     "cpe": "5 区 10 对 cross-PE(3)（10）",
                                     "graph": "4 频带 PLI 的强度/聚类/效率（12）",
                                     "tan_alpha": "α 相关矩阵 log-Euclidean 切空间（190）"},
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "nested": "外层 LOSO；内层 StratifiedGroupKFold(5, seed=0) 选候选",
                        "transductive": []},
           "results": {}, "paid": {}, "nested": {}}
    loso_preds = {}
    for name, keys in CAND:
        X = np.concatenate([parts[k] for k in keys], axis=1)
        p30 = clf().fit(X[tr], y[tr]).predict(X[te])
        pl = loso_pred(X, y)
        loso_preds[name] = pl
        out["results"][name] = {"dim": int(X.shape[1]), "7030": metrics(y[te], p30),
                                "loso": metrics(y, pl)}
        print(f"{name:22s} dim {X.shape[1]:4d} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f}", flush=True)
    base = loso_preds["base"]
    out["paid"]["vs_base"] = {n: paired_ci(y, p, base) for n, p in loso_preds.items() if n != "base"}

    # HGB 非线性对照：base⊕ratio
    hgbX = np.concatenate([parts["base"], parts["complexity"], parts["graph"]], axis=1)
    def hgb():
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                              max_iter=300, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0)
    p30 = hgb().fit(hgbX[tr], y[tr]).predict(hgbX[te])
    pl = loso_pred(hgbX, y, mk=hgb)
    out["results"]["hgb(base+comp+graph)"] = {"dim": int(hgbX.shape[1]),
                                              "7030": metrics(y[te], p30),
                                              "loso": metrics(y, pl)}
    print("hgb LOSO", round(out["results"]["hgb(base+comp+graph)"]["loso"]["ba"], 4), flush=True)

    # 嵌套选型
    cand = list(CAND)
    pred_n = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for name, keys in cand:
            X = np.concatenate([parts[k] for k in keys], axis=1)
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = clf().fit(X[idx][itr], y[idx][itr]).predict(X[idx][ite])
            sc[name] = float(balanced_accuracy_score(y[idx], p))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        X = np.concatenate([parts[k] for k in dict(cand)[best]], axis=1)
        pred_n[i] = int(clf().fit(X[outer], y[outer]).predict(X[i:i + 1])[0])
    from collections import Counter
    out["nested"] = {"loso": metrics(y, pred_n), "chosen_counts": dict(Counter(chosen)),
                     "paired_vs_base": paired_ci(y, pred_n, base)}
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4), dict(Counter(chosen)), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "adv_feats.npz", **parts, y=y)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
