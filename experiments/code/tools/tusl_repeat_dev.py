#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_repeat_dev.py — TUSL 第二轮（dev-only）：患者级重复 CV + 更宽的手工特征 + 3 个分类器。

背景（`notes/tusl-split-2026-11-17.md`）：单次 6:2:2 的 val 只有 8 个患者，
同一配置跨 seed 段级 BA 从 .496 到 .770 → 单次切分不能用来判断"方法好坏"。
本轮把评测换成**患者级分层重复 CV**（StratifiedGroupKFold，5 折 × 5 个固定 seed），
然后在这个更稳的口径上比较「手工特征 + 分类器」的若干组合，看有没有真实提升。

预注册口径（跑前写死）：
  - 数据：复用 `tusl_rf.anns()/edf_segments()`（19 导 / 10 s / 256 Hz 原生，299 段 / 38 患者）；
  - CV：`StratifiedGroupKFold(5, shuffle=True, random_state=seed)`，分组成员=患者，
    分层键=患者主导类（与 TUSL-1 的切分一致的口径）；seed ∈ {0..4}；
  - 指标：**段级 BA**（主）；折内 BA 的均值 → 再对 5 个 seed 取 mean±sd；另报 Kappa/wF1/逐类 recall；
  - 选择：只看 CV（即只用 train+val 患者，**不碰 test**）；报告全部配置，不只报最好的；
  - 特征块（同一 10 s 窗）：
      bp95   : 5 频带 log10 power（95 维，基线）
      ext    : bp95 + 6 频带（多 45–95 Hz gamma-high）→ 114 维
      asym   : 8 对左右 |L−R| × 5 带（40 维）
      hjs    : Hjorth activity/mobility/complexity + line length + zero-crossing + kurtosis（6×19=114）
      slope  : 每导 log-log 谱斜率（1×19）+ 6 带 rel（114）
      combo  : bp95 + asym + hjs（95+40+114=249）
  - 分类器：logreg(C=1, balanced) / LDA(lsqr, shrinkage) / SVM-RBF(C=3, gamma=scale, balanced)；
    全部 StandardScaler(仅 train 折 fit)。
  - 稳定性判据：某配置算「提升」当且仅当 (a) 5-seed 均值比 bp95+logreg 基线高，
    且 (b) 5 个 seed 里至少 4 个同向（配对差值 > 0）。
用法：`.venv/bin/python tools/tusl_repeat_dev.py --out runs/<rid>/tusl_repeat.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import BANDS, CH, FS, PAIRS, anns, edf_segments  # noqa: E402

CLASSES = ["bckg", "slow", "seiz"]
BANDS_EXT = BANDS + [(45.0, 95.0)]
SEEDS = [0, 1, 2, 3, 4]


def bandpow(X: np.ndarray, bands) -> np.ndarray:
    """(n,ch,t) → (n,len(bands),ch) log10 bandpower。"""
    f, p = welch(X, fs=FS, nperseg=512, noverlap=256, axis=-1)
    out = np.empty((len(X), len(bands), X.shape[1]), dtype=np.float32)
    for b, (lo, hi) in enumerate(bands):
        out[:, b] = np.log10(p[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return out


def hjs_block(X: np.ndarray) -> np.ndarray:
    """Hjorth activity/mobility/complexity + line length + ZCR + kurtosis，逐导。"""
    d1 = np.diff(X, axis=-1)
    act = np.var(X, axis=-1)
    mob = np.sqrt(np.var(d1, axis=-1) / (act + 1e-20))
    d2 = np.diff(d1, axis=-1)
    mob2 = np.sqrt(np.var(d2, axis=-1) / (np.var(d1, axis=-1) + 1e-20))
    comp = mob2 / (mob + 1e-20)
    ll = np.abs(d1).mean(axis=-1)
    zcr = (np.abs(np.diff(np.sign(X), axis=-1)) > 0).mean(axis=-1)
    kurt = kurtosis(X, axis=-1)
    return np.concatenate([act, mob, comp, ll, zcr, kurt], axis=1).astype(np.float32)


def make_banks(X: np.ndarray) -> dict[str, np.ndarray]:
    F = bandpow(X, BANDS)              # (n,5,19)
    Fx = bandpow(X, BANDS_EXT)         # (n,6,19)
    n = len(X)
    rel = F - F.mean(axis=1, keepdims=True)
    left = [l for l, _ in PAIRS]
    right = [r for _, r in PAIRS]
    asym = np.abs(F[:, :, left] - F[:, :, right]).reshape(n, -1)          # 40
    hjs = hjs_block(X)                                                    # 114
    # log-log 谱斜率（每导，用 6 带中心频率）
    centers = np.array([2.5, 6.0, 10.5, 21.5, 37.5, 62.5])
    lf = np.log10(centers)
    lg = Fx.transpose(0, 2, 1)                                            # (n,19,6)
    lfc = lf - lf.mean()
    slope = ((lg - lg.mean(axis=-1, keepdims=True)) * lfc).sum(axis=-1) / (lfc ** 2).sum()  # (n,19)
    banks = {
        "bp95": F.reshape(n, -1),
        "ext": Fx.reshape(n, -1),
        "rel": rel.reshape(n, -1),
        "asym": asym,
        "hjs": hjs,
        "slope": np.concatenate([slope, rel.reshape(n, -1)], axis=1),
        "combo": np.concatenate([F.reshape(n, -1), asym, hjs], axis=1),
        "combo_ext": np.concatenate([Fx.reshape(n, -1), asym, hjs], axis=1),
    }
    return banks


def clf(kind: str):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale",
                                                   class_weight="balanced", probability=False))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def eval_cv(B: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str) -> dict:
    """5 个 seed × 5 折；返回每 seed 的 BA 与逐类 recall。"""
    per_seed, per_seed_kappa = [], []
    recalls = []
    for seed in SEEDS:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=int)
        for tr, te in sgk.split(B, y, groups):
            m = clf(kind).fit(B[tr], y[tr])
            pred[te] = m.predict(B[te])
        per_seed.append(float(balanced_accuracy_score(y, pred)))
        per_seed_kappa.append(float(cohen_kappa_score(y, pred)))
        recalls.append(recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0))
    return {"ba_seeds": per_seed, "ba_mean": float(np.mean(per_seed)),
            "ba_sd": float(np.std(per_seed, ddof=1)),
            "kappa_seeds": per_seed_kappa, "kappa_mean": float(np.mean(per_seed_kappa)),
            "recall_mean": {CLASSES[k]: float(np.mean([r[k] for r in recalls]))
                            for k in range(3)}}


def patient_vote_cv(B: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str,
                    pat: np.ndarray) -> dict:
    """患者级 vote（患者内段概率/票均值 → argmax，标签=主导类）在同一 CV 上。"""
    from collections import Counter
    plab = {}
    for p in np.sort(np.unique(pat)):
        plab[p] = int(np.bincount(y[pat == p], minlength=3).argmax())
    per_seed = []
    for seed in SEEDS:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred_pat = {}
        for tr, te in sgk.split(B, y, groups):
            m = clf(kind).fit(B[tr], y[tr])
            pr = m.predict(B[te])
            for p in np.unique(pat[te]):
                rows = te[pat[te] == p]
                pred_pat[p] = int(Counter(pr[pat[te] == p].tolist()).most_common(1)[0][0])
        yt = np.array([plab[p] for p in pred_pat])
        yp = np.array([pred_pat[p] for p in pred_pat])
        per_seed.append(float(balanced_accuracy_score(yt, yp)))
    return {"ba_seeds": per_seed, "ba_mean": float(np.mean(per_seed)),
            "ba_sd": float(np.std(per_seed, ddof=1)), "n_patients": len(plab)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, pat = edf_segments(anns())
    print(f"segments {len(y)} patients {len(np.unique(pat))}", flush=True)
    banks = make_banks(X)
    print("banks " + ", ".join(f"{k}{v.shape}" for k, v in banks.items()), flush=True)

    out = {
        "schema": "tusl_repeat_dev/v1",
        "scope": "TUSL 3 类 dev-only；患者级 StratifiedGroupKFold 5 折 × 5 seed；test 完全不参与",
        "protocol": {"cv": "StratifiedGroupKFold(5, shuffle, seed)",
                     "seeds": SEEDS, "metric": "段级 BA（主）/ 患者级 vote（次）",
                     "selection": "只看 CV；报告全部配置",
                     "stability_rule": "5-seed 均值高于基线且 ≥4/5 seed 同向"},
        "data": {"segments": int(len(y)), "patients": int(len(np.unique(pat))),
                 "bands": BANDS, "channels": CH},
        "results": {},
    }
    configs = []
    for bank in banks:
        for kind in ("logreg", "lda", "svm"):
            configs.append((bank, kind))
    for bank, kind in configs:
        r = eval_cv(banks[bank], y, pat, kind)
        out["results"][f"{bank}_{kind}"] = r
        print(f"{bank:10s} {kind:7s} BA {r['ba_mean']:.4f} ± {r['ba_sd']:.4f}",
              flush=True)
    # 患者级 vote 只对最好的 3 个段级配置做
    ranked = sorted(out["results"].items(), key=lambda kv: -kv[1]["ba_mean"])
    out["patient_vote"] = {}
    for name, _ in ranked[:3]:
        bank, kind = name.rsplit("_", 1)
        r = patient_vote_cv(banks[bank], y, pat, kind, pat)
        out["patient_vote"][name] = r
        print(f"patient vote {name} BA {r['ba_mean']:.4f} ± {r['ba_sd']:.4f}", flush=True)

    base = out["results"]["bp95_logreg"]
    diffs = {}
    for name, r in out["results"].items():
        d = [a - b for a, b in zip(r["ba_seeds"], base["ba_seeds"])]
        diffs[name] = {"delta_mean": float(np.mean(d)),
                       "n_seeds_positive": int(sum(1 for v in d if v > 0)),
                       "per_seed": [float(v) for v in d]}
    out["vs_bp95_logreg"] = diffs
    best = max(out["results"].items(), key=lambda kv: kv[1]["ba_mean"])
    db = diffs[best[0]]
    out["best"] = {"config": best[0], "ba_mean": best[1]["ba_mean"],
                   "ba_sd": best[1]["ba_sd"], "delta_vs_baseline": db["delta_mean"],
                   "n_seeds_positive": db["n_seeds_positive"],
                   "improved": bool(db["delta_mean"] > 0 and db["n_seeds_positive"] >= 4)}
    out["baseline"] = {"config": "bp95_logreg", **base}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("baseline", out["baseline"]["ba_mean"], "best", out["best"], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
