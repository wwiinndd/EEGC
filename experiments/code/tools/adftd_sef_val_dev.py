#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_sef_val_dev.py — SEF（谱边缘频率）候选的稳健性复核（dev-only）。

背景：`adftd_ar_dev.py` 发现 base+sef（SEF95 + 中位频率，38 维）LOSO **.6816**（base .6601），
但 70/30 反而 .6311。本脚本补两件事，判断它是真信号还是切分噪声：
  1. **20 次分层随机 70/30**：base vs base+sef 的均值±sd 与胜率；
  2. **LOSO 配对 bootstrap**：Δ 的 95% CI（同一批 88 人）。
**test 不参与**。用法：`.venv/bin/python tools/adftd_sef_val_dev.py --raw-feats <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import subjects  # noqa: E402
from adftd_ar_dev import sef_features  # noqa: E402
from adftd_rf import CH  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-splits", type=int, default=20)
    args = ap.parse_args(argv)
    t0 = time.time()
    F = np.load(args.raw_feats)
    y = F["y"]
    base = np.concatenate([F["zsubj"], F["mean"]], axis=1)
    items = subjects()
    sef = []
    for k, it in enumerate(items, 1):
        import mne
        raw = mne.io.read_raw_eeglab(str(it["path"]), preload=True, verbose="ERROR")
        names = list(raw.ch_names)
        idx = [names.index(c) for c in CH if c in names]
        raw.pick([names[i] for i in idx])
        raw.resample(256, verbose="ERROR")
        d = raw.get_data().astype(np.float64)
        raw.close()
        sef.append(sef_features(d))
        if k % 20 == 0 or k == len(items):
            print(f"  sef {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    SEF = np.stack(sef)
    Xs = np.concatenate([base, SEF], axis=1)

    def loso(X):
        pr = np.empty(len(y), dtype=int)
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
        return pr, balanced_accuracy_score(y, pr)

    pb, bab = loso(base)
    ps, bas = loso(Xs)
    rng = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        d.append(balanced_accuracy_score(y[j], ps[j]) - balanced_accuracy_score(y[j], pb[j]))
    out = {"schema": "adftd_sef_val_dev/v1",
           "scope": "ADFTD 3 类 dev-only：SEF 候选稳健性；无 test 评分",
           "loso": {"base": float(bab), "base+sef": float(bas),
                    "delta": float(bas - bab),
                    "delta_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]},
           "repeated_7030": {}}
    sss = StratifiedShuffleSplit(n_splits=args.n_splits, test_size=0.3, random_state=0)
    rows = []
    for tr, te in sss.split(base, y):
        b = clf().fit(base[tr], y[tr]).predict(base[te])
        s = clf().fit(Xs[tr], y[tr]).predict(Xs[te])
        rows.append([float(balanced_accuracy_score(y[te], b)),
                     float(balanced_accuracy_score(y[te], s))])
    rows = np.asarray(rows)
    out["repeated_7030"] = {
        "base_mean": float(rows[:, 0].mean()), "base_sd": float(rows[:, 0].std(ddof=1)),
        "base+sef_mean": float(rows[:, 1].mean()), "base+sef_sd": float(rows[:, 1].std(ddof=1)),
        "delta_mean": float((rows[:, 1] - rows[:, 0]).mean()),
        "delta_sd": float((rows[:, 1] - rows[:, 0]).std(ddof=1)),
        "wins": int((rows[:, 1] > rows[:, 0]).sum()), "n": len(rows)}
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "sef_feats.npz", base=base, sef=SEF, y=y)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
