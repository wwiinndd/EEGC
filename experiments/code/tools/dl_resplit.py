#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_resplit.py — 表示对比的 20 次分层重切稳健性（预注册 §5 第三条）。

为什么需要它：单次划分的 +1~2 pp 很容易是切分噪声（见
`notes/adftd-adv-2026-11-18.md` 的教训）。本脚本对**同一批数据**做 20 次
「按 group（患者/被试）分层」的 70/30 重切，两种表示走**完全相同**的切分与 C，
报告：各自 BA 的均值/标准差、DL 胜出的次数、配对差的均值/CI。

口径
----
- **窗级任务**（TUEV）：group = 文件前缀（患者）；先做一次分层降采样到 ≤ `--max-windows`
  （默认 30000，控制 40 次拟合的成本），再在子样本上重切。
- **被试级任务**（ADFTD）：group = 被试；每折按类别分层抽 70% 被试。
- 分类器：`StandardScaler + LogisticRegression(C, class_weight='balanced')`，C 取自主探针结果。
- 随机种子：`--seed 20261119`，20 次重切的种子为 `seed + i`（可复现）。

用法
----
    .venv-dl/bin/python tools/dl_resplit.py --features runs/exp259-.../features_dl_tuev.npz \
        --features2 runs/exp143-.../features_biot5s.npz --mode window \
        --group-key file_prefixes --unit-key file_idx --y-key y --C 0.01 \
        --features2-keys X_bp80,X_se16,X_slope16,X_tot16 --out runs/<rid>/resplit_tuev.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _clf(C):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def load_windows(path: Path, keys=None):
    d = np.load(path, allow_pickle=True)
    if keys:
        X = np.concatenate([d[k] for k in keys], axis=1)
    elif "X_emb" in d:
        X = d["X_emb"]
    else:
        X = np.concatenate([d[k] for k in d.files if k.startswith("X_")], axis=1)
    return X.astype(np.float32), d


def group_split(groups, y, frac, seed):
    """按 group 分层抽 train/test：每个 group 取其多数类，按类分层。"""
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    # 每个 group 的主导类（用于分层）
    dom = {}
    for g in uniq:
        vals, cnt = np.unique(y[groups == g], return_counts=True)
        dom[g] = int(vals[np.argmax(cnt)])
    tr_g, te_g = [], []
    for c in np.unique(list(dom.values())):
        gs = np.array([g for g in uniq if dom[g] == c])
        gs = gs[rng.permutation(len(gs))]
        k = max(1, int(round(len(gs) * frac)))
        te_g.extend(gs[:k])
        tr_g.extend(gs[k:])
    te = np.isin(groups, te_g)
    tr = ~te
    return tr, te


def subsample(X, y, groups, n_max, seed):
    if len(y) <= n_max:
        return X, y, groups, np.arange(len(y))
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        k = max(50, int(round(n_max * len(ii) / len(y))))
        idx.append(rng.choice(ii, size=min(k, len(ii)), replace=False))
    idx = np.sort(np.concatenate(idx))
    return X[idx], y[idx], groups[idx], idx


def run_pair(Xa, Xb, y, groups, C, n_rep, frac, seed):
    rows = []
    for i in range(n_rep):
        tr, te = group_split(groups, y, frac, seed + i)
        if not te.any() or not tr.any():
            continue
        ma = _clf(C).fit(Xa[tr], y[tr])
        mb = _clf(C).fit(Xb[tr], y[tr])
        ba_a = balanced_accuracy_score(y[te], ma.predict(Xa[te]))
        ba_b = balanced_accuracy_score(y[te], mb.predict(Xb[te]))
        rows.append({"rep": i, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "ba_a": float(ba_a), "ba_b": float(ba_b),
                     "delta_b_minus_a": float(ba_b - ba_a)})
    d = np.array([r["delta_b_minus_a"] for r in rows])
    return {
        "n_reps": len(rows),
        "a_mean": float(np.mean([r["ba_a"] for r in rows])),
        "a_sd": float(np.std([r["ba_a"] for r in rows])),
        "b_mean": float(np.mean([r["ba_b"] for r in rows])),
        "b_sd": float(np.std([r["ba_b"] for r in rows])),
        "delta_mean": float(d.mean()), "delta_sd": float(d.std()),
        "b_wins": int((d > 0).sum()), "n": len(d),
        "delta_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "per_rep": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="表示 A（DL）")
    ap.add_argument("--features2", required=True, help="表示 B（手工）")
    ap.add_argument("--features2-keys", default=None)
    ap.add_argument("--mode", choices=("window", "subject"), default="window")
    ap.add_argument("--group-key", default="file_prefixes")
    ap.add_argument("--unit-key", default="file_idx")
    ap.add_argument("--y-key", default="y")
    ap.add_argument("--C", type=float, required=True)
    ap.add_argument("--n-rep", type=int, default=20)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--max-windows", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--assume-aligned", action="store_true",
                    help="两份文件已是同一行序（如单文件 npy 派生的特征）；跳过键对齐但校验 y")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()

    Xa, da = load_windows(Path(args.features))
    Xb, db = load_windows(Path(args.features2),
                          args.features2_keys.split(",") if args.features2_keys else None)
    if args.mode == "window":
        if args.assume_aligned:
            ia = ib = np.arange(len(Xa))
            if len(Xa) != len(Xb) or not np.array_equal(np.asarray(da["y"]),
                                                        np.asarray(db["y"])):
                raise SystemExit("--assume-aligned 但长度或 y 不一致")
        else:
            # 对齐：两份文件行顺序可能不同（ProcessPool 完成顺序）；见 tools/dl_align.py
            from tools.dl_align import align_pair
            ia, ib = align_pair(Path(args.features), Path(args.features2))
            Xa, Xb = Xa[ia], Xb[ib]
    else:
        ia = ib = np.arange(len(Xa))
    n_rows = len(Xa)
    da_aligned = {}
    for k in da.files:
        v = np.asarray(da[k])
        da_aligned[k] = v[ia] if (v.ndim == 1 and len(v) == n_rows) else v
    y = da_aligned[args.y_key].astype(int)

    if args.mode == "window":
        assert len(Xa) == len(Xb), (len(Xa), len(Xb), "两种表示的样本数必须一致")
        units = da_aligned[args.unit_key].astype(int)
        gr = np.asarray(da_aligned[args.group_key])
        groups = gr if len(gr) == len(Xa) else gr[units]
        Xa, y, groups, keep = subsample(Xa, y, groups, args.max_windows, args.seed)
        Xb = Xb[keep]
        note = (f"窗级；按 {args.group_key} 分组分层 70/30 重切；子样本 ≤{args.max_windows}")
    else:
        # 被试级：features 是段级（unit=被试序号）或已是被试级矩阵
        if "X_emb" in np.load(Path(args.features), allow_pickle=True):
            units = da_aligned["unit"].astype(int)
            uu = np.unique(units)
            Xa_s, y_s, g_s = [], [], []
            for u in uu:
                Xa_s.append(Xa[units == u].mean(axis=0))
                y_s.append(int(np.bincount(y[units == u]).argmax()))
                g_s.append(str(np.asarray(da_aligned["group"])[units == u][0]))
            Xa, y, groups = np.stack(Xa_s), np.array(y_s), np.array(g_s)
            if len(Xb) == len(uu):
                pass          # features2 已是被试级矩阵，顺序与 subjects() 一致
            else:
                Xb = np.stack([Xb[units == u].mean(axis=0) for u in uu])
        else:
            groups = np.asarray(da_aligned["group"])
            assert len(groups) == len(y)
        note = "被试级；按被试分层 70/30 重切"

    res = run_pair(Xa, Xb, y, groups, args.C, args.n_rep, args.test_frac, args.seed)
    out = {
        "schema": "dl_resplit/v1",
        "note": note,
        "a": {"path": args.features, "label": "DL frozen"},
        "b": {"path": args.features2, "label": "handcrafted",
              "keys": args.features2_keys},
        "C": args.C, "n_rep": args.n_rep, "test_frac": args.test_frac,
        "seed": args.seed,
        "n_units": int(len(np.unique(groups))),
        "n_samples": int(len(y)),
        "result": res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_reps", "a_mean", "b_mean", "delta_mean",
                                          "delta_sd", "b_wins", "delta_ci95")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
