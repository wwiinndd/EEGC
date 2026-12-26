#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""head_bootstrap.py — 臂 T 的患者/被试级 bootstrap 配对检验（不重训）。

读：tokens index（y/split/group）+ 各 plan 的 predictions.jsonl（val 行）+ 手工/冻结的 val 预测。
做：按 group（患者/被试）重抽 2000 次，算各表示的 BA 与配对 Δ 的 95% CI。
用途：先回答「单次 val 的 +x pp 是否可区分」，再决定要不要做 20× 重切。

手工/冻结的 val 预测若未落盘，用 `--ref-npz`（含 X 与 keys）+ `--ref-keys` 现场拟合 logreg。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_val(path: Path):
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val = [r for r in recs if r["split"] == "val"]
    return (np.array([r["row"] for r in val]), np.array([r["y_true"] for r in val]),
            np.array([r["y_pred"] for r in val]),
            np.array([r.get("prob", [0, 0]) for r in val], dtype=float))


def ba(y, p):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--plans", required=True, help="逗号分隔：p01=runs/xx/p01,p02=...")
    ap.add_argument("--ref-npz", default=None, help="手工特征 npz（含 X 键），用于现场拟合对照")
    ap.add_argument("--ref-keys", default=None)
    ap.add_argument("--ref-name", default="handcrafted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261120)
    args = ap.parse_args(argv)

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = np.load(Path(args.tokens) / "index.npz", allow_pickle=True)
    y_all = np.asarray(d["y"]).astype(int); split = np.asarray(d["split"]); group = np.asarray(d["group"])
    va = np.where(split == "val")[0]
    y_va = y_all[va]; g_va = group[va]

    methods = {}
    for spec in args.plans.split(","):
        name, path = spec.split("=", 1)
        rows, y, pred, _ = load_val(Path(path))
        assert np.array_equal(y, y_va), f"{name}: val 标签与 tokens index 不一致"
        methods[name] = pred
    if args.ref_npz:
        ref = np.load(args.ref_npz, allow_pickle=True)
        keys = args.ref_keys.split(",") if args.ref_keys else [k for k in ref.files if k.startswith("X_")]
        Xr = np.concatenate([ref[k] for k in keys], axis=1).astype(float)
        # 行序必须与 tokens index 一致（同一窗索引）
        assert len(Xr) == len(y_all), (len(Xr), len(y_all))
        tr = np.where(split == "train")[0]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000,
                                                              class_weight="balanced")).fit(Xr[tr], y_all[tr])
        methods[args.ref_name] = m.predict(Xr[va])

    names = list(methods)
    base = ba(y_va, methods[names[0]]) if names else float("nan")
    rng = np.random.RandomState(args.seed)
    uniq = np.unique(g_va); idx_by_g = {g: np.where(g_va == g)[0] for g in uniq}
    boots = {n: [] for n in names}; deltas = {n: [] for n in names[1:]}
    for _ in range(args.n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[p] for p in pick])
        for n in names:
            boots[n].append(ba(y_va[idx], methods[n][idx]))
        for n in names[1:]:
            deltas[n].append(ba(y_va[idx], methods[n][idx]) - ba(y_va[idx], methods[names[0]][idx]))
    res = {"schema": "arm_t_bootstrap/v1", "n_val": int(len(y_va)), "n_groups": int(len(uniq)),
           "n_boot": args.n_boot, "base": names[0],
           "methods": {n: {"ba": ba(y_va, methods[n]),
                           "ci95": [float(np.percentile(boots[n], 2.5)), float(np.percentile(boots[n], 97.5))]}
                       for n in names},
           "delta_vs_base": {n: {"delta": float(np.mean(deltas[n])),
                                 "ci95": [float(np.percentile(deltas[n], 2.5)),
                                          float(np.percentile(deltas[n], 97.5))],
                                 "p_win": float(np.mean(np.array(deltas[n]) > 0))} for n in names[1:]}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {"ba": round(v["ba"], 4), "ci": [round(x, 4) for x in v["ci95"]]}
                      for k, v in res["methods"].items()}, ensure_ascii=False))
    for n, v in res["delta_vs_base"].items():
        print(f"  Δ({n} − {names[0]}) = {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p_win={v['p_win']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
