#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deploy_clips.py — 导出「方案已定稿，直接处理新数据」的演示样例。

只读 `runs/exp004-basic-f-ref-20261103-043244/` 的 predictions.jsonl 与
`data/subsets/smoke-bnci2014-004-s3.json` 指向的 X.npy；不改任何 run/数据。
每条样例 = 一段真实试次（3 导联 × 4.5 s）+ 该折冻结方案下的真实预测与置信度。

输出：docs/analagent/mockups/clips/deploy.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/exp004-basic-f-ref-20261103-043244"
OUT = ROOT / "docs/analagent/mockups/clips/deploy.json"

ZH = {"left_hand": "左手", "right_hand": "右手"}
FAM = {"bandpower": "频带能量", "covariance": "协方差", "csp": "空间滤波"}
CLF = {"lda": "线性判别", "logreg": "逻辑回归"}


def decimate(x: np.ndarray, n: int = 220) -> list:
    x = np.asarray(x, dtype=np.float32)
    c, t = x.shape
    if t <= n:
        return [[round(float(v), 3) for v in row] for row in x]
    edges = np.linspace(0, t, n + 1).astype(int)
    out = np.empty((c, n), dtype=np.float32)
    for i in range(n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        seg = x[:, a:b]
        out[:, i] = seg[np.arange(c), np.abs(seg).argmax(axis=1)]
    scale = float(np.percentile(np.abs(out), 98)) + 1e-9
    return [[round(float(v / scale), 3) for v in row] for row in out]


def main() -> int:
    m = json.loads((ROOT / "data/subsets/smoke-bnci2014-004-s3.json").read_text(encoding="utf-8"))
    X = np.load(m["source"]["x"]["path"], mmap_mode="r")
    labels = np.load(m["source"]["labels"]["path"])

    preds = [json.loads(l) for l in (RUN / "pipeline/predictions.jsonl").read_text().splitlines() if l.strip()]
    metrics = json.loads((RUN / "pipeline/metrics.json").read_text(encoding="utf-8"))
    plans = {f["fold"]: f for f in metrics["selected_plans"]}

    # 分层挑：稳妥正确 / 低置信正确 / 判错
    buckets = {"safe": [], "unsure": [], "wrong": []}
    for p in preds:
        ok = p["y_true"] == p["y_pred"]
        c = float(p["confidence"])
        if ok and c >= 0.70:
            buckets["safe"].append(p)
        elif ok and 0.52 <= c < 0.65:
            buckets["unsure"].append(p)
        elif (not ok) and c >= 0.55:
            buckets["wrong"].append(p)

    rng = np.random.default_rng(20261128)
    picks = []
    picks += [buckets["safe"][i] for i in rng.choice(len(buckets["safe"]), 2, replace=False)]
    picks += [buckets["unsure"][i] for i in rng.choice(len(buckets["unsure"]), 2, replace=False)]
    picks += [buckets["wrong"][i] for i in rng.choice(len(buckets["wrong"]), 2, replace=False)]
    picks.sort(key=lambda p: (not (p["y_true"] == p["y_pred"]), -float(p["confidence"])))

    rows = []
    for k, p in enumerate(picks):
        row = int(p["trial_id"].split(":")[1])
        seg = np.asarray(X[row], dtype=np.float32)          # (3, 1126) @250 Hz
        f = int(p["fold"])
        sp = plans[f]["selected_plan"]
        rows.append({
            "i": k,
            "trial_id": p["trial_id"],
            "subject": p["subject_id"],
            "session": p["session"],
            "fold": f,
            "train_subjects": plans[f]["train_subjects"],
            "plan": {"band": sp["band"], "family": sp["family"], "clf": sp["classifier"],
                     "band_zh": "mu 频带（7–12 Hz）" if sp["band"] == "mu" else sp["band"],
                     "family_zh": FAM.get(sp["family"], sp["family"]),
                     "clf_zh": CLF.get(sp["classifier"], sp["classifier"])},
            "inner_ba": plans[f]["inner_ba"],
            "y_true": ZH[p["y_true"]],
            "y_pred": ZH[p["y_pred"]],
            "correct": p["y_true"] == p["y_pred"],
            "conf": round(float(p["confidence"]), 3),
            "sfreq": 250,
            "dur": round(seg.shape[1] / 250, 2),
            "channels": ["C3", "Cz", "C4"],
            "traces": decimate(seg),
        })

    doc = {
        "schema": "deploy_demo/v1",
        "run": "exp004-basic-f-ref-20261103-043244",
        "dataset": {"id": "ds-bnci2014-004", "task": "左手 / 右手运动想象",
                    "n_trials": 1200, "subjects": ["sub-01", "sub-02", "sub-03"]},
        "samples": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"{r['trial_id']:>12} fold{r['fold']} 预测={r['y_pred']} 标注={r['y_true']} "
              f"置信={r['conf']:.3f} {'✓' if r['correct'] else '✗'}")
    print("wrote", OUT, len(OUT.read_bytes()) // 1024, "KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
