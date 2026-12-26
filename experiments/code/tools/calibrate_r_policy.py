#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""calibrate_r_policy.py — R 的决策策略校准（只用 G-dev，E-test 只评估）。

策略：score = rule_margin + b；score > tau -> right_hand；< -tau -> left_hand；否则弃权。
条件：
  P0 固定（b=0, tau=0.02）
  P1 完整校准（b/tau 在网格内，无额外余量）
  P2 留余量（b 收缩/限幅，tau 有界；内层 CV 增益不足则回退 P0）
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

CLASSES = ["left_hand", "right_hand"]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(rows: list[dict], b: float, tau: float) -> dict:
    decided, correct = [], 0
    pred = Counter()
    for r in rows:
        score = float(r["rule_margin"]) + b
        if abs(score) < tau:
            yp = None
        else:
            yp = "right_hand" if score > 0 else "left_hand"
            pred[yp] += 1
        decided.append((r, yp))
        if yp is not None and yp == r["y_true"]:
            correct += 1
    d = [(r, yp) for r, yp in decided if yp is not None]
    recalls = {}
    for c in CLASSES:
        rc = [(r, yp) for r, yp in d if r["y_true"] == c]
        recalls[c] = (sum(1 for r, yp in rc if yp == c) / len(rc)) if rc else None
    vals = [v for v in recalls.values() if v is not None]
    return {
        "b": b, "tau": tau,
        "n": len(rows), "n_decided": len(d),
        "coverage": len(d) / len(rows) if rows else 0.0,
        "balanced_accuracy": (sum(vals) / len(vals)) if vals else None,
        "accuracy": (correct / len(d)) if d else None,
        "per_class_recall": recalls,
        "pred_distribution": dict(pred),
    }


def inner_cv(rows: list[dict], b: float, tau: float) -> float:
    subjects = sorted({r["subject_id"] for r in rows})
    vals = []
    for s in subjects:
        held = [r for r in rows if r["subject_id"] == s]
        if not held:
            continue
        m = metrics(held, b, tau)["balanced_accuracy"]
        if m is not None:
            vals.append(m)
    return sum(vals) / len(vals) if vals else float("-inf")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dev", required=True)
    ap.add_argument("--e-test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b-min", type=float, default=-0.20)
    ap.add_argument("--b-max", type=float, default=0.20)
    ap.add_argument("--b-step", type=float, default=0.01)
    ap.add_argument("--taus", default="0,0.02,0.05,0.1")
    ap.add_argument("--p2-lambda", type=float, default=0.5)
    ap.add_argument("--p2-b-max", type=float, default=0.10)
    ap.add_argument("--p2-tau-max", type=float, default=0.05)
    args = ap.parse_args(argv)

    g = load(Path(args.g_dev)); e = load(Path(args.e_test))
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    bs = []
    x = args.b_min
    while x <= args.b_max + 1e-9:
        bs.append(round(x, 6)); x += args.b_step

    def search(max_b: float, max_tau: float, lam: float):
        best = None
        for b0 in bs:
            if abs(b0) > max_b + 1e-9:
                continue
            b = b0 * lam
            for tau in taus:
                if tau > max_tau + 1e-9:
                    continue
                cv = inner_cv(g, b, tau)
                mm = metrics(g, b, tau)
                # 约束：coverage >= 0.9，且左右 recall 都不低于 0.35
                if mm["coverage"] < 0.9:
                    continue
                rec = mm["per_class_recall"]
                if any(rec[c] is None or rec[c] < 0.35 for c in CLASSES):
                    continue
                key = (cv, mm["balanced_accuracy"], -abs(b))
                if best is None or key > best[0]:
                    best = (key, b0, b, tau, cv, mm)
        return best

    p0 = {"name": "P0", "b": 0.0, "tau": 0.02, "lambda": 0.0}
    p1 = search(max_b=1.0, max_tau=10.0, lam=1.0)
    p2 = search(max_b=args.p2_b_max, max_tau=args.p2_tau_max, lam=args.p2_lambda)
    # P2 fallback：若内层 CV 不优于 P0 的 CV + delta，则回退 P0
    delta = 0.005
    p0_cv = inner_cv(g, 0.0, 0.02)
    fallback = False
    if p2 is None or p2[4] < p0_cv + delta:
        p2 = (("fallback", p0_cv, 0.0), 0.0, 0.0, 0.02, p0_cv, metrics(g, 0.0, 0.02))
        fallback = True

    conditions = {}
    for name, policy in [("P0", p0), ("P1", None), ("P2", None)]:
        if name == "P0":
            b, tau, lam = p0["b"], p0["tau"], 0.0
        elif name == "P1":
            if p1 is None:
                raise SystemExit("P1 search failed")
            b, tau, lam = p1[2], p1[3], 1.0
        else:
            b, tau, lam = p2[2], p2[3], args.p2_lambda
        conditions[name] = {
            "policy": {"b": b, "tau": tau, "lambda": lam},
            "g_dev": metrics(g, b, tau),
            "e_test": metrics(e, b, tau),
            "inner_cv_ba": inner_cv(g, b, tau),
            "fallback": fallback if name == "P2" else False,
        }
    out = {
        "schema": "r_policy/v1",
        "g_dev": args.g_dev, "e_test": args.e_test,
        "n_g_dev": len(g), "n_e_test": len(e),
        "p0_inner_cv_ba": p0_cv,
        "conditions": conditions,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "policy.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# R policy calibration", "", "| condition | b | tau | lambda | G-dev BA | E-test BA | E-test coverage | E-test left/right recall |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, c in conditions.items():
        p = c["policy"]; gt = c["g_dev"]; et = c["e_test"]; r = et["per_class_recall"]
        lines.append(f"| {name} | {p['b']:.3f} | {p['tau']:.3f} | {p['lambda']:.2f} | {gt['balanced_accuracy']:.4f} | {et['balanced_accuracy']:.4f} | {et['coverage']:.4f} | {r['left_hand']:.3f}/{r['right_hand']:.3f} |")
    (Path(args.out) / "policy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}/policy.json and policy.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
