#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""diagnose_r.py — 臂 R 的最小偏置诊断（只读，不改规则/阈值）。"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["left_hand", "right_hand"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quantiles(vals):
    vals = sorted(vals)
    if not vals:
        return None
    def q(p):
        k = (len(vals) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)
    return {"n": len(vals), "mean": statistics.fmean(vals), "median": statistics.median(vals),
            "p10": q(0.10), "p25": q(0.25), "p75": q(0.75), "p90": q(0.90)}


def ba(rows, threshold=0.0):
    d = [r for r in rows if abs(r["rule_margin"]) >= threshold]
    if not d:
        return None, 0.0
    recalls = []
    for c in CLASSES:
        rc = [r for r in d if r["y_true"] == c]
        if not rc:
            continue
        correct = sum(1 for r in rc if r["y_pred"] == c)
        recalls.append(correct / len(rc))
    return (sum(recalls) / len(recalls) if recalls else None), len(d) / len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {
        "schema": "r_diagnosis/v1",
        "predictions": str(Path(args.predictions)),
        "rules": str(Path(args.rules)),
        "rules_sha256": sha256_file(Path(args.rules)),
        "n": len(rows),
        "by_class": {},
        "by_subject": {},
        "thresholds": {},
        "sign": {},
    }
    for c in CLASSES:
        vals = [r["rule_margin"] for r in rows if r["y_true"] == c]
        out["by_class"][c] = {"margin": quantiles(vals), "n": len(vals)}
    out["sign"] = {
        "left_margin_positive": sum(1 for r in rows if r["y_true"] == "left_hand" and r["rule_margin"] > 0),
        "left_n": sum(1 for r in rows if r["y_true"] == "left_hand"),
        "right_margin_negative": sum(1 for r in rows if r["y_true"] == "right_hand" and r["rule_margin"] < 0),
        "right_n": sum(1 for r in rows if r["y_true"] == "right_hand"),
    }
    for subj in sorted({r["subject_id"] for r in rows}):
        rsub = [r for r in rows if r["subject_id"] == subj]
        out["by_subject"][subj] = {
            "n": len(rsub),
            "pred": dict(Counter(r["y_pred"] for r in rsub if r["y_pred"])),
            "decided": sum(1 for r in rsub if r["decided"]),
            "ba": ba(rsub)[0],
            "left_margin_positive": sum(1 for r in rsub if r["y_true"] == "left_hand" and r["rule_margin"] > 0),
            "left_n": sum(1 for r in rsub if r["y_true"] == "left_hand"),
        }
    for t in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
        b, cov = ba(rows, t)
        out["thresholds"][str(t)] = {"balanced_accuracy": b, "coverage": cov,
                                     "n_decided": sum(1 for r in rows if abs(r["rule_margin"]) >= t)}
    for path, obj in ((args.out_json, out),):
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = ["# 臂 R 偏置诊断", "", f"- predictions: `{args.predictions}`", f"- rules_sha256: `{out['rules_sha256'][:16]}…`", ""]
    md += ["## margin by true class", "| class | n | mean | median | p10 | p90 |", "|---|---:|---:|---:|---:|---:|"]
    for c in CLASSES:
        q = out["by_class"][c]["margin"]
        md.append(f"| {c} | {q['n']} | {q['mean']:.4f} | {q['median']:.4f} | {q['p10']:.4f} | {q['p90']:.4f} |")
    md += ["", "## sign", f"left margin>0: {out['sign']['left_margin_positive']}/{out['sign']['left_n']}", f"right margin<0: {out['sign']['right_margin_negative']}/{out['sign']['right_n']}", ""]
    md += ["## threshold sensitivity", "| threshold | n_decided | coverage | BA |", "|---:|---:|---:|---:|"]
    for t, v in out["thresholds"].items():
        md.append(f"| {t} | {v['n_decided']} | {v['coverage']:.4f} | {v['balanced_accuracy']} |")
    md += ["", "## per subject", "| subject | n | decided | BA | left margin>0 |", "|---|---:|---:|---:|---:|"]
    for s, v in out["by_subject"].items():
        md.append(f"| {s} | {v['n']} | {v['decided']} | {v['ba']} | {v['left_margin_positive']}/{v['left_n']} |")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
