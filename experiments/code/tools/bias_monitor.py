#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bias_monitor.py — 只读的类别/决策偏置监测。

输入 predictions.jsonl；输出 bias_flags.json + bias_report.md。
不改模型、不改预测、不调阈值。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(rows: list[dict], labels: list[str]) -> dict:
    n = len(rows)
    decided = [r for r in rows if r.get("decided") and r.get("y_pred") in labels]
    pred = Counter(r["y_pred"] for r in decided)
    per_class = {}
    for c in labels:
        support = [r for r in rows if r["y_true"] == c]
        hit = [r for r in support if r.get("decided") and r.get("y_pred") == c]
        dec = [r for r in support if r.get("decided")]
        per_class[c] = {
            "n": len(support), "n_decided": len(dec),
            "recall_decided": (len(hit) / len(dec)) if dec else None,
            "recall_itt": (len(hit) / len(support)) if support else None,
            "predicted": pred.get(c, 0),
        }
    recalls = [v["recall_decided"] for v in per_class.values() if v["recall_decided"] is not None]
    recalls_itt = [v["recall_itt"] for v in per_class.values() if v["recall_itt"] is not None]
    ba = sum(recalls) / len(recalls) if recalls else None
    ba_itt = sum(recalls_itt) / len(recalls_itt) if recalls_itt else None
    gap = (max(recalls) - min(recalls)) if len(recalls) >= 2 else None
    max_pred_rate = (max(pred.values()) / len(decided)) if decided else None
    conf = [r.get("confidence") for r in rows if isinstance(r.get("confidence"), (int, float))]
    cw = [r for r in decided if isinstance(r.get("confidence"), (int, float)) and r["confidence"] >= 0.7 and r["y_pred"] != r["y_true"]]
    return {
        "n": n, "n_decided": len(decided), "coverage": len(decided) / n if n else 0.0,
        "balanced_accuracy_decided": ba, "balanced_accuracy_itt": ba_itt,
        "recall_gap": gap, "max_predicted_rate": max_pred_rate,
        "per_class": per_class, "pred_distribution": dict(pred),
        "confidence_mean": (sum(conf) / len(conf)) if conf else None,
        "confidently_wrong_rate": (len(cw) / len(decided)) if decided else None,
    }


def flags(m: dict, by_subject: dict) -> list[dict]:
    out = []
    if m["recall_gap"] is not None and m["recall_gap"] > 0.20:
        out.append({"code": "class_recall_gap", "severity": "high" if m["recall_gap"] > 0.40 else "medium",
                    "detail": f"recall_gap={m['recall_gap']:.3f} (>0.20)"})
    if m["max_predicted_rate"] is not None and m["max_predicted_rate"] > 0.65:
        out.append({"code": "majority_prediction", "severity": "high" if m["max_predicted_rate"] > 0.80 else "medium",
                    "detail": f"max_predicted_rate={m['max_predicted_rate']:.3f} (>0.65)"})
    if m["coverage"] < 0.90:
        out.append({"code": "low_coverage", "severity": "medium", "detail": f"coverage={m['coverage']:.3f} (<0.90)"})
    sub_gaps = [(s, v["recall_gap"]) for s, v in by_subject.items() if v.get("recall_gap") is not None]
    if sub_gaps:
        worst = max(sub_gaps, key=lambda x: x[1])
        if worst[1] > 0.25:
            out.append({"code": "subject_recall_gap", "severity": "medium",
                        "detail": f"{worst[0]} recall_gap={worst[1]:.3f} (>0.25)"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--labels", required=True, help="comma-separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    rows = load(Path(args.predictions))
    m = metrics(rows, labels)
    by_subject = {}
    for s in sorted({r.get("subject_id", "?") for r in rows}):
        by_subject[s] = metrics([r for r in rows if r.get("subject_id", "?") == s], labels)
    f = flags(m, by_subject)
    out = {
        "schema": "bias_monitor/v1",
        "name": args.name or Path(args.predictions).parent.name,
        "predictions": str(Path(args.predictions)),
        "labels": labels,
        "overall": m,
        "by_subject": by_subject,
        "flags": f,
        "status": "flagged" if f else "ok",
    }
    d = Path(args.out); d.mkdir(parents=True, exist_ok=True)
    (d / "bias_flags.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Bias monitor: {out['name']}", "", f"- predictions: `{args.predictions}`", f"- labels: {labels}", f"- status: **{out['status']}**", ""]
    lines += ["| metric | value |", "|---|---:|",
              f"| n | {m['n']} |", f"| coverage | {m['coverage']:.4f} |",
              f"| BA(decided) | {m['balanced_accuracy_decided']} |",
              f"| recall_gap | {m['recall_gap']} |",
              f"| max_predicted_rate | {m['max_predicted_rate']} |",
              f"| confidently_wrong | {m['confidently_wrong_rate']} |"]
    lines += ["", "## per class", "| class | n | decided | recall(decided) | predicted |", "|---|---:|---:|---:|---:|"]
    for c, v in m["per_class"].items():
        lines.append(f"| {c} | {v['n']} | {v['n_decided']} | {v['recall_decided']} | {v['predicted']} |")
    lines += ["", "## flags"]
    if f:
        for x in f:
            lines.append(f"- **{x['code']}** ({x['severity']}): {x['detail']}")
    else:
        lines.append("- none")
    (d / "bias_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {d} status={out['status']} flags={len(f)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
