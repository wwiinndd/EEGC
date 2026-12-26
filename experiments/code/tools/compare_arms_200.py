#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compare_arms_200.py — 同一 200-trial 分层样本上的三臂对比。

输入：sample.json + F/R/L 的 predictions.jsonl。
输出：comparison.json + comparison.md（per-arm / per-subject / confusion / pairwise）。
只读；不修改 predictions。
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_LABELS = ["left_hand", "right_hand"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def exact_mcnemar(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def arm_metrics(rows: list[dict], classes: list[str]) -> dict:
    n = len(rows)
    decided = [r for r in rows if r.get("decided") and r.get("y_pred") in classes]
    correct = [r for r in decided if r["y_pred"] == r["y_true"]]
    per_class = {}
    for c in classes:
        support = [r for r in rows if r["y_true"] == c]
        hit = [r for r in support if r.get("decided") and r.get("y_pred") == c]
        per_class[c] = {
            "n": len(support),
            "decided": sum(1 for r in support if r.get("decided")),
            "recall_decided": (len(hit) / sum(1 for r in support if r.get("decided"))) if sum(1 for r in support if r.get("decided")) else None,
            "recall_itt": (len(hit) / len(support)) if support else None,
        }
    recalls_dec = [v["recall_decided"] for v in per_class.values() if v["recall_decided"] is not None]
    recalls_itt = [v["recall_itt"] for v in per_class.values() if v["recall_itt"] is not None]
    pred = Counter(r["y_pred"] for r in rows if r.get("y_pred") in classes)
    return {
        "n": n,
        "n_decided": len(decided),
        "coverage": len(decided) / n if n else 0.0,
        "n_correct": len(correct),
        "accuracy_decided": len(correct) / len(decided) if decided else None,
        "balanced_accuracy_decided": sum(recalls_dec) / len(recalls_dec) if recalls_dec else None,
        "balanced_accuracy_itt": sum(recalls_itt) / len(recalls_itt) if recalls_itt else None,
        "per_class": per_class,
        "pred_distribution": dict(pred),
        "confidence_distribution": dict(Counter(str(r.get("confidence")) for r in rows)),
        "n_undecided": n - len(decided),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--f", required=True)
    ap.add_argument("--r", required=True)
    ap.add_argument("--l", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="left_hand,right_hand",
                    help="逗号分隔标签集（T1: left_hand,right_hand；T2: feet,right_hand）")
    args = ap.parse_args(argv)
    classes = [x.strip() for x in args.labels.split(",") if x.strip()]

    sample = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    ids = sample["trial_ids"]
    arms = {
        "F": {r["trial_id"]: r for r in load_jsonl(Path(args.f))},
        "R": {r["trial_id"]: r for r in load_jsonl(Path(args.r))},
        "L": {r["trial_id"]: r for r in load_jsonl(Path(args.l))},
    }
    missing = {name: [tid for tid in ids if tid not in idx] for name, idx in arms.items()}
    if any(missing.values()):
        raise SystemExit(f"predictions 缺 trial: { {k: len(v) for k, v in missing.items()} }")
    data = {name: [idx[tid] for tid in ids] for name, idx in arms.items()}
    # truth consistency
    truth = {r["trial_id"]: r["y_true"] for r in data["F"]}
    for name, rows in data.items():
        for r in rows:
            if r["y_true"] != truth[r["trial_id"]]:
                raise SystemExit(f"{name} y_true 与 F 不一致: {r['trial_id']}")

    result = {
        "schema": "three_arm_200/v1",
        "labels": classes,
        "sample": {"n": len(ids), "seed": sample.get("seed"), "counts": sample.get("counts_by_subject_class")},
        "arms": {name: arm_metrics(rows, classes) for name, rows in data.items()},
        "per_subject": {},
        "pairwise": {},
    }
    subjects = sorted({r["subject_id"] for r in data["F"]})
    for subj in subjects:
        result["per_subject"][subj] = {name: arm_metrics([r for r in rows if r["subject_id"] == subj], classes) for name, rows in data.items()}

    def correct_map(rows):
        return {r["trial_id"]: bool(r.get("decided") and r.get("y_pred") == r["y_true"]) for r in rows}

    names = ["F", "R", "L"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ca, cb = correct_map(data[a]), correct_map(data[b])
            both = sum(ca[t] and cb[t] for t in ids)
            only_a = sum(ca[t] and not cb[t] for t in ids)
            only_b = sum(cb[t] and not ca[t] for t in ids)
            neither = sum(not ca[t] and not cb[t] for t in ids)
            result["pairwise"][f"{a}_vs_{b}"] = {
                "both_correct": both, "only_a_correct": only_a, "only_b_correct": only_b,
                "neither_correct": neither, "mcnemar_p": exact_mcnemar(only_a, only_b),
                "delta_accuracy_a_minus_b": (both + only_a - both - only_b) / len(ids),
            }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pred_header = " / ".join(classes)
    lines = ["# 三臂 200-trial 同集对比", "", f"sample n={len(ids)} seed={sample.get('seed')} labels={classes}", "",
             f"| arm | n | decided | coverage | BA(decided) | BA(ITT) | pred {pred_header} |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for name in names:
        m = result["arms"][name]
        p = m["pred_distribution"]
        pred_cells = "/".join(str(p.get(c, 0)) for c in classes)
        lines.append(f"| {name} | {m['n']} | {m['n_decided']} | {m['coverage']:.4f} | {m['balanced_accuracy_decided']} | {m['balanced_accuracy_itt']} | {pred_cells} |")
    lines += ["", "## Per subject", "| subject | arm | n | decided | BA(decided) | BA(ITT) |", "|---|---|---:|---:|---:|---:|"]
    for subj, by in result["per_subject"].items():
        for name in names:
            m = by[name]
            lines.append(f"| {subj} | {name} | {m['n']} | {m['n_decided']} | {m['balanced_accuracy_decided']} | {m['balanced_accuracy_itt']} |")
    lines += ["", "## Pairwise", "| pair | both | only_a | only_b | neither | McNemar p | Δacc |", "|---|---:|---:|---:|---:|---:|---:|"]
    for pair, v in result["pairwise"].items():
        lines.append(f"| {pair} | {v['both_correct']} | {v['only_a_correct']} | {v['only_b_correct']} | {v['neither_correct']} | {v['mcnemar_p']:.4f} | {v['delta_accuracy_a_minus_b']:.4f} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/comparison.json and comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
