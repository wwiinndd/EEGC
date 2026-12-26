#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""report_metrics.py — 从一个或多个 predictions.jsonl 重算一套可审计的分类指标（纯标准库）。

指标口径见 docs/analagent/12-metrics.md §2（含 §2.2 补充定义）：
  - ITT：未判定记错（主指标口径）；
  - decided：只在 decided=true 上算（诊断口径）；
  - per-class recall / precision / F1、macro-F1、cohen_kappa、coverage、
    confusion counts、majority_baseline、per-subject majority fraction。

用法：
  python3 tools/report_metrics.py \
    --pred F=runs/.../predictions.jsonl \
    --pred R=runs/.../predictions.jsonl \
    --labels feet,right_hand --out runs/<id>/metrics
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_div(a: float, b: float):
    return None if b == 0 else a / b


def arm_metrics(rows: list[dict], labels: list[str]) -> dict:
    c2i = {c: i for i, c in enumerate(labels)}
    for r in rows:
        if str(r["y_true"]) not in c2i:
            raise SystemExit(f"未知 y_true: {r['y_true']!r}")
        if r.get("y_pred") is not None and str(r["y_pred"]) not in c2i:
            raise SystemExit(f"未知 y_pred: {r['y_pred']!r}")
    n = len(rows)
    decided = [r for r in rows if r.get("decided") and r.get("y_pred") is not None]
    n_dec = len(decided)
    y_true_all = [c2i[str(r["y_true"])] for r in rows]
    y_pred_dec = [c2i[str(r["y_pred"])] for r in decided]
    y_true_dec = [c2i[str(r["y_true"])] for r in decided]

    support = Counter(y_true_all)
    pred_counts = Counter(y_pred_dec)
    correct = sum(1 for t, p in zip(y_true_dec, y_pred_dec) if t == p)

    per_class = {}
    for k, name in enumerate(labels):
        tp = sum(1 for t, p in zip(y_true_dec, y_pred_dec) if t == k and p == k)
        fp = sum(1 for t, p in zip(y_true_dec, y_pred_dec) if t != k and p == k)
        fn_dec = sum(1 for t, p in zip(y_true_dec, y_pred_dec) if t == k and p != k)
        dec_k = sum(1 for t in y_true_dec if t == k)
        fn_itt = support[k] - tp
        per_class[name] = {
            "support": support[k],
            "decided": dec_k,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative_decided": fn_dec,
            "recall_decided": safe_div(tp, dec_k),
            "recall_itt": safe_div(tp, support[k]),
            "precision_decided": safe_div(tp, tp + fp),
            "f1_decided": safe_div(2 * tp, 2 * tp + fp + fn_dec),
            "f1_itt": safe_div(2 * tp, 2 * tp + fp + fn_itt),
        }
    classes_with_support = [c for c in labels if support[c2i[c]] > 0]
    rec_dec_vals = [per_class[c]["recall_decided"] for c in classes_with_support
                    if per_class[c]["recall_decided"] is not None]
    ba_dec = sum(rec_dec_vals) / len(rec_dec_vals) if rec_dec_vals else None
    ba_itt = sum(per_class[c]["recall_itt"] for c in classes_with_support) / len(classes_with_support)
    f1_dec_vals = [per_class[c]["f1_decided"] for c in classes_with_support
                   if per_class[c]["f1_decided"] is not None]
    macro_f1_dec = sum(f1_dec_vals) / len(f1_dec_vals) if f1_dec_vals else None
    macro_f1_itt = sum(per_class[c]["f1_itt"] for c in classes_with_support) / len(classes_with_support)

    # confusion matrix (decided only) + undecided per true class
    confusion = {t: {p: 0 for p in labels} for t in labels}
    undecided_by_true = Counter()
    for r in rows:
        t = str(r["y_true"])
        if r.get("decided") and r.get("y_pred") is not None:
            confusion[t][str(r["y_pred"])] += 1
        else:
            undecided_by_true[t] += 1

    # cohen kappa (decided)
    po = safe_div(correct, n_dec)
    pe = None
    if n_dec:
        true_dec = Counter(y_true_dec)
        pe = sum(true_dec[k] * pred_counts[k] for k in range(len(labels))) / (n_dec * n_dec)
    kappa = None if po is None or pe is None or pe == 1 else (po - pe) / (1 - pe)

    # per-subject majority prediction fraction (decided predictions only)
    by_subject = defaultdict(list)
    for r in decided:
        by_subject[str(r["subject_id"])].append(str(r["y_pred"]))
    maj = {}
    for s, preds in by_subject.items():
        c = Counter(preds)
        maj[s] = {
            "n_decided": len(preds),
            "top_pred": c.most_common(1)[0][0],
            "majority_fraction": c.most_common(1)[0][1] / len(preds),
        }
    mean_maj = sum(v["majority_fraction"] for v in maj.values()) / len(maj) if maj else None

    majority_class = labels[max(support, key=support.get)] if support else None
    return {
        "n": n,
        "n_decided": n_dec,
        "n_undecided": n - n_dec,
        "coverage": safe_div(n_dec, n),
        "accuracy_decided": safe_div(correct, n_dec),
        "accuracy_itt": safe_div(correct, n),
        "balanced_accuracy_decided": ba_dec,
        "balanced_accuracy_itt": ba_itt,
        "macro_f1_decided": macro_f1_dec,
        "macro_f1_itt": macro_f1_itt,
        "cohen_kappa_decided": kappa,
        "majority_baseline_all": safe_div(max(support.values()), n) if support else None,
        "majority_class": majority_class,
        "per_class": per_class,
        "prediction_distribution": {c: pred_counts[k] for k, c in enumerate(labels)},
        "confusion_decided": confusion,
        "undecided_by_true": dict(undecided_by_true),
        "per_subject_majority": maj,
        "mean_subject_majority_fraction": mean_maj,
    }


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="重算分类指标（ITT + decided）")
    ap.add_argument("--pred", action="append", required=True, help="ARM=path，可重复")
    ap.add_argument("--labels", required=True, help="逗号分隔，顺序即编码")
    ap.add_argument("--sample", default=None, help="可选 l_sample/v1 JSON；按其 trial_ids 过滤")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    sample_ids = None
    if args.sample:
        sample_ids = set(json.loads(Path(args.sample).read_text(encoding="utf-8"))["trial_ids"])
    arms = {}
    for item in args.pred:
        if "=" not in item:
            raise SystemExit(f"--pred 需要 ARM=path，得到 {item!r}")
        arm, path = item.split("=", 1)
        rows = load_jsonl(Path(path))
        if sample_ids is not None:
            rows = [r for r in rows if str(r["trial_id"]) in sample_ids]
            if len(rows) != len(sample_ids):
                raise SystemExit(f"{arm}: sample 中有 trial 不在 predictions")
        arms[arm] = arm_metrics(rows, labels)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "metrics_report/v1", "labels": labels, "sample": args.sample, "arms": arms}
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# 指标报告", "", f"labels: {labels}", "", 
             "| arm | n | decided | coverage | acc(dec) | acc(ITT) | BA(dec) | BA(ITT) | macro-F1(dec) | kappa(dec) | majority_baseline |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, m in arms.items():
        lines.append(
            f"| {arm} | {m['n']} | {m['n_decided']} | {fmt(m['coverage'])} | "
            f"{fmt(m['accuracy_decided'])} | {fmt(m['accuracy_itt'])} | "
            f"{fmt(m['balanced_accuracy_decided'])} | {fmt(m['balanced_accuracy_itt'])} | "
            f"{fmt(m['macro_f1_decided'])} | {fmt(m['cohen_kappa_decided'])} | {fmt(m['majority_baseline_all'])} |"
        )
    lines += ["", "## 每类 recall / precision / F1（decided）", "",
              "| arm | class | support | decided | recall(dec) | recall(ITT) | precision(dec) | F1(dec) | F1(ITT) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, m in arms.items():
        for c, v in m["per_class"].items():
            lines.append(
                f"| {arm} | {c} | {v['support']} | {v['decided']} | {fmt(v['recall_decided'])} | "
                f"{fmt(v['recall_itt'])} | {fmt(v['precision_decided'])} | {fmt(v['f1_decided'])} | {fmt(v['f1_itt'])} |"
            )
    lines += ["", "## 预测分布 / 逐被试多数类占比", "",
              "| arm | pred distribution | mean subject majority |", "|---|---|---:|"]
    for arm, m in arms.items():
        lines.append(f"| {arm} | {m['prediction_distribution']} | {fmt(m['mean_subject_majority_fraction'])} |")
    lines += ["", "## 混淆矩阵（decided）", ""]
    for arm, m in arms.items():
        lines.append(f"### {arm}")
        lines.append("| true \\ pred | " + " | ".join(labels) + " | undecided |")
        lines.append("|---|" + "---|" * (len(labels) + 1))
        for t in labels:
            cells = " | ".join(str(m["confusion_decided"][t][p]) for p in labels)
            lines.append(f"| {t} | {cells} | {m['undecided_by_true'].get(t, 0)} |")
        lines.append("")
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/metrics.json and metrics.md")
    for arm, m in arms.items():
        print(f"  {arm}: BA(dec)={fmt(m['balanced_accuracy_decided'])} BA(ITT)={fmt(m['balanced_accuracy_itt'])} "
              f"acc(dec)={fmt(m['accuracy_decided'])} cover={fmt(m['coverage'])} majority={fmt(m['mean_subject_majority_fraction'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
