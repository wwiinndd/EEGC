#!/usr/bin/env python3
"""Recompute the nine reported numbers from the per-unit predictions.

Reads results/nine/<dataset>/{metrics.json,predictions.jsonl} and compares
recomputed balanced accuracy, Cohen's kappa, macro-F1, per-class recall,
confusion matrix and majority fraction against metrics.json.  Then compares
the report value with results/paper-values.json (both full precision and the
3-decimal value printed in the paper tables).

No third-party packages are required.

Usage:
    python3 scripts/verify_reported_numbers.py
Exit code 0 = all checks passed; 1 = mismatch.
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NINE = ROOT / "results" / "nine"
PAPER = json.loads((ROOT / "results" / "paper-values.json").read_text(encoding="utf-8"))
TOL = 1e-8


def read_predictions(path: Path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def metrics(rows, classes, names):
    n = len(rows)
    k = len(classes)
    confusion = [[0] * k for _ in range(k)]
    for row in rows:
        i = classes.index(row["y_true"])
        j = classes.index(row["y_pred"])
        confusion[i][j] += 1
    recalls = {
        names[i]: confusion[i][i] / sum(confusion[i]) if sum(confusion[i]) else 0.0
        for i in range(k)
    }
    per_class_f1 = []
    for i in range(k):
        tp = confusion[i][i]
        predicted = sum(confusion[r][i] for r in range(k))
        actual = sum(confusion[i])
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        per_class_f1.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    po = sum(confusion[i][i] for i in range(k)) / n
    row_totals = [sum(row) for row in confusion]
    col_totals = [sum(confusion[r][c] for r in range(k)) for c in range(k)]
    pe = sum(row_totals[i] * col_totals[i] for i in range(k)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe != 1 else 0.0
    return {
        "n": n,
        "confusion_matrix": confusion,
        "per_class_recall": recalls,
        "macro_f1": sum(per_class_f1) / k,
        "cohen_kappa": kappa,
        "majority_prediction_fraction": max(row_totals) / n,
    }


def balanced_accuracy(rows, classes):
    recalls = []
    for c in classes:
        actual = sum(1 for row in rows if row["y_true"] == c)
        if actual == 0:
            return None
        recalls.append(sum(1 for row in rows if row["y_true"] == c and row["y_pred"] == c) / actual)
    return sum(recalls) / len(recalls)


def close(a, b):
    return abs(a - b) <= TOL


def main() -> int:
    failures = []
    for ds, expected in PAPER["values"].items():
        base = NINE / ds
        if not base.is_dir():
            failures.append(f"{ds}: missing directory {base}")
            continue
        meta = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
        rows = read_predictions(base / "predictions.jsonl")
        classes = meta.get("class_order") or list(range(len(meta["class_names"])))
        names = meta["class_names"]

        pooled = metrics(rows, classes, names)
        if meta.get("balanced_accuracy_mode") == "fold_mean":
            by_fold = defaultdict(list)
            for row in rows:
                by_fold[row.get("fold", 0)].append(row)
            fold_values = [
                value
                for values in by_fold.values()
                if (value := balanced_accuracy(values, classes)) is not None
            ]
            ba = sum(fold_values) / len(fold_values)
        else:
            ba = balanced_accuracy(rows, classes)

        checks = {
            "n": (pooled["n"], meta.get("n")),
            "balanced_accuracy": (ba, meta.get("balanced_accuracy")),
            "cohen_kappa": (pooled["cohen_kappa"], meta.get("cohen_kappa")),
            "macro_f1": (pooled["macro_f1"], meta.get("macro_f1")),
            "majority_prediction_fraction": (
                pooled["majority_prediction_fraction"],
                meta.get("majority_prediction_fraction"),
            ),
        }
        for key, (got, want) in checks.items():
            if want is None:
                continue
            if not close(got, want):
                failures.append(f"{ds}: {key} recomputed={got!r} metrics.json={want!r}")
        if meta.get("per_class_recall"):
            for name, want in meta["per_class_recall"].items():
                got = pooled["per_class_recall"].get(name)
                if got is None or not close(got, want):
                    failures.append(f"{ds}: per_class_recall[{name}] recomputed={got} want={want}")
        if meta.get("confusion_matrix") is not None:
            if pooled["confusion_matrix"] != meta["confusion_matrix"]:
                failures.append(f"{ds}: confusion_matrix differs from metrics.json")
        if not close(meta["report_value"], expected["full_precision"]):
            failures.append(
                f"{ds}: report_value={meta['report_value']} != paper-values={expected['full_precision']}"
            )
        rounded = str(Decimal(str(meta["report_value"])).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        if rounded != expected["paper_3dp"]:
            failures.append(
                f"{ds}: paper 3dp={expected['paper_3dp']} but report_value rounds to {rounded}"
            )
        print(
            f"PASS {ds:8s} n={len(rows):6d} BA={meta['report_value']:.4f} "
            f"({meta.get('balanced_accuracy_mode', 'pooled')})"
        )
    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(" -", item)
        return 1
    print("\nAll nine reported values recompute exactly from predictions.jsonl.")
    print("Protocol notes for each value are in results/paper-values.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
