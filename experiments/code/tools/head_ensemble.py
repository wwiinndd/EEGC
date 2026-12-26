#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""head_ensemble.py — 多个 head plan 的概率集成（不重训、不用 test）。

读每个 plan 的 predictions.jsonl（split=='val'），按 row 对齐后平均概率，报集成 BA。
用法：python3 tools/head_ensemble.py --runs <run_dir...> --out ensemble.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def load(p: Path):
    rows = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r["split"] != "val": continue
        rows[r["row"]] = (r["y_true"], np.asarray(r["prob"], dtype=float))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sets = [load(Path(r) / "predictions.jsonl") for r in a.runs]
    keys = set.intersection(*[set(s) for s in sets]) if sets else set()
    rows = sorted(keys)
    if not rows:
        raise SystemExit("没有可对齐的 val 行")
    y = np.array([sets[0][k][0] for k in rows])
    probs = [np.stack([s[k][1] for k in rows]) for s in sets]
    mean = np.mean(probs, axis=0)
    idx = mean.argmax(1)
    classes = np.array(sorted(set(y.tolist())))
    pred = classes[idx] if len(classes) == mean.shape[1] else idx
    res = {"schema": "head_ensemble/v1", "runs": a.runs, "n_val": len(rows),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "classes": sorted(set(y.tolist())),
           "confusion": confusion_matrix(y, pred).tolist()}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_val", "balanced_accuracy")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
