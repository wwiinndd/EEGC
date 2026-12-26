#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_f_plan_all.py — 对 split 的所有 outer folds 执行 F decode plans。

要求每个 fold 已有 selection report + decode_plan；只做执行与汇总。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datetime import datetime, timezone

from arm_f_ref import balanced_accuracy
from dataset_meta import resolve_label_space, resolve_sfreq
from run_f_plan import main as run_one


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="F arm：所有 outer folds 执行与汇总")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--plans-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 dataset_task_map 读取（缺字段报错）")
    ap.add_argument("--labels", default=None, help="逗号分隔标签顺序；省略时从 dataset_task_map 读取")
    ap.add_argument("--space", default=None, help="任务级候选空间 YAML（26-task-design §4）")
    ap.add_argument("--subject-zscore", action="store_true", help="F-adapt：按被试 z-score")
    ap.add_argument("--adapt-calib-n", type=int, default=None,
                    help="§8.1.3 fixed-N：测试被试只用 N 条无标签 trial 估计 μ/σ")
    ap.add_argument("--adapt-seed", type=int, default=None, help="fixed-N 抽样 seed")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    labels, labels_source = resolve_label_space(Path(args.manifest), args.labels)
    class_to_int = {label: i for i, label in enumerate(labels)}

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    folds = sorted({int(f["fold"]) for f in split["folds"]})
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}")
    out.mkdir(parents=True, exist_ok=True)

    all_preds = []
    fold_metrics = []
    for fold in folds:
        selection = Path(args.selection_dir) / f"selection_report.fold-{fold}.json"
        plan = Path(args.plans_dir) / f"decode_plan.fold-{fold}.json"
        fold_out = out / f"fold-{fold}"
        if not selection.exists():
            raise SystemExit(f"缺 selection report: {selection}")
        if not plan.exists():
            raise SystemExit(f"缺 decode plan: {plan}")
        run_one([
            "--manifest", args.manifest,
            "--split", args.split,
            "--selection-report", str(selection),
            "--decode-plan", str(plan),
            "--out", str(fold_out),
            "--sfreq", str(sfreq),
            "--labels", ",".join(labels),
        ] + (["--space", args.space] if args.space else [])
          + (["--subject-zscore"] if args.subject_zscore else [])
          + (["--adapt-calib-n", str(args.adapt_calib_n)] if args.adapt_calib_n is not None else [])
          + (["--adapt-seed", str(args.adapt_seed)] if args.adapt_seed is not None else []))
        for line in (fold_out / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_preds.append(json.loads(line))
        fold_metrics.append(json.loads((fold_out / "metrics.json").read_text(encoding="utf-8")))

    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row in all_preds:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    y_true = np.asarray([class_to_int[p["y_true"]] for p in all_preds])
    y_pred = np.asarray([class_to_int[p["y_pred"]] for p in all_preds])
    metrics = {
        "arm_id": "F",
        "n_folds": len(folds),
        "n": len(all_preds),
        "labels": labels,
        "labels_source": labels_source,
        "sfreq": sfreq,
        "sfreq_source": sfreq_source,
        "subject_zscore": bool(args.subject_zscore),
        "adapt_calib_n": args.adapt_calib_n,
        "adapt_seed": args.adapt_seed,
        "condition": ("F-adapt-fixedN" if args.adapt_calib_n is not None
                      else ("F-adapt" if args.subject_zscore else "F")),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "coverage": float(np.mean([p["decided"] for p in all_preds])),
        "fold_metrics": fold_metrics,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    process = {
        "schema": "process/v1",
        "arm": "F" if not args.subject_zscore else "F-adapt",
        "run_dir": str(out),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "deterministic": True,
        "inputs": {
            "manifest": args.manifest, "split": args.split,
            "selection_dir": args.selection_dir, "plans_dir": args.plans_dir,
            "sfreq": sfreq, "labels": labels,
        },
        "plan": {"subject_zscore": bool(args.subject_zscore),
                 "adapt_calib_n": args.adapt_calib_n, "adapt_seed": args.adapt_seed,
                 "folds": [{"fold": fm["fold"], "plan_id": fm["plan_id"]} for fm in fold_metrics]},
        "records": {"predictions": "predictions.jsonl", "metrics": "metrics.json",
                    "per_fold": "fold-<k>/{predictions,metrics,process}.json"},
        "notes": ["无逐调用对话：F 不调用 LLM", "选计划过程在 selection_dir；执行只用冻结 plan"],
    }
    process.setdefault("labels", {"used_source": True, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "F 汇总：源域标签；目标标签 0"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print(f"wrote {out}: {len(folds)} folds, n={len(all_preds)}, BA={metrics['balanced_accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
