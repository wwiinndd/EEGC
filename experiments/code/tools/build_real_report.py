#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_real_report.py — 从 F-ref pipeline 产物生成 report.v2（真实 predictions/metrics/chance）。

用法：
    python3 tools/build_real_report.py \
      --pipeline runs/<id>/pipeline --run-id <id> --goal experiments/EXP-006.../items/goal.yaml \
      --out runs/<id>/report.json --null-out runs/<id>/null_distribution.json

输入：pipeline/{predictions.jsonl,splits.json,report.json,metrics.json}
输出：report.v2 + null_distribution.json

本工具只做**投影与统计**：predictions 来自 pipeline，指标由 tools/metrics_ops.py 重算；
不训练模型、不改预测。smoke/3 被试的结论边界写在 limitations。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import metrics_ops  # noqa: E402

import yaml  # noqa: E402


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_map_for(rows):
    labels = sorted({str(r["y_true"]) for r in rows} | {str(r["y_pred"]) for r in rows if r.get("y_pred") is not None})
    return {label: i for i, label in enumerate(labels)}


def as_records(rows, mapping):
    records = []
    for row in rows:
        item = dict(row)
        item["y_true"] = mapping[str(row["y_true"])]
        item["y_pred"] = None if row.get("y_pred") is None else mapping[str(row["y_pred"])]
        records.append(metrics_ops.Record.from_dict(item))
    return records


def percentiles(values):
    ordered = sorted(values)
    return {
        "null_mean": statistics.fmean(ordered),
        "null_p95": metrics_ops.percentile7(ordered, 0.95),
    }


def permutation_null(records, *, T, seed, K):
    rng = random.Random(seed)
    by_group = {}
    for record in records:
        by_group.setdefault(record.group_key, []).append(record)
    observed = metrics_ops.balanced_accuracy(records, K=K)["value"]
    nulls = []
    count_ge = 0
    for _ in range(T):
        permuted = []
        for group in by_group.values():
            labels = [r.y_true for r in group]
            rng.shuffle(labels)
            permuted.extend(replace(r, y_true=label) for r, label in zip(group, labels))
        value = metrics_ops.balanced_accuracy(permuted, K=K)["value"]
        nulls.append(float(value))
        if value >= observed:
            count_ge += 1
    p = (1 + count_ge) / (1 + T)
    stats = percentiles(nulls)
    return {
        "observed": observed,
        "p_value": p,
        "nulls": nulls,
        **stats,
    }


def keep_metric(metric):
    allowed = {"name", "value", "ci95", "ci_method", "scope", "n", "n_subjects", "chance_level", "test"}
    out = {}
    for key, value in metric.items():
        if key not in allowed:
            continue
        if key in ("chance_level", "test") and value is None:
            continue
        out[key] = value
    if not isinstance(out.get("value"), (int, float)):
        return None
    return out


def build(args):
    pipeline = Path(args.pipeline)
    report = read_json(pipeline / "report.json")
    metrics = read_json(pipeline / "metrics.json")
    rows = read_jsonl(pipeline / "predictions.jsonl")
    splits = read_json(pipeline / "splits.json")
    goal = yaml.safe_load(Path(args.goal).read_text(encoding="utf-8"))
    mapping = label_map_for(rows)
    records = as_records(rows, mapping)
    K = int(goal["n_classes"])
    seed = int(metrics.get("seed") or 20261029)
    T = args.permutations
    ev = metrics_ops.evaluate_run(records, K=K, master_seed=seed, bootstrap=args.bootstrap, permutations=T)
    kept = [m for m in (keep_metric(item) for item in ev["metrics"]) if m]
    null = permutation_null(records, T=T, seed=seed, K=K)

    subset_id = report.get("subset_id") or "smoke-bnci2014-004-s3"
    subset_path = ROOT / "data" / "subsets" / f"{subset_id}.json"
    subset = read_json(subset_path)
    registry = yaml.safe_load((ROOT / "data" / "registry.yaml").read_text(encoding="utf-8"))
    dataset_id = report.get("dataset_id") or subset.get("dataset_id")
    data_ids = sorted({f"{dataset_id}#{r['subject_id']}/{r['recording_id']}" for r in rows})
    source = subset.get("source", {})
    files = [
        {"data_id": f"{dataset_id}#source/{key}", "algo": "sha256", "value": source[key]["sha256"]}
        for key in ("x", "labels", "meta") if source.get(key, {}).get("sha256")
    ]
    prediction_rows = [{
        "trial_id": r["trial_id"], "subject_id": r["subject_id"], "recording_id": r["recording_id"],
        "seizure_id": None, "fold": int(r["fold"]), "y_true": str(r["y_true"]),
        "y_pred": None if r.get("y_pred") is None else str(r["y_pred"]),
        "score": r.get("score"), "confidence": float(r.get("confidence") or 0.5),
        "decided": bool(r.get("decided", True)),
    } for r in rows]
    split_hash = splits.get("split_manifest_hash") or __import__("hashlib").sha256((pipeline / "splits.json").read_bytes()).hexdigest()
    null_path = Path(args.null_out)
    null_path.parent.mkdir(parents=True, exist_ok=True)
    null_doc = {
        "schema": "null.v1", "metric_name": "balanced_accuracy",
        "method": "conditional_label_permutation", "n_permutations": T,
        "seed": seed, "p_value": null["p_value"], "null_mean": null["null_mean"],
        "null_p95": null["null_p95"], "statistic": "balanced_accuracy",
        "observed": null["observed"], "null_distribution": null["nulls"],
    }
    null_path.write_text(json.dumps(null_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    claims = [
        {"id": "c1", "text": f"balanced_accuracy={ev['metrics'][0]['value']:.6f} on {ev['n_records']} trials / {ev['n_subjects']} subjects",
         "evidence": [
             {"type": "metric", "name": "balanced_accuracy", "value": ev["metrics"][0]["value"]},
             {"type": "artifact", "path": f"runs/{args.run_id}/predictions.jsonl"},
         ],
         "confidence": "high", "correctness": "not_yet_judged"},
        {"id": "c2", "text": f"predictions projected 1:1 from F-ref: {len(rows)} rows; coverage={next((m['value'] for m in kept if m['name'] == 'coverage'), None)}",
         "evidence": [{"type": "artifact", "path": f"runs/{args.run_id}/predictions.jsonl"}],
         "confidence": "high", "correctness": "not_yet_judged"},
    ]
    report_v2 = {
        "schema": "report.v2", "goal_id": goal["goal_id"], "task_type": goal["task_type"],
        "n_classes": K,
        "summary": f"F-ref directional run on {subset_id}; {len(rows)} predictions; 3 subjects, no multi-subject claim.",
        "sections": [
            {"id": "dataset", "text": f"dataset_id={dataset_id}; subset_id={subset_id}; n_subjects={ev['n_subjects']}; n_trials={ev['n_records']}."},
            {"id": "method", "text": "F-ref deterministic reference: subject-level LOSO, inner-CV plan selection, no LLM; metrics recomputed from predictions.jsonl."},
            {"id": "result", "text": "; ".join(f"{m['name']}={m['value']:.6f}" for m in kept if isinstance(m["value"], (int, float)))},
            {"id": "limitation", "text": "3 subjects < 20: directional only; no significance/method-superiority claim; F-ref is not arm F."},
        ],
        "claims": claims,
        "dataset_ref": {"registry_version": str(registry.get("registry_version") or "unknown"), "split": "OldData", "data_ids": data_ids, "files": files},
        "evaluation": {
            "split_unit": splits.get("split_unit", ["subject_id"]),
            "scheme": splits.get("scheme", "leave_one_group_out"),
            "n_folds": len(splits.get("folds") or []) or 2,
            "cv_scheme": "stratified_group_kfold", "inner_folds": 2,
            "n_permutations": T, "permutation_method": "conditional_label_permutation",
            "chance_level": 1 / K, "seed": seed, "score_kind": "probability",
            "split_manifest_hash": split_hash, "split_ref": f"runs/{args.run_id}/splits.json",
            "calibration": {"protocol_version": "fref-score", "elicitation": "model_score", "n_bins": 10, "binning": "equal_width", "decision_threshold": None, "parse_failures": 0},
            "contamination_probe": None,
        },
        "predictions": prediction_rows,
        "metrics": kept,
        "chance_test": {"metric_name": "balanced_accuracy", "method": "conditional_label_permutation",
                        "n_permutations": T, "p_value": null["p_value"], "null_mean": null["null_mean"],
                        "null_p95": null["null_p95"], "null_ref": f"runs/{args.run_id}/null_distribution.json"},
        "artifacts": [f"runs/{args.run_id}/plan.json", f"runs/{args.run_id}/splits.json",
                      f"runs/{args.run_id}/predictions.jsonl", f"runs/{args.run_id}/null_distribution.json"],
        "limitations": ["3 subjects < 20: directional only", "F-ref is not arm F; no method claim", "chance_test is reported as a descriptive permutation result; it is not used for a population-level significance claim", "no multi-subject/multi-center generalization", "not for main results"],
        "open_questions": [],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # keep pipeline/predictions.jsonl/splits.json at run root for report schema refs
    (out.parent / "predictions.jsonl").write_text((pipeline / "predictions.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (out.parent / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--goal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--null-out", required=True)
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=200)
    args = ap.parse_args()
    build(args)
    print(f"wrote {args.out} and {args.null_out}")


if __name__ == "__main__":
    main()
