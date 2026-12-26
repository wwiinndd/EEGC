#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ge_stage.py — G-dev / E-test 阶段脚手架（M3）

做四件事：
  1. 读 task_suite.yaml，按 phase 选任务；
  2. 校验 subset / dataset / label_space；
  3. 生成并冻结 splits.json（subject-level LOSO）；
  4. 写 stage.json（阶段、数据、split hash、资产冻结状态）。

不做：生成 AB-R、跑 R/L、评测。E-test 的资产冻结状态会显式记录。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from arm_f_ref import build_splits
from subset_any import load_subset_any

ROOT = Path(__file__).resolve().parents[1]


def die(msg: str) -> None:
    raise SystemExit(f"E_GE_STAGE: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def task_by_id(suite: dict, task_id: str) -> dict:
    for task in suite.get("tasks", []):
        if task.get("id") == task_id:
            return task
    die(f"task_suite 中没有 task {task_id}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G-dev / E-test 阶段脚手架")
    ap.add_argument("--task-suite", default="experiments/task_suite.yaml")
    ap.add_argument("--task", required=True)
    ap.add_argument("--phase", required=True, choices=["g-dev", "e-test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets-manifest", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    suite = yaml.safe_load(Path(args.task_suite).read_text(encoding="utf-8"))
    if suite.get("schema") != "analagent/task_suite/v1":
        die("task_suite schema 必须是 analagent/task_suite/v1")
    task = task_by_id(suite, args.task)
    expected_role = "G-dev" if args.phase == "g-dev" else "E-test"
    if task.get("role") != expected_role:
        die(f"task {args.task} 的 role={task.get('role')} 与 phase={args.phase} 不一致")
    if task.get("status") == "planned":
        die(f"task {args.task} 还是 planned，不能直接跑")

    subset_path = Path(task["subset"])
    if not subset_path.is_file():
        die(f"subset 不存在：{subset_path}")
    subset = load_json(subset_path)
    if subset.get("dataset_id") != task.get("dataset_id"):
        die("subset.dataset_id 与 task_suite 不一致")
    labels = set(subset.get("totals", {}).get("per_class", {}))
    expected_labels = set(task.get("label_space", []))
    if expected_labels and labels != expected_labels:
        die(f"label_space 不一致：subset={sorted(labels)} task={sorted(expected_labels)}")

    # E-test 与同 dataset 的 G-dev 被试必须不重叠
    if args.phase == "e-test":
        for other in suite.get("tasks", []):
            if other.get("role") != "G-dev" or other.get("dataset_id") != task.get("dataset_id"):
                continue
            other_subset = load_json(Path(other["subset"]))
            overlap = set(task.get("subjects", [])) & set(other.get("subjects", []))
            if overlap:
                die(f"E-test 与 G-dev 被试重叠：{sorted(overlap)}")

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        die(f"输出已存在：{out}")
    out.mkdir(parents=True, exist_ok=True)

    m, X, y_str, subjects, sessions, trial_ids, idx = load_subset_any(subset_path)
    splits = build_splits(subjects, sessions, trial_ids, idx, X)
    (out / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    assets_manifest = None
    assets_frozen = False
    if args.assets_manifest:
        apath = Path(args.assets_manifest)
        if not apath.is_file():
            die(f"assets manifest 不存在：{apath}")
        assets_manifest = {"path": str(apath), "sha256": sha256_file(apath)}
        # 只记录“有 manifest”；是否 approved 由后续 asset resolver 校验。
        assets_frozen = True

    stage = {
        "schema": "ge_stage/v1",
        "phase": args.phase,
        "task_id": args.task,
        "dataset_id": task.get("dataset_id"),
        "subset": str(subset_path),
        "subset_sha256": sha256_file(subset_path),
        "split": "splits.json",
        "split_manifest_hash": splits.get("split_manifest_hash"),
        "n_subjects": subset["totals"]["n_subjects"],
        "n_trials": subset["totals"]["n_trials"],
        "label_space": task.get("label_space"),
        "subjects": task.get("subjects"),
        "generation_allowed": args.phase == "g-dev",
        "evaluation_allowed": args.phase == "e-test" and assets_frozen,
        "assets_required": args.phase == "e-test",
        "blocked_reason": (None if args.phase != "e-test" or assets_frozen else "assets_not_frozen"),
        "assets_manifest": assets_manifest,
        "assets_frozen": assets_frozen,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_suite": str(Path(args.task_suite)),
    }
    (out / "stage.json").write_text(json.dumps(stage, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}: {args.phase} {args.task} n={stage['n_trials']} folds={len(splits['folds'])} assets_frozen={assets_frozen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
