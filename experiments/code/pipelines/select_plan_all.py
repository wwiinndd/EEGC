#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""select_plan_all.py — 对 split 的所有 outer folds 生成 F selection reports（A 方案）。

不读测试折；每个 fold 调 select_plan.py 的同一实现。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from select_plan import main as select_main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="F selection reports：所有 outer folds")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 dataset_task_map 读取（缺字段报错）")
    ap.add_argument("--labels", default=None, help="逗号分隔标签顺序；省略时从 dataset_task_map 读取")
    ap.add_argument("--space", default=None, help="任务级候选空间 YAML（26-task-design §4）")
    ap.add_argument("--subject-zscore", action="store_true", help="F-adapt：按被试 z-score")
    ap.add_argument("--float32", action="store_true", help="带通缓存 float32（省内存）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        primitives_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip()
    except Exception:
        primitives_commit = "0" * 40
    index = {
        "schema": "selection_index/v1",
        "split_manifest_hash": split.get("split_manifest_hash"),
        "primitives_commit": primitives_commit,
        "reports": {},
    }
    folds = sorted({int(f["fold"]) for f in split["folds"]})
    for fold in folds:
        out = out_dir / f"selection_report.fold-{fold}.json"
        cmd = [
            "--manifest", args.manifest,
            "--split", args.split,
            "--outer-fold", str(fold),
            "--out", str(out),
        ]
        if args.sfreq is not None:
            cmd += ["--sfreq", str(args.sfreq)]
        if args.labels:
            cmd += ["--labels", args.labels]
        if args.space:
            cmd += ["--space", args.space]
        if args.subject_zscore:
            cmd.append("--subject-zscore")
        if args.float32:
            cmd.append("--float32")
        if args.overwrite:
            cmd.append("--overwrite")
        select_main(cmd)
        index["reports"][str(fold)] = {
            "path": out.name,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        }
    (out_dir / "selection_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(folds)} selection reports + selection_index.json to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
