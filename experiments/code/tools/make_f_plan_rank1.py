#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_f_plan_rank1.py — 把 selection report 的 rank-1 候选写成 decode_plan/v1。

用途：F 臂的 A 方案（precomputed_report + selection_tool_calls=0）允许
确定性地产出 plan；本工具只做“读报告 → 取 rank 1 → 写 schema 合法 JSON”，
不选 plan、不读测试标签、不改候选空间。EXP-007 的 agent 实际也全部选了 rank 1。

用法：
    .venv-analysis/bin/python tools/make_f_plan_rank1.py \
      --selection-report runs/<id>/selection/selection_report.fold-1.json \
      --split runs/<id>/g/splits.json \
      --out runs/<id>/plans/decode_plan.fold-1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def die(msg: str) -> None:
    raise SystemExit(f"E_F_RANK1: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception as exc:  # noqa: BLE001
        die(f"无法读取 git HEAD：{exc}")
    if len(out) != 40 or any(c not in "0123456789abcdef" for c in out):
        die(f"git HEAD 不是 40 位 hex：{out!r}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="selection report rank-1 -> decode_plan/v1")
    ap.add_argument("--selection-report", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    report_path = Path(args.selection_report)
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        die(f"输出已存在：{out}（加 --overwrite 或换路径）")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "selection_report/v1":
        die("selection report schema 必须是 selection_report/v1")
    if report.get("test_used") is not False:
        die("selection report 必须 test_used=false")
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    if report.get("split_manifest_hash") != split.get("split_manifest_hash"):
        die("report.split_manifest_hash 与 split 不一致")

    candidates = [c for c in report.get("candidates", []) if c.get("rank") == 1]
    if len(candidates) != 1:
        die(f"rank=1 候选应恰有 1 个，实际 {len(candidates)}")
    cand = candidates[0]
    space = report.get("candidate_space") or {}
    if not isinstance(space.get("n_plans"), int) or space["n_plans"] < 1 or not space.get("hash"):
        die("report.candidate_space 缺 n_plans(>=1) / hash")

    plan = {
        "schema": "decode_plan/v1",
        "arm": {
            "id": "F",
            "decision_rule_source": "frozen_primitives",
            "primitives_commit": git_commit(),
        },
        "round": 1,
        "fold": int(report["outer_fold"]),
        "selected_on": "inner_fold",
        "candidate_space": {
            "n_plans": int(space["n_plans"]),
            "hash": str(space["hash"]),
            **({"space_id": space["space_id"]} if space.get("space_id") else {}),
        },
        "steps": cand["steps"],
        "selection": {
            "criterion": "mean_inner_balanced_accuracy",
            "selection_report_sha256": sha256_file(report_path),
            "selection_mode": "precomputed_report",
            "selection_tool_calls": 0,
            "chosen_rank": 1,
        },
        "rationale": (
            f"Auto-generated rank-1 plan: plan_id={cand.get('plan_id')}, "
            f"mean_inner_balanced_accuracy={cand.get('mean_inner_balanced_accuracy')}; "
            "criterion is precomputed inner-CV on training subjects only; "
            "test_used=false and no test labels were read."
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: fold={plan['fold']} plan={cand.get('plan_id')} "
          f"({cand.get('band')}/{cand.get('feature_family')}/{cand.get('classifier')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
