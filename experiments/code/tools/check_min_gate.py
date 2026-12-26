#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_min_gate.py — 冒烟前的最小门禁（T-006 的 A 方案）

只查三件在冒烟阶段就会踩的事：
  1. 子集 manifest 是否仍与源数据一致（sha256 / 行号 / 逐类计数）；
  2. run 的会话日志是否 native（PTC 会让 --json 丢内层调用）；
  3. 若已有 predictions.jsonl，指标能否重算（balanced_accuracy / coverage）。

设计纪律：
  - 没有 run 产物时记 SKIP，**不**记 PASS；--strict 下 SKIP 也算失败。
  - 每个检查都打印证据；退出码 0=无 FAIL，1=有 FAIL，2=输入错误。
  - 这不是完整 make verify；完整版见 T-006。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


def _load_make_subset():
    spec = importlib.util.spec_from_file_location("make_subset", ROOT / "tools" / "make_subset.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def check_subset(path: Path) -> list[tuple[str, str]]:
    ms = _load_make_subset()
    findings: list[tuple[str, str]] = []
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, f"manifest 不可读：{exc}")]

    for key in ("x", "labels", "meta"):
        src = m.get("source", {}).get(key)
        if not src or not src.get("path") or not src.get("sha256"):
            findings.append((FAIL, f"source.{key} 缺 path/sha256"))
            continue
        p = Path(src["path"])
        if not p.is_file():
            findings.append((FAIL, f"source.{key} 不存在：{p}"))
            continue
        actual = ms.sha256_file(p)
        if actual != src["sha256"]:
            findings.append((FAIL, f"source.{key} sha256 不符：{p}"))

    try:
        labels = ms.read_npy_unicode(Path(m["source"]["labels"]["path"]))
        rows = list(csv.DictReader(open(m["source"]["meta"]["path"], encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001
        return findings + [(FAIL, f"源数据读取失败：{exc}")]

    total = 0
    per_class: dict[str, int] = {}
    for rec in m.get("records", []):
        a, b = rec["row_start"], rec["row_end"]
        if b - a + 1 != rec["n_trials"]:
            findings.append((FAIL, f"{rec['subject_id']}/{rec['session']} 行号不连续"))
        counts: dict[str, int] = {}
        for i in range(a, b + 1):
            counts[labels[i]] = counts.get(labels[i], 0) + 1
        if counts != rec["class_counts"]:
            findings.append((FAIL, f"{rec['subject_id']}/{rec['session']} 逐类计数不符：{counts}"))
        total += rec["n_trials"]
        for k, v in counts.items():
            per_class[k] = per_class.get(k, 0) + v
    totals = m.get("totals", {})
    if totals.get("n_trials") != total:
        findings.append((FAIL, f"totals.n_trials={totals.get('n_trials')} ≠ 重算 {total}"))
    if totals.get("per_class") != per_class:
        findings.append((FAIL, f"totals.per_class={totals.get('per_class')} ≠ 重算 {per_class}"))
    if not findings:
        findings.append((PASS, f"{path.name}: {total} trials / {totals.get('n_subjects')} subjects / {per_class}"))
    return findings


def check_tool_mode(run: Path) -> list[tuple[str, str]]:
    files = sorted(run.rglob("session.v4.jsonl*")) + sorted(run.rglob("*.jsonl.zstd"))
    files = sorted({str(p) for p in files if p.is_file()})
    if not files:
        return [(SKIP, f"{run}: 没有 session 日志（尚未跑）")]
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_tool_mode.py"), str(run)],
        capture_output=True, text=True,
    )
    if proc.returncode == 0:
        return [(PASS, "session 日志为 native")]
    return [(FAIL, "session 日志含 PTC/run_code：" + (proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""))]


def _balanced_accuracy(rows: list[dict]) -> float | None:
    decided = [r for r in rows if r.get("decided") is True]
    if not decided:
        return None
    recalls = []
    for cls in sorted({r["y_true"] for r in decided}):
        subset = [r for r in decided if r["y_true"] == cls]
        correct = sum(1 for r in subset if r.get("y_pred") == cls)
        recalls.append(correct / len(subset))
    return sum(recalls) / len(recalls)


def check_predictions(run: Path) -> list[tuple[str, str]]:
    pred = run / "predictions.jsonl"
    if not pred.is_file():
        return [(SKIP, f"{run}: 没有 predictions.jsonl（尚未跑）")]
    rows = []
    ids = set()
    findings: list[tuple[str, str]] = []
    for i, line in enumerate(pred.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            findings.append((FAIL, f"predictions 第 {i} 行不是 JSON"))
            continue
        for key in ("trial_id", "y_true", "decided"):
            if key not in row:
                findings.append((FAIL, f"predictions 第 {i} 行缺 {key}"))
        tid = row.get("trial_id")
        if tid in ids:
            findings.append((FAIL, f"trial_id 重复：{tid}"))
        ids.add(tid)
        if row.get("decided") is True and row.get("y_pred") is None:
            findings.append((FAIL, f"decided=true 但 y_pred=null：{tid}"))
        rows.append(row)
    if findings:
        return findings

    coverage = sum(1 for r in rows if r.get("decided") is True) / len(rows) if rows else 0.0
    ba = _balanced_accuracy(rows)
    findings.append((PASS, f"重算：n={len(rows)} coverage={coverage:.4f} balanced_accuracy={ba}"))

    report = run / "report.json"
    if not report.is_file():
        findings.append((SKIP, "没有 report.json，无法与报告指标对账"))
        return findings
    try:
        metrics = json.loads(report.read_text(encoding="utf-8")).get("metrics", [])
        by_name = {m.get("name"): m.get("value") for m in metrics if isinstance(m, dict)}
    except Exception as exc:  # noqa: BLE001
        findings.append((FAIL, f"report.json 不可读：{exc}"))
        return findings
    if "coverage" in by_name and abs(float(by_name["coverage"]) - coverage) > 1e-9:
        findings.append((FAIL, f"coverage 不一致：report={by_name['coverage']} 重算={coverage}"))
    if ba is not None and "balanced_accuracy" in by_name and abs(float(by_name["balanced_accuracy"]) - ba) > 1e-9:
        findings.append((FAIL, f"balanced_accuracy 不一致：report={by_name['balanced_accuracy']} 重算={ba}"))
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="冒烟前最小门禁")
    ap.add_argument("--subset", default=str(ROOT / "data/subsets/smoke-bnci2014-004-s3.json"))
    ap.add_argument("--run", default=None, help="run 目录（可选；没有则 tool_mode/predictions 记 SKIP）")
    ap.add_argument("--strict", action="store_true", help="SKIP 也判失败")
    args = ap.parse_args(argv)

    findings: list[tuple[str, str]] = []
    subset = Path(args.subset)
    if subset.is_file():
        findings.extend(check_subset(subset))
    else:
        findings.append((FAIL, f"subset 不存在：{subset}"))
    if args.run:
        run = Path(args.run)
        if not run.is_dir():
            findings.append((FAIL, f"run 目录不存在：{run}"))
        else:
            findings.extend(check_tool_mode(run))
            findings.extend(check_predictions(run))
    else:
        findings.append((SKIP, "未给 --run：tool_mode / predictions 未检查"))

    for level, msg in findings:
        print(f"[{level}] {msg}")
    failed = [f for f in findings if f[0] == FAIL]
    skipped = [f for f in findings if f[0] == SKIP]
    if failed or (args.strict and skipped):
        print(f"SUMMARY: FAIL（{len(failed)} fail / {len(skipped)} skip）")
        return 1
    print(f"SUMMARY: PASS（{len(skipped)} skip）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
