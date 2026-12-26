#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_task_family_v1.py — `08-eval.md` V1 断言的可执行形式（t15 / F3）

背景（为什么需要这个脚本）
--------------------------
`08-eval.md` §13.3 的 V1 断言是「新族 `eeg_decode` 不被拒绝」的唯一契约保证：

    V1: task_type ∈ {eeg_decode, ieeg_decode, smoke}、goal.n_classes 为 int ≥2，
        且该 (任务族, K) 在 registry 里有 GT 条目

在本脚本之前，V1 只存在于文档里（没有 `make verify` 实现），所以无法机械证明
「一份 `task_type=eeg_decode` + `n_classes=3` 的合法 goal/report 会被接受」。
本脚本把 V1 落成可执行检查，并用 `--self-test` 同时证明**负例会被拒绝**。

用法
----
    # 1) 用仓库内 fixture 做正例（goal + report + registry）
    uv run python tools/selfcheck/check_task_family_v1.py \
        --goal tools/selfcheck/t15_probe/goal.json \
        --report tools/selfcheck/t15_probe/report.json \
        --registry data/registry.example.yaml --dataset ds-seed

    # 2) 自检：正例通过 + 三类负例（旧 enum / K 不一致 / K≥3 缺 macro_f1）被拒绝
    uv run python tools/selfcheck/check_task_family_v1.py --self-test

    # 3) 只校验 goal（report 省略）
    uv run python tools/selfcheck/check_task_family_v1.py --goal <goal.json> --registry <registry.yaml>

退出码：0 = PASS；1 = 违反 V1 或 schema；2 = 输入错误（文件缺失/无法解析）。

边界：本脚本**不**替代 `tools/check_registry.py`（后者是 L22–L27 的 registry 能力门）。
V1 的 registry 子句只要求「该 (族,K) 有 GT 条目」；能力/许可/指纹仍由 `check_registry.py`
按 `05 §5` 判定。二者职责不同，**都**应通过才可进主分析。
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DOC = ROOT / "docs" / "analagent" / "02-core-contract.md"
DEFAULT_REGISTRY = ROOT / "data" / "registry.example.yaml"
PROBE_DIR = Path(__file__).resolve().parent / "t15_probe"

FAMILIES = ("eeg_decode", "ieeg_decode", "smoke")


# ---------------------------------------------------------------------------
# 契约 schema（从 02 文档抽取；与 tests/test_schemas.py 同源）
# ---------------------------------------------------------------------------
def contract_schemas(doc: Path = SCHEMA_DOC) -> dict[str, dict]:
    text = doc.read_text(encoding="utf-8")
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", text, flags=re.S)]
    out = {}
    for b in blocks:
        if isinstance(b, dict) and "$id" in b:
            out[b["$id"]] = b
    return out


def schema_errors(schema: dict, instance) -> list[str]:
    from jsonschema import Draft202012Validator

    return [
        f"{list(e.absolute_path)}: {e.message}"
        for e in Draft202012Validator(schema).iter_errors(instance)
    ]


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def load_registry(path: Path) -> list[dict]:
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    datasets = payload.get("datasets") or payload.get("data") or {}
    if isinstance(datasets, dict):
        datasets = list(datasets.values())
    return [d for d in datasets if isinstance(d, dict)]


def _has_gt(record: dict) -> bool:
    """GT 条目：`labels` 非空且能解析到 label_map（与 05 §3.2 的 labels 字段一致）。"""
    labels = record.get("labels")
    return isinstance(labels, dict) and bool(labels.get("label_map_ref") or labels.get("source"))


# ---------------------------------------------------------------------------
# V1
# ---------------------------------------------------------------------------
def check_v1(
    goal: dict,
    report: dict | None = None,
    registry: list[dict] | None = None,
    dataset_id: str | None = None,
) -> tuple[list[str], list[str]]:
    """返回 (problems, passed_checks)。problems 为空即 PASS。"""
    problems: list[str] = []
    passed: list[str] = []

    family = goal.get("task_type")
    k = goal.get("n_classes")

    if family in FAMILIES:
        passed.append(f"V1.1 task_type={family} ∈ {FAMILIES}")
    else:
        problems.append(f"V1.1 task_type={family!r} 不在任务族 {FAMILIES}（旧三值不得出现在新 run）")

    if isinstance(k, int) and not isinstance(k, bool) and k >= 2:
        passed.append(f"V1.2 n_classes={k} 为 int ≥2")
    else:
        problems.append(f"V1.2 n_classes={k!r} 不是 int ≥2")

    if registry is not None:
        candidates = [d for d in registry if dataset_id is None or d.get("dataset_id") == dataset_id]
        matches = [
            d for d in candidates
            if d.get("task_family") == family and d.get("n_classes") == k and _has_gt(d)
        ]
        if matches:
            ids = ", ".join(d.get("dataset_id", "?") for d in matches)
            passed.append(f"V1.3 registry 有 ({family}, K={k}) 的 GT 条目：{ids}")
        else:
            scope = f"dataset={dataset_id}" if dataset_id else "任何数据集"
            problems.append(f"V1.3 registry（{scope}）中没有 (task_family={family}, n_classes={k}) 且 labels 可解析的条目")

    if report is not None:
        if report.get("task_type") == family:
            passed.append(f"V1.4a report.task_type={family} 与 goal 一致")
        else:
            problems.append(f"V1.4a report.task_type={report.get('task_type')!r} ≠ goal.task_type={family!r}")
        if report.get("n_classes") == k:
            passed.append(f"V1.4b report.n_classes={k} 与 goal 一致")
        else:
            problems.append(f"V1.4b report.n_classes={report.get('n_classes')!r} ≠ goal.n_classes={k!r}")

        chance = (report.get("evaluation") or {}).get("chance_level")
        if isinstance(k, int) and k >= 2 and isinstance(chance, (int, float)) and abs(chance - 1 / k) <= 1e-12:
            passed.append(f"V1.5 chance_level={chance} == 1/{k}")
        else:
            problems.append(f"V1.5 chance_level={chance!r} ≠ 1/{k}（02 §3.4 / 05 L23③）")

        names = [(m or {}).get("name") for m in report.get("metrics") or []]
        if isinstance(k, int) and k >= 3:
            if "macro_f1" in names:
                passed.append("V1.6 K≥3 时 metrics[] 含 macro_f1")
            else:
                problems.append("V1.6 K≥3 但 metrics[] 缺 macro_f1（05 L23④ / 02 report.schema）")

    return problems, passed


# ---------------------------------------------------------------------------
# self-test（正例 + 负例）
# ---------------------------------------------------------------------------
def _load_probe() -> tuple[dict, dict]:
    return (
        json.loads((PROBE_DIR / "goal.json").read_text(encoding="utf-8")),
        json.loads((PROBE_DIR / "report.json").read_text(encoding="utf-8")),
    )


def self_test() -> int:
    schemas = contract_schemas()
    goal_schema, report_schema = schemas["goal.schema.json"], schemas["report.schema.json"]
    registry = load_registry(DEFAULT_REGISTRY)
    goal, report = _load_probe()

    ok = True

    def check(label: str, condition: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and condition
        print(f"{'PASS' if condition else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))

    gerr = schema_errors(goal_schema, goal)
    rerr = schema_errors(report_schema, report)
    check("goal.schema 接受 task_type=eeg_decode + n_classes=3", not gerr, str(gerr[:2]))
    check("report.schema 接受 task_type=eeg_decode + n_classes=3", not rerr, str(rerr[:2]))
    problems, passed = check_v1(goal, report, registry, dataset_id="ds-seed")
    check("V1 正例通过（eeg_decode, K=3, ds-seed）", not problems, str(problems[:2]))
    for line in passed:
        print("      ·", line)

    # 负例 1：旧 enum 不得被 schema 接受（goal 与 report 各一）
    old_goal = copy.deepcopy(goal)
    old_goal["task_type"] = "eeg_decode_binary"
    check("负例：goal 用旧值 eeg_decode_binary 被 schema 拒绝", bool(schema_errors(goal_schema, old_goal)))
    old_report = copy.deepcopy(report)
    old_report["task_type"] = "synthetic_smoke"
    check("负例：report 用旧值 synthetic_smoke 被 schema 拒绝", bool(schema_errors(report_schema, old_report)))
    p_old, _ = check_v1(old_goal, None, registry)
    check("负例：V1.1 拒绝旧值 goal", any("V1.1" in p for p in p_old), str(p_old[:1]))

    # 负例 2：K 不一致（goal K=3 但 report K=2；且 ds-seed 无 K=2）
    bad_report = copy.deepcopy(report)
    bad_report["n_classes"] = 2
    p_k, _ = check_v1(goal, bad_report, registry, dataset_id="ds-seed")
    check("负例：report.n_classes 与 goal 不一致被 V1 拒绝",
          any("V1.4b" in p for p in p_k), str(p_k[:1]))

    # 负例 2b：chance_level ≠ 1/K
    bad_chance = copy.deepcopy(report)
    bad_chance["evaluation"]["chance_level"] = 0.5
    p_c, _ = check_v1(goal, bad_chance, registry)
    check("负例：chance_level=0.5（K=3）被 V1 拒绝", any("V1.5" in p for p in p_c), str(p_c[:1]))

    # 负例 3：K≥3 缺 macro_f1 被 schema 拒绝
    no_macro = copy.deepcopy(report)
    no_macro["metrics"] = [m for m in no_macro["metrics"] if m["name"] != "macro_f1"]
    check("负例：K≥3 缺 macro_f1 被 report.schema 拒绝", bool(schema_errors(report_schema, no_macro)))

    # 负例 4：registry 没有 (eeg_decode, K=2) 的 GT 条目
    p_reg, _ = check_v1({**goal, "n_classes": 2}, None, registry, dataset_id="ds-seed")
    check("负例：registry 无 (eeg_decode, K=2) 被 V1.3 拒绝", any("V1.3" in p for p in p_reg), str(p_reg[:1]))

    print("\nSELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="08 V1 断言的可执行检查（任务族 + n_classes + registry GT）")
    ap.add_argument("--goal", type=Path, default=PROBE_DIR / "goal.json")
    ap.add_argument("--report", type=Path, default=PROBE_DIR / "report.json")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--dataset", default=None, help="只在该 dataset_id 上核 registry（默认任一数据集）")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    try:
        schemas = contract_schemas()
        goal = json.loads(args.goal.read_text(encoding="utf-8"))
        report = json.loads(args.report.read_text(encoding="utf-8")) if args.report else None
        registry = load_registry(args.registry) if args.registry else None
    except Exception as exc:  # noqa: BLE001 - 输入问题统一退出码 2
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    result = {"goal": str(args.goal), "report": str(args.report) if args.report else None, "checks": [], "problems": []}
    gerr = schema_errors(schemas["goal.schema.json"], goal)
    result["checks"].append({"id": "schema.goal", "status": "pass" if not gerr else "fail", "errors": gerr})
    if report is not None:
        rerr = schema_errors(schemas["report.schema.json"], report)
        result["checks"].append({"id": "schema.report", "status": "pass" if not rerr else "fail", "errors": rerr})
    problems, passed = check_v1(goal, report, registry, dataset_id=args.dataset)
    result["checks"] += [{"id": "V1", "status": "pass", "detail": p} for p in passed]
    result["problems"] += [p for c in result["checks"] for p in c.get("errors", [])] + problems
    result["verdict"] = "pass" if not result["problems"] else "fail"

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        for c in result["checks"]:
            print(f"[{c['status'].upper():4s}] {c['id']}" + (f"  {c.get('detail','')}" if c.get("detail") else ""))
            for e in c.get("errors", []):
                print("        ✗", e)
        for p in problems:
            print("        ✗", p)
        print(f"\nV1: {result['verdict'].upper()}")
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
