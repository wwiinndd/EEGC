#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_arm_d_metrics.py — 校验表示对照臂 D 的指标台账。

台账：`metrics/arm_d_representation.yaml`（schema `arm_d_metrics/v1`）。
**它不进 `final_numbers.yaml` 主表、不影响 figures**；只保证「每个格子可追溯、指标名不含糊、
test 行有授权与冻结文件」。

规则（失败即非零退出）：
  1. schema / 必填字段 / id 唯一；
  2. representation ∈ 枚举，split ∈ 枚举；
  3. metrics 的键必须在 `metric_glossary` 里；BA/AUC 类在 [0,1]，delta 类在 [−1,1]，hand_wins 为整数且 ≤ n；
  4. provenance.run 路径必须存在；
  5. `split == test` 的行必须同时有 `test_authorization` 与存在的 `freeze_file`；
  6. 文本里禁止「A / B」式数字对（防止再出现 .6332/.6756 这种歧义）——检查 metrics 之外字段是否含
     形如 `\\.\\d+\\s*/\\s*\\.\\d+` 的串。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "metrics" / "arm_d_representation.yaml"
DELTA_KEYS = {"delta_hand_minus_dl", "delta_tuned_minus_ref", "delta_ci95"}
SLASH_PAIR = re.compile(r"\.\d+\s*/\s*\.\d+")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(REG))
    ap.add_argument("--schema", default="arm_d_metrics/v1")
    ap.add_argument("--representations", default=None,
                    help="逗号分隔的允许表示（默认用台账里的 representations 字段）")
    ap.add_argument("--write-md", action="store_true", help="生成可读版 metrics/arm_d_representation.md")
    ap.add_argument("--check-md", action="store_true", help="校验可读版是否最新（不改文件）")
    args = ap.parse_args(argv)
    path = Path(args.registry)
    if not path.exists():
        print(f"FAIL 台账不存在：{path}")
        return 1
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    errs: list[str] = []
    if doc.get("schema") != args.schema:
        errs.append(f"schema 不是 {args.schema}：{doc.get('schema')!r}")
    reps = set((args.representations.split(",") if args.representations
                else doc.get("representations")) or [])
    splits = set((doc.get("splits") or {}).keys())
    glossary = set((doc.get("metric_glossary") or {}).keys())
    entries = doc.get("entries") or []
    if not entries:
        errs.append("entries 为空")
    ids = set()
    for e in entries:
        eid = e.get("id")
        if not eid:
            errs.append("有条目缺 id"); continue
        if eid in ids:
            errs.append(f"id 重复：{eid}")
        ids.add(eid)
        for k in ("dataset", "task", "representation", "protocol", "unit", "split", "metrics", "provenance"):
            if not e.get(k):
                errs.append(f"{eid}: 缺 {k}")
        rep = e.get("representation")
        if rep not in reps:
            errs.append(f"{eid}: representation={rep!r} 不在枚举")
        sp = e.get("split")
        if sp not in splits:
            errs.append(f"{eid}: split={sp!r} 不在枚举")
        met = e.get("metrics") or {}
        for k, val in met.items():
            if k not in glossary:
                errs.append(f"{eid}: metrics 键 {k!r} 不在术语表")
                continue
            if isinstance(val, list):
                for x in val:
                    if not (isinstance(x, (int, float)) and -1 <= x <= 1):
                        errs.append(f"{eid}.{k}: 区间值越界 {x!r}")
                continue
            if not isinstance(val, (int, float)):
                errs.append(f"{eid}.{k}: 非数值 {val!r}"); continue
            if k == "hand_wins":
                n = met.get("n") or e.get("n") or 20
                if not (isinstance(val, int) and 0 <= val <= n):
                    errs.append(f"{eid}.{k}: hand_wins={val!r} 越界（n={n}）")
            elif k in DELTA_KEYS:
                if not (-1 <= val <= 1):
                    errs.append(f"{eid}.{k}: delta 越界 {val}")
            else:
                if not (0 <= val <= 1):
                    errs.append(f"{eid}.{k}: 概率类越界 {val}")
        prov = e.get("provenance") or {}
        run = prov.get("run")
        if not run:
            errs.append(f"{eid}: provenance.run 缺失")
        elif not (ROOT / run).exists():
            errs.append(f"{eid}: provenance.run 不存在：{run}")
        if sp == "test":
            if not e.get("test_authorization"):
                errs.append(f"{eid}: test 行缺 test_authorization")
            ff = e.get("freeze_file")
            if not ff:
                errs.append(f"{eid}: test 行缺 freeze_file")
            elif not (ROOT / ff).exists():
                errs.append(f"{eid}: freeze_file 不存在：{ff}")
        # 歧义写法扫描（metrics 之外）
        for k, val in e.items():
            if k == "metrics" or not isinstance(val, str):
                continue
            if SLASH_PAIR.search(val):
                errs.append(f"{eid}.{k}: 出现「A / B」式数字对，请在 metrics 里拆成明确键名")

    if errs:
        print(f"FAIL arm_d_metrics：{len(errs)} 个问题")
        for e in errs[:20]:
            print("  -", e)
        return 1
    n_test = sum(1 for e in entries if e.get("split") == "test")
    md = render_md(doc, path.stem)
    md_path = path.with_suffix(".md")
    if args.write_md:
        md_path.write_text(md, encoding="utf-8")
        print(f"WROTE {md_path}（{len(entries)} 条）")
    elif args.check_md:
        if not md_path.exists():
            print(f"FAIL 缺可读版：{md_path}（跑 --write-md）")
            return 1
        if md_path.read_text(encoding="utf-8") != md:
            print(f"FAIL 可读版过期：{md_path}（重跑 --write-md）")
            return 1
    print(f"PASS arm_d_metrics：{len(entries)} 条（test {n_test} 条，均带授权与冻结文件）")
    return 0


def render_md(doc: dict, name: str = "arm_d_representation") -> str:
    entries = doc.get("entries") or []
    by_ds: dict[str, list] = {}
    for e in entries:
        by_ds.setdefault(e["dataset"], []).append(e)
    lines = [
        f"# metrics/{name}.md — 表示对照台账（自动生成）",
        "",
        f"> **禁止手改**。数据源：[`{name}.yaml`]({name}.yaml)；"
        "生成器：`tools/check_arm_d_metrics.py --write-md`。",
        f"> 更新：{doc.get('updated_at')}；条目 {len(entries)} 条。",
        "> 说明：本台账**不进** `final_numbers.yaml` 主表、**不影响** figures；"
        "`split: test` 的行必须有授权与冻结证据。",
        "",
    ]
    for ds, es in by_ds.items():
        lines += [f"## {ds}", "",
                  "| id | 表示 | split | n | 指标 | 可溯源性 / 口径 |",
                  "|---|---|---|---:|---|---|"]
        for e in es:
            met = "; ".join(
                f"{k}={v}" if not isinstance(v, list) else f"{k}=[{', '.join(str(x) for x in v)}]"
                for k, v in (e.get("metrics") or {}).items())
            prov = (e.get("provenance") or {})
            provs = prov.get("run", "")
            extra = e.get("comparability", "")
            lines.append(f"| `{e['id']}` | {e['representation']} | {e['split']} | {e.get('n', '—')} | {met} | {provs}{('；' + extra) if extra else ''} |")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
