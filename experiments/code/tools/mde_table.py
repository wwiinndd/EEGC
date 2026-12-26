#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mde_table.py — MDE（最小可检出差异）表生成器

依据：`docs/analagent/12a-metrics-impl-spec.md` §7 / `docs/analagent/15-experiment-design.md` §6.4

回答的问题
----------
**在给定被试数 G 与类数 K 下，这个设计最小能测出多大的差异？**
被试级划分下有效单位是**被试数**，不是 trial 数；所以 MDE 随 G 下降。
被试数 < 20 时**不得**做三臂显著性主张（只能报效应量 + CI + 明确「功效不足」）。

为什么必须把 σ_d / ρ / sigma_source 一起打印
-------------------------------------------
MDE 不是客观量：`mde_pp = (z + z_power)·σ_d/√G`，而 `σ_d = σ_BA·√(2(1−ρ))`。
同一批被试数下，σ_d 取 8pp 还是 20pp，MDE 会差 2.5 倍。
`08 §12 E2` 假设 σ_d 4–8pp（ρ≈0.86–0.96，乐观），`15 §6.4` 的表隐含 16–21pp
（ρ≈0.02–0.43，保守）。**不写假设的 MDE 表会被误读成客观量**，所以本工具强制打印。

用法
----
    # 设计期（默认 σ_d=20pp 保守；K=2 二分类）
    python3 tools/mde_table.py --subjects 9,15,123 --K 2

    # 数据增长：从 10 到 200，每 10 个一组
    python3 tools/mde_table.py --subjects 10:200:10 --K 3

    # 有了 pilot 实测 σ_d 后（必须标 pilot_measured）
    python3 tools/mde_table.py --subjects 20,40,80 --K 2 --sigma-d 9.5 --sigma-source pilot_measured

    # 只看三臂 FWER 校正后的列
    python3 tools/mde_table.py --subjects 20,30,50 --K 2 --comparisons 3
"""

from __future__ import annotations

import argparse
import json
import sys

try:  # 直接执行 `python3 tools/mde_table.py`：sys.path[0] = tools/
    from metrics_ops import (
        InputError,
        format_mde_table,
        mde_table,
        mde_vs_chance,
        sigma_d_from,
    )
except ImportError:  # `pytest` / `import tools.mde_table`
    from tools.metrics_ops import (
        InputError,
        format_mde_table,
        mde_table,
        mde_vs_chance,
        sigma_d_from,
    )

GROWTH_NOTE = (
    "随被试数增长，MDE 按 1/√G 下降：G 从 9 到 123 约降 3.7 倍，"
    "到 200 约降 4.7 倍——这就是「往大处写」的收益，也是新增数据集不必改代码的理由。"
)


def parse_subjects(spec: str) -> list[int]:
    """`9,15,123` 或 `10:200:10`（start:stop:step，含 stop）。"""
    spec = spec.strip()
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) != 3:
            raise InputError("E_SUBJECTS", f"区间写法必须是 start:stop:step，得到 {spec!r}")
        try:
            start, stop, step = (int(p) for p in parts)
        except ValueError as exc:
            raise InputError("E_SUBJECTS", f"区间不是整数：{spec!r}") from exc
        if step <= 0 or stop < start:
            raise InputError("E_SUBJECTS", f"区间非法：{spec!r}")
        return list(range(start, stop + 1, step))
    try:
        values = [int(p) for p in spec.split(",") if p.strip()]
    except ValueError as exc:
        raise InputError("E_SUBJECTS", f"被试数必须是逗号分隔整数：{spec!r}") from exc
    if not values:
        raise InputError("E_SUBJECTS", "被试数列表为空")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mde_table.py",
        description="MDE 表生成器（输入被试数与 K；纯标准库）。",
    )
    parser.add_argument("--subjects", required=True,
                        help="被试数：`9,15,123` 或区间 `10:200:10`")
    parser.add_argument("--K", type=int, required=True, help="类数（≥2）；chance = 1/K")
    parser.add_argument("--sigma-d", type=float, default=None,
                        help="配对差 SD（pp）。不填则用 --sigma-ba 与 --rho 推")
    parser.add_argument("--sigma-ba", type=float, default=15.0,
                        help="被试间主指标 SD（pp，设计期默认 15；M1 后应换成实测）")
    parser.add_argument("--rho", type=float, default=0.0,
                        help="同被试两臂相关（0=最保守；ρ 越大 MDE 越小）")
    parser.add_argument("--comparisons", type=int, default=1,
                        help="比较数：三臂 → 3（FWER 校正；表中另给 fwer3 列）")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--sigma-source", default=None,
                        choices=["assumed", "derived", "pilot_measured"])
    parser.add_argument("--n-shot", type=int, default=0,
                        help="few-shot 的 n_shot（>0 时 claim_level 降为 directional）")
    parser.add_argument("--not-preregistered", action="store_true",
                        help="未预注册 → G≥20 也只能 directional")
    parser.add_argument("--n-per-class", type=int, default=None,
                        help="每类 trial 数（用于可行性门）")
    parser.add_argument("--min-trials-per-class", type=int, default=None,
                        help="registry 的 min_trials_per_class（可行性门）")
    parser.add_argument("--json", dest="json_out", help="把表写成 JSON 数组")
    parser.add_argument("--quiet", action="store_true", help="只打印表格")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        subjects = parse_subjects(args.subjects)
        rows = mde_table(
            subjects, args.K,
            sigma_d_pp=args.sigma_d,
            sigma_ba_pp=args.sigma_ba,
            rho=args.rho,
            alpha=args.alpha,
            power=args.power,
            n_comparisons=args.comparisons,
            n_shot=args.n_shot,
            preregistered=not args.not_preregistered,
            n_per_class=args.n_per_class,
            min_trials_per_class=args.min_trials_per_class,
            sigma_source=args.sigma_source,
        )
    except InputError as exc:
        print(f"[mde_table] {exc.code}: {exc.message}", file=sys.stderr)
        return 2

    print(format_mde_table(rows))
    if not args.quiet:
        sd = rows[0]["sigma_d_pp"]
        print()
        print("假设与口径（缺一不可）：")
        derived = sigma_d_from(args.sigma_ba, args.rho)
        if args.sigma_d is not None:
            print(f"  σ_d = {sd:.2f} pp   [source={rows[0]['sigma_source']}，显式给定；"
                  f"若由 σ_BA/ρ 推则为 {derived:.2f} pp]")
        else:
            print(f"  σ_d = {sd:.2f} pp   [source={rows[0]['sigma_source']}，由 σ_BA 与 ρ 推出]")
        print(f"  σ_BA = {args.sigma_ba:.1f} pp, ρ = {args.rho:.2f} "
              f"→ σ_BA·√(2(1−ρ)) = {derived:.2f} pp")
        print(f"  α = {args.alpha}, power = {args.power}, n_comparisons = {args.comparisons}")
        if args.sigma_d is None and rows[0]["sigma_source"] != "pilot_measured":
            print("  ⚠️ σ_d 是**设计期假设**（不是实测）——结论里必须写「设计性估计」。")
        print(f"  单臂 vs chance（单侧, σ_BA={args.sigma_ba:.1f}pp）示例: "
              f"G={rows[0]['n_subjects']} → {mde_vs_chance(rows[0]['n_subjects'], args.sigma_ba):.2f} pp")
        print(f"  {GROWTH_NOTE}")
        if args.n_per_class is not None and args.min_trials_per_class is not None:
            ok = args.n_per_class >= args.min_trials_per_class
            print(f"  可行性门: n_per_class={args.n_per_class} vs "
                  f"min_trials_per_class={args.min_trials_per_class} → "
                  f"{'可进主分析' if ok else '只允许冒烟'}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
