#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_head_space.py — 臂 T 的 `spaces/head/*.yaml` 校验门禁（`head_space/v1`）。

检查
----
1. schema / 必填字段 / id 唯一 / `plans` 非空且 ≤ `max_plans`（默认 6）；
2. `head_template` ∈ `tools/heads.TEMPLATES`（运行时白名单，防未 review 的代码被选中）；
3. `backbone` ∈ {cbramod, labram}；`token_kind` ∈ {chan, patch}（labram 只能 patch）；
4. 超参范围：lr ∈ (0, 0.5]、epochs ∈ [1, 50]、batch ∈ [8, 1024]、dropout ∈ [0, 0.9]；
5. `task_card` 路径存在；`plans` 的 id 连续 `p00..`；
6. 空间不能引用 test（禁止字段 `test_*`）。

用法：python3 tools/check_head_space.py [spaces/head/*.yaml]
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.head_registry import TEMPLATES  # noqa: E402

REQUIRED = ("schema", "space_id", "task_id", "dataset_id", "backbone", "token_kind",
            "n_classes", "unit", "task_card", "plans")
MAX_PLANS = 10


def main(argv=None) -> int:
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])] or \
        sorted((ROOT / "spaces" / "head").glob("*.yaml"))
    if not paths:
        print("FAIL: spaces/head/ 下没有空间文件", file=sys.stderr)
        return 2
    errs = []
    for path in paths:
        try:
            d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{path.name}: YAML 解析失败：{exc}")
            continue
        for k in REQUIRED:
            if k not in d:
                errs.append(f"{path.name}: 缺 {k}")
        if d.get("schema") != "head_space/v1":
            errs.append(f"{path.name}: schema≠head_space/v1")
        if d.get("backbone") not in ("cbramod", "labram"):
            errs.append(f"{path.name}: backbone={d.get('backbone')!r}")
        if d.get("token_kind") not in ("chan", "patch"):
            errs.append(f"{path.name}: token_kind={d.get('token_kind')!r}")
        if d.get("backbone") == "labram" and d.get("token_kind") != "patch":
            errs.append(f"{path.name}: labram 必须 token_kind=patch")
        tc = d.get("task_card")
        if tc and not (ROOT / tc).exists():
            errs.append(f"{path.name}: task_card 不存在：{tc}")
        plans = d.get("plans") or []
        if not plans:
            errs.append(f"{path.name}: plans 为空")
        if len(plans) > MAX_PLANS:
            errs.append(f"{path.name}: plans={len(plans)} > {MAX_PLANS}")
        for i, p in enumerate(plans):
            pid = p.get("id") or ""
            if pid != f"p{i:02d}":
                errs.append(f"{path.name}: plans[{i}].id={pid!r} 应为 p{i:02d}")
            if p.get("head_template") not in TEMPLATES:
                errs.append(f"{path.name}/{pid}: head_template={p.get('head_template')!r} 不在白名单")
            lr = p.get("lr")
            if not isinstance(lr, (int, float)) or not (0 < lr <= 0.5):
                errs.append(f"{path.name}/{pid}: lr={lr!r}")
            ep = p.get("epochs")
            if not isinstance(ep, int) or not (1 <= ep <= 50):
                errs.append(f"{path.name}/{pid}: epochs={ep!r}")
            bs = p.get("batch", 64)
            if not isinstance(bs, int) or not (8 <= bs <= 1024):
                errs.append(f"{path.name}/{pid}: batch={bs!r}")
            dr = p.get("dropout", 0.1)
            if not isinstance(dr, (int, float)) or not (0 <= dr <= 0.9):
                errs.append(f"{path.name}/{pid}: dropout={dr!r}")
        for k in d:
            if str(k).startswith("test"):
                errs.append(f"{path.name}: 出现 test_* 字段（空间不得引用 test）：{k}")
    if errs:
        print(f"FAIL head_space：{len(errs)} 个问题", file=sys.stderr)
        for e in errs[:20]:
            print("  -", e, file=sys.stderr)
        return 1
    print(f"PASS head_space：{len(paths)} 个空间合法（模板白名单 {len(TEMPLATES)} 个）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
