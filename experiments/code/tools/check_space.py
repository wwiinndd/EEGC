#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_space.py — `spaces/*.yaml` 的校验门禁（26-task-design §4.3）。

检查
----
1. 每个空间都能被 `pipelines/candidate_space.py` 加载并通过结构校验；
2. `spaces/global.yaml` 的 hash 必须等于 `pipelines/primitives.manifest.yaml` 的
   `candidate_space_hash`（T1/T2 既有 run 的可复现性）；
3. 显式空间的 plan 数与 `n_plans` 一致（由加载器保证）；id 连续 p00..。

用法：python3 tools/check_space.py [spaces/*.yaml ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from candidate_space import load_space  # noqa: E402


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    paths = [Path(a) for a in args] if args else sorted((ROOT / "spaces").glob("*.yaml"))
    if not paths:
        print("FAIL: spaces/ 下没有空间文件", file=sys.stderr)
        return 2
    manifest = yaml.safe_load((ROOT / "pipelines" / "primitives.manifest.yaml").read_text(encoding="utf-8"))
    global_hash = manifest.get("candidate_space_hash")
    errors = []
    for path in paths:
        try:
            space = load_space(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: {exc}")
            continue
        print(f"OK {path.name}: space_id={space['space_id']} n_plans={space['n_plans']} hash={space['hash'][:12]}")
        if path.name == "global.yaml" and space["hash"] != global_hash:
            errors.append(f"{path.name}: hash {space['hash'][:12]} != primitives.manifest {str(global_hash)[:12]}")
    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"PASS: {len(paths)} 个空间合法；global hash 与 primitives.manifest 一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
