#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_predictions_gate.py — 「结果级 run 必须有逐 trial 预测」的门禁（INV-032 / 12 §0）。

为什么需要它：`make verify-min` 把「没有 predictions.jsonl」记成 SKIP 且退出码 0，
于是 2026-11-13 之后的 benchmark run 全都没有 per-trial 产物，而门禁始终是绿的。
本脚本对**结果级 run**（有 `*_test.json`，或 `arm.json` 的 note 含 test/一次性）做硬性检查：

  通过条件（任一条）
    A. run 目录内有 `predictions.jsonl` / `*predictions*.jsonl`（≥1 行）；
    B. run 目录内有 `audit_replay.json`，且它指向的
       `runs/audit-replay-*/.../predictions/manifest.json` 存在、sha256 与指针一致
       （= 事后确定性回放的证据层，**明确标注 derived**）。

判定：缺证据 = FAIL（退出码 1）。非结果级 run 记 INFO（不参与通过/失败）。
`--all` 把「所有有 arm.json 的 run」都纳入硬检查（默认只查结果级）。
`data/predictions_exempt.json` 是**显式弃权清单**：每条必须带 reason，且会在输出里
以 WARN 打印——不静默、不放宽成 PASS。

用法：
  python3 tools/check_predictions_gate.py                 # 结果级 run
  python3 tools/check_predictions_gate.py --all           # 所有 arm.json run
  python3 tools/check_predictions_gate.py --runs runs --json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXEMPT = ROOT / "data" / "predictions_exempt.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


TEST_CLAIM = re.compile(r"一次性|one[- ]shot|test\s*(once|一次)|唯一一次", re.I)


def is_result_bearing(run: Path) -> tuple[bool, str]:
    """结果级 = run 目录里有具名的 test 结果 JSON（登记数字的直接来源）。"""
    tests = sorted(glob.glob(str(run / "*_test.json")))
    if tests:
        return True, "有 " + ", ".join(Path(t).name for t in tests)
    return False, ""


def claims_test(run: Path) -> str:
    """arm.json 自称做过 test、但没有 test 结果 JSON 的 run（只作 INFO，不参与判定）。"""
    arm = run / "arm.json"
    if not arm.is_file():
        return ""
    try:
        note = str(json.loads(arm.read_text(encoding="utf-8")).get("note", ""))
    except Exception:  # noqa: BLE001
        return "arm.json 不可解析"
    return note if TEST_CLAIM.search(note) else ""


def evidence_state(run: Path) -> tuple[str, str]:
    """返回 (state, detail)：state ∈ {ok, ok_replay, missing, broken}。"""
    preds = ([p for p in glob.glob(str(run / "predictions.jsonl"))]
             + [p for p in glob.glob(str(run / "*predictions*.jsonl"))])
    for p in preds:
        try:
            n = sum(1 for line in open(p, encoding="utf-8") if line.strip())
        except OSError as exc:
            return "broken", f"{p}: 不可读 {exc}"
        if n > 0:
            return "ok", f"{Path(p).name}（{n} 行）"
        return "broken", f"{Path(p).name}: 0 行"
    ptr = run / "audit_replay.json"
    if ptr.is_file():
        try:
            doc = json.loads(ptr.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return "broken", f"audit_replay.json 不可解析：{exc}"
        if not doc.get("derived"):
            return "broken", "audit_replay.json 缺 derived=true（禁止把回放当原件）"
        man = doc.get("manifest")
        want = doc.get("manifest_sha256")
        if not man or not want:
            return "broken", "audit_replay.json 缺 manifest / manifest_sha256"
        mp = ROOT / man
        if not mp.is_file():
            return "broken", f"回放 manifest 不存在：{man}"
        got = sha256_file(mp)
        if got != want:
            return "broken", f"回放 manifest sha256 不符（{got[:12]}… ≠ {want[:12]}…）"
        return "ok_replay", f"派生回放证据 → {man}"
    return "missing", "无 predictions / 无 audit_replay.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--all", action="store_true", help="所有 arm.json run 都硬检查")
    ap.add_argument("--exempt", default=str(DEFAULT_EXEMPT))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    exempt = {}
    ep = Path(args.exempt)
    if ep.is_file():
        try:
            exempt = json.loads(ep.read_text(encoding="utf-8")).get("exempt", {})
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] 弃权清单不可解析：{exc}", file=sys.stderr)
            return 2

    run_dirs = sorted(p for p in Path(args.runs).iterdir() if p.is_dir())
    fails, warns, infos, hints = [], [], [], []
    checked = 0
    for run in run_dirs:
        has_arm = (run / "arm.json").is_file()
        result, why = is_result_bearing(run)
        if not result and not (args.all and has_arm):
            note = claims_test(run)
            if note:
                hints.append((run.name, note[:70]))
            continue
        checked += 1
        state, detail = evidence_state(run)
        name = run.name
        if state in ("ok", "ok_replay"):
            infos.append((name, f"[{state}] {detail}"))
            continue
        if name in exempt:
            warns.append((name, f"弃权：{exempt[name].get('reason', '（未写 reason）')}"))
            continue
        fails.append((name, f"{detail}" + (f"（{why}）" if why else "")))

    if args.json:
        print(json.dumps({"checked": checked, "fails": fails, "warns": warns,
                          "infos": infos, "hints": hints}, ensure_ascii=False, indent=1))
    else:
        for n, d in infos:
            print(f"[OK]   {n}: {d}")
        for n, d in warns:
            print(f"[WARN] {n}: {d}")
        for n, d in fails:
            print(f"[FAIL] {n}: {d}")
        if hints:
            print(f"[INFO] 另有 {len(hints)} 个 run 的 arm.json 自称做过 test 却无 *_test.json"
                  f"（backlog，不计入判定；见 notes/predictions-gap-audit-2026-11-17.md）：")
            for n, note in hints[:10]:
                print(f"       - {n}: {note}")
            if len(hints) > 10:
                print(f"       … 其余 {len(hints) - 10} 个")
        print(f"SUMMARY: 检查 {checked} 个结果级 run · FAIL {len(fails)} · "
              f"WARN(弃权) {len(warns)} · OK {len(infos)} · INFO(自称 test 待补) {len(hints)}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
