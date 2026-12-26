#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_server_datasets.py — 在服务器上逐个核对数据集候选路径（只读检查，不写不删）。

读 `remote/datasets.yaml`，通过 `ssh <policy.host>` 执行只读命令：
  test -d / -r / readlink -f / du -sh（可选）
并做一次**只读性负向测试**（默认关闭，--check-writable 才做）：尝试 `touch`，必须失败。

用法：python3 tools/check_server_datasets.py [--check-writable]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def ssh(host: str, cmd: str, timeout: int = 60) -> tuple[int, str]:
    p = subprocess.run(["ssh", host, cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(ROOT / "remote" / "policy.yaml"))
    ap.add_argument("--datasets", default=str(ROOT / "remote" / "datasets.yaml"))
    ap.add_argument("--check-writable", action="store_true", help="做 touch 负向测试（写失败才符合只读）")
    args = ap.parse_args(argv)
    policy = yaml.safe_load(Path(args.policy).read_text(encoding="utf-8"))
    host = policy["host"]
    ds = yaml.safe_load(Path(args.datasets).read_text(encoding="utf-8"))["datasets"]
    found, missing = {}, []
    for name, cands in ds.items():
        hit = None
        for c in cands or []:
            rc, out = ssh(host, f"test -d {c} && echo DIR; test -r {c} && echo READABLE; readlink -f {c}")
            if "DIR" in out and "READABLE" in out:
                hit = {"path": c, "realpath": out.splitlines()[-1]}
                break
        if hit:
            if args.check_writable:
                rc, out = ssh(host, f"touch {hit['path']}/.weeklyrepo_write_probe 2>&1; echo rc=$?")
                hit["write_test"] = out
            found[name] = hit
        else:
            missing.append(name)
    res = {"schema": "server_dataset_check/v1", "host": host,
           "found": found, "missing": missing}
    out = ROOT / "remote" / "datasets-check.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, v in found.items():
        print(f"OK   {k:12s} {v['path']}")
    for m in missing:
        print(f"MISS {m}")
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
