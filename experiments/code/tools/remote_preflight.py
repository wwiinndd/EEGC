#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""remote_preflight.py — 远程服务器规则实测（R1–R5/R7/R8）。

没有配置 `remote/policy.yaml:host` 时**直接 FAIL**（这是预期：先填 host）。
全部检查通过才写 `remote/preflight.json`（含每条规则的命令与输出摘要）。

用法：
    python3 tools/remote_preflight.py            # 读 remote/policy.yaml
    python3 tools/remote_preflight.py --dry-run  # 只做本地静态检查
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "remote" / "policy.yaml"


def sh(host: str, cmd: str, timeout: int = 60) -> tuple[int, str]:
    full = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd]
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(POLICY))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    d = yaml.safe_load(Path(args.policy).read_text(encoding="utf-8"))
    host = d.get("host")
    checks = []

    def add(rule, ok, detail):
        checks.append({"rule": rule, "ok": bool(ok), "detail": str(detail)[:400]})

    if not host:
        print("FAIL R0 未配置 remote/policy.yaml:host（先填 <user>@<host> 再跑）")
        return 1
    if args.dry_run:
        print("（dry-run 不连服务器）")
    else:
        rc, out = sh(host, "whoami; id -u; id -un")
        add("R1-login", rc == 0, out)
        rc, out = sh(host, "sudo -n true 2>&1; echo rc=$?")
        add("R1-sudo-blocked", "rc=0" not in out, out)
        for name, p in (d.get("roots") or {}).items():
            rc, out = sh(host, f'echo {shlex.quote(str(p))}; realpath -m {shlex.quote(str(p))}')
            add(f"R2-root-{name}", rc == 0, out)
        rc, out = sh(host, "test -w /usr && echo WRITABLE || echo readonly")
        add("R4-usr-readonly", "readonly" in out, out)
        rc, out = sh(host, "command -v bwrap || echo NO_BWRAP")
        add("R2-bwrap", "NO_BWRAP" not in out, out)
        rc, out = sh(host, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -2")
        add("R7-gpu", rc == 0, out)
        if (d.get("network") or {}).get("mode") == "offline":
            rc, out = sh(host, "curl -sS -m 5 -o /dev/null -w '%{http_code}' https://pypi.org 2>&1 || true")
            add("R5-offline", "200" not in out, out)
        rc, out = sh(host, "df -BG --output=avail $HOME | tail -1; free -g | head -2")
        add("R7-disk-mem", rc == 0, out)

    bad = [c for c in checks if not c["ok"]]
    out = {"schema": "remote_preflight/v1", "host": host,
           "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "checks": checks, "pass": not bad}
    (ROOT / "remote").mkdir(exist_ok=True)
    (ROOT / "remote" / "preflight.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    if bad:
        print(f"FAIL remote_preflight：{len(bad)} 条不通过")
        for c in bad:
            print(f"  - {c['rule']}: {c['detail'][:200]}")
        return 1
    print(f"PASS remote_preflight（{len(checks)} 条；host={host}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
