#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_remote_policy.py — `remote/policy.yaml` 的静态校验（不连服务器）。

检查：schema/必填字段；roots 必须在 `home_allow_prefix` 之下（字面）；网络模式枚举；
预算为正；`transfer.forbidden_globs` 必须覆盖原始数据格式与私钥；审计路径在仓库内；
`run_user` 非 root；`forbidden` 至少含 sudo/su。
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "remote" / "policy.yaml"


def main(argv=None) -> int:
    path = Path(argv[0]) if argv else POLICY
    if not path.exists():
        print(f"FAIL 缺 {path}")
        return 1
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    errs = []
    if d.get("schema") != "remote_policy/v1":
        errs.append("schema≠remote_policy/v1")
    for k in ("host", "run_user", "home_allow_prefix", "roots", "network", "budget",
              "transfer", "audit_path"):
        if k not in d:
            errs.append(f"缺 {k}")
    if d.get("run_user") in ("root", "0"):
        errs.append("run_user 不能是 root")
    pref = str(d.get("home_allow_prefix") or "")
    if pref != "$HOME":
        errs.append(f"home_allow_prefix={pref!r}（应为 $HOME）")
    declared_data = set((d.get("symlinks") or {}).get("data_roots") or [])
    for name, p in (d.get("roots") or {}).items():
        p = str(p)
        ok_home = p.startswith("$HOME/")
        ok_nfs = (p.startswith("/nfs/") and p in declared_data)
        if not (ok_home or ok_nfs):
            errs.append(f"root {name}={p!r} 既不在 $HOME 之下，也不在已声明的 /nfs 数据根里")
        if str(p) in ("$HOME", "$HOME/"):
            errs.append(f"root {name} 等于 $HOME（范围过大）")
    net = d.get("network") or {}
    if net.get("mode") not in ("offline", "allowlist"):
        errs.append(f"network.mode={net.get('mode')!r}")
    if net.get("mode") == "allowlist" and not net.get("allowlist"):
        errs.append("allowlist 模式但 allowlist 为空")
    b = d.get("budget") or {}
    for k in ("max_gpu_hours", "max_wall_clock_s", "max_disk_gb", "max_ram_gb", "max_upload_gb"):
        v = b.get(k)
        if not isinstance(v, (int, float)) or v <= 0:
            errs.append(f"budget.{k}={v!r} 非正数")
    tr = d.get("transfer") or {}
    globs = " ".join(tr.get("forbidden_globs") or [])
    for pat in ("*.edf", "*.bdf", "*.set"):
        if pat not in globs:
            errs.append(f"forbidden_globs 缺原始数据模式 {pat}")
    if "id_rsa" not in globs and ".ssh" not in globs:
        errs.append("forbidden_globs 缺私钥模式")
    if not tr.get("require_sha256"):
        errs.append("transfer.require_sha256 必须为 true")
    audit = Path(d.get("audit_path") or "")
    if audit.is_absolute() or ".." in audit.parts:
        errs.append(f"audit_path 必须是仓库内相对路径：{audit}")
    forb = set(d.get("forbidden") or [])
    if not {"sudo", "su"} <= forb:
        errs.append("forbidden 必须至少含 sudo 与 su")
    sym = d.get("symlinks") or {}
    if sym.get("mode") not in ("existing_only", "deny_all", None):
        errs.append(f"symlinks.mode={sym.get('mode')!r}（应为 existing_only）")
    for name in ("data_roots", "cache_roots"):
        for pth in sym.get(name) or []:
            if not (str(pth).startswith("$HOME/") or str(pth).startswith("/nfs/")
                    or str(pth).startswith("/data")):
                errs.append(f"symlinks.{name} 路径不合法（须在 $HOME 或已声明的 /nfs、/data）：{pth!r}")
    gpu = d.get("gpu") or {}
    if gpu.get("max_concurrent_jobs") not in (1, None):
        errs.append("gpu.max_concurrent_jobs 应为 1（单卡串行）")
    if not gpu.get("require_idle", True):
        errs.append("gpu.require_idle 必须为 true（有他人进程的卡不能用）")
    if errs:
        print(f"FAIL remote_policy：{len(errs)} 个问题")
        for e in errs:
            print("  -", e)
        return 1
    print(f"PASS remote_policy（network={net.get('mode')}, roots={len(d.get('roots') or {})}, "
          f"host={'已填' if d.get('host') else '待填'}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
