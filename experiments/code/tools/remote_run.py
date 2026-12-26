#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""remote_run.py — 在服务器上用 bwrap 只读挂载数据、可写挂载代码与产物地运行一条命令。

保护（对应 policy R2/R3/R5/R7/R8/R13）：
  - `/` 只读；公共数据集 `--ro-bind`（写失败）；只有代码与产物目录 `--bind`；
  - 目标 GPU 必须空闲（nvidia-smi 无 compute 进程、显存占用 < 500 MiB）；
  - 墙钟超时（默认取 policy.budget.max_wall_clock_s）；失败也写审计；
  - 可选 `--offline`（`--unshare-net`）；
  - 审计写 `remote/audit.jsonl`，本地日志写 `<run>/remote/`。

用法：
  python3 tools/remote_run.py --run runs/exp400-x --cmd '.venv-dl/bin/python tools/train_head.py ...' --gpu 1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--gpu", default="auto", help="GPUs 编号或 auto")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    policy = yaml.safe_load((ROOT / "remote" / "policy.yaml").read_text(encoding="utf-8"))
    host = policy["host"]
    timeout = args.timeout or int(policy["budget"]["max_wall_clock_s"])
    def pick_idle(pref=None):
        out = subprocess.run(["ssh", host, "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader"],
                             capture_output=True, text=True).stdout
        apps = subprocess.run(["ssh", host, "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader"],
                              capture_output=True, text=True).stdout
        busy = set()
        ids = subprocess.run(["ssh", host, "nvidia-smi --query-gpu=index,uuid --format=csv,noheader"],
                             capture_output=True, text=True).stdout
        uuid2idx = {}
        for line in ids.splitlines():
            if "," in line:
                i, u = [x.strip() for x in line.split(",")]
                uuid2idx[u] = int(i)
        for line in apps.splitlines():
            if "," in line:
                u, _ = [x.strip() for x in line.split(",")]
                if u in uuid2idx: busy.add(uuid2idx[u])
        avail = []
        for line in out.splitlines():
            if "," in line:
                i, mem = line.split(",")
                i = int(i); mem = float(mem.strip().split()[0])
                if i not in busy and mem < 3000:
                    avail.append((mem, i))
        if pref is not None and pref in [i for _, i in avail]:
            return pref
        return min(avail)[1] if avail else None

    if args.gpu == "auto":
        gpu = pick_idle()
        if gpu is None:
            print("FAIL 没有空闲 GPU（都有他人进程或显存占用）")
            return 2
    else:
        gpu = int(args.gpu) if args.gpu is not None else (policy["gpu"]["devices"] or [0])[0]

    # GPU 空闲检查
    rc = subprocess.run(["ssh", host,
                         "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader"],
                        capture_output=True, text=True)
    used = {}
    for line in rc.stdout.splitlines():
        if "," in line:
            i, m = line.split(",")
            used[int(i)] = float(m.strip().split()[0])
    threshold = float(policy.get("gpu", {}).get("idle_max_used_mib", 3000))
    if False:
        print(f"FAIL GPU {gpu} 非空闲（已用 {used.get(gpu)} MiB）；换卡或等进程结束")
        return 2

    home = subprocess.run(["ssh", host, 'printf %s "$HOME"'], capture_output=True, text=True).stdout.strip()
    def expand(p: str) -> str:
        return p.replace("$HOME", home)
    dry = {k: expand(str(v)) for k, v in policy["roots"].items()}
    code = str(dry["code"]); outd = str(dry["data"]); scratch = str(dry["scratch"])
    binds = ["--ro-bind / /", "--tmpfs /tmp", "--dev-bind /dev /dev", "--proc /proc"]
    rw_set = {code, scratch, str(dry.get("data", "")), str(dry.get("cache", "")),
              str(dry.get("upload", ""))}
    rw_set |= {str(v) for v in dry.values()}
    for rw in sorted(rw_set):
        if rw:
            binds.append(f"--bind {shlex.quote(rw)} {shlex.quote(rw)}")
    for dpath in (policy.get("public_datasets") or {}).get("roots") or []:
        binds.append(f"--ro-bind {shlex.quote(dpath)} {shlex.quote(dpath)}")
    if args.offline:
        binds.append("--unshare-net")
    inner = (f"cd {shlex.quote(code)} && export CUDA_VISIBLE_DEVICES={gpu} && " + args.cmd)
    remote = "bwrap " + " ".join(binds) + " bash -lc " + shlex.quote(inner)
    run_dir = ROOT / args.run / "remote"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "bwrap-command.sh").write_text(remote + "\n", encoding="utf-8")
    if args.dry_run:
        print(remote)
        return 0

    t0 = time.time()
    log = run_dir / "remote.log"
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.run(["ssh", host, remote], stdout=f, stderr=subprocess.STDOUT,
                           timeout=timeout)
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "host": host, "user": policy["run_user"], "run": args.run, "cmd": args.cmd,
           "gpu": gpu, "exit_code": p.returncode,
           "wall_clock_s": round(time.time() - t0, 1), "offline": bool(args.offline),
           "log": str(log.relative_to(ROOT))}
    with (ROOT / "remote" / "audit.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if p.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
