#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mem_guard.py — 启动重任务前的内存闸门（避免 OOM 杀应用）。

用法：python3 tools/mem_guard.py --need-gb 10
退出码 0 可启动；1 内存不足（打印当前可用）。
"""
import argparse

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--need-gb", type=float, required=True)
    ap.add_argument("--margin-gb", type=float, default=2.0)
    args = ap.parse_args(argv)
    # 读 /proc/meminfo MemAvailable
    with open("/proc/meminfo", encoding="utf-8") as fh:
        info = {l.split(":")[0]: l.split()[1] for l in fh if ":" in l}
    avail_gb = int(info["MemAvailable"]) / 1024 / 1024
    need = args.need_gb + args.margin_gb
    print(f"MemAvailable={avail_gb:.1f} GiB；需要 {need:.1f} GiB（含 margin）")
    return 0 if avail_gb >= need else 1

if __name__ == "__main__":
    raise SystemExit(main())
