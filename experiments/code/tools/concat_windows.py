#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""concat_windows.py — 把逐文件窗张量拼成单个 memmap，便于 T2 全参数微调时随机 batch。

输出：<out>.npy (N,C,T) float16 + <out>.index.npz（y/split/group/unit 与行对齐）。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="含 index.npz 与窗文件的目录")
    ap.add_argument("--out", required=True, help="输出前缀（生成 .npy 与 .index.npz）")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args(argv)
    wdir = Path(a.windows)
    idx_path = wdir / "index.npz"
    if not idx_path.exists():
        idx_path = wdir / "win_index.npz"
    d = np.load(idx_path, allow_pickle=True)
    raw_files = [str(x) for x in d["file_win_files"]]

    def resolve(x):
        q = Path(x)
        if q.exists():
            return str(q)
        for cand in (wdir / q.name, wdir / "wins" / q.name):
            if cand.exists():
                return str(cand)
        raise FileNotFoundError(f"找不到窗文件 {x}（也不在 {wdir} 或 {wdir}/wins）")
    files = [resolve(x) for x in raw_files]
    first = np.load(files[0])
    if first.ndim == 2:
        first = first[None]
    n_total = int(sum(len(np.load(f)) for f in files))
    C, T = first.shape[1], first.shape[2]
    out = Path(a.out)
    out_npy = out.with_suffix(".npy")
    if out_npy.exists():
        out_npy.unlink()
    mm = np.lib.format.open_memmap(out_npy, mode="w+", dtype=a.dtype,
                                   shape=(n_total, C, T))
    row = 0
    for i, f in enumerate(files):
        x = np.load(f).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(a.dtype)
        if x.ndim == 2:
            x = x[None]
        mm[row:row + len(x)] = x
        row += len(x)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)} files, rows {row}", flush=True)
    mm.flush(); del mm
    chk = np.load(out_npy, mmap_mode="r")
    print("  verify std", float(np.asarray(chk[:100], dtype=np.float32).std()), flush=True)
    del chk
    y = np.asarray(d["y"])[:row]
    if "split" in d:
        sp = np.asarray(d["split"])[:row]
    else:
        fi = np.asarray(d["file_idx"]).astype(int)
        sk = "file_splits" if "file_splits" in d else "file_split"
        sp = np.asarray(d[sk])[fi][:row]
    if "group" in d:
        g = np.asarray(d["group"])[:row]
    else:
        fi = np.asarray(d["file_idx"]).astype(int)
        gk = "file_prefixes" if "file_prefixes" in d else ("file_group" if "file_group" in d else "file_patients")
        g = np.asarray(d[gk])[fi][:row]
    np.savez_compressed(out.with_suffix(".index.npz"), y=y, split=sp, group=g, n_rows=row, C=C, T=T)
    print(json.dumps({"rows": int(row), "C": int(C), "T": int(T), "path": str(out.with_suffix('.npy'))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
