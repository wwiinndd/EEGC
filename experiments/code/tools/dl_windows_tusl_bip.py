#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_tusl_bip.py — TUSL「报告最佳口径」窗导出：8 对纵向双极、10 s@200 Hz。

对齐 tusl_bip_dev.py：8 对 (0,2),(2,4),(4,6),(6,8),(1,3),(3,5),(5,7),(7,9)；
10 s 段、256 Hz 原始 → 200 Hz（CBraMod patch=200）；患者级 80/20 切 train/val（test 不动）。
输出：<out>/<edf_stem>.npy (n,8,2000) float16 + index.npz
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.tusl_rf as R

PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-files", type=int, default=0)
    args = ap.parse_args(argv)
    if args.root:
        R.BASE = Path(args.root)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = R.anns()
    by = {}
    for r in rows: by.setdefault(r["edf"], []).append(r)
    edfs = sorted(by)[:args.limit_files] if args.limit_files else sorted(by)
    from scipy.signal import resample_poly
    files, nwin, ys, units, groups, splits = [], [], [], [], [], []
    pats = [str(Path(e).parts[-4]) for e in edfs]
    uniq = sorted(set(pats)); rng = np.random.RandomState(20261120)
    val_pats = set(rng.choice(uniq, size=max(1, int(round(len(uniq)*0.2))), replace=False).tolist())
    for k, e in enumerate(edfs):
        X, y, pat = R.edf_segments(by[e])
        if len(X) == 0: continue
        xb = np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)
        xb = resample_poly(xb, 25, 32, axis=-1)[:, :, :2000].astype(np.float16)
        f = out / (Path(e).stem + ".npy"); np.save(f, xb)
        files.append(str(f)); nwin.append(len(xb))
        ys.append(np.asarray(y, dtype=np.int64))
        units.append(np.full(len(xb), k, dtype=np.int64))
        sp = "val" if str(Path(e).parts[-4]) in val_pats else "train"
        groups.append(np.array([str(Path(e).parts[-4])]))
        splits.append(np.array([sp]))
        if (k+1) % 20 == 0: print(f"  {k+1}/{len(edfs)}", flush=True)
    y = np.concatenate(ys); unit = np.concatenate(units)
    sp = np.concatenate(splits); gp = np.concatenate(groups)
    np.savez_compressed(out/"index.npz", y=y, unit=unit, split=sp[unit], group=gp[unit],
                        file_win_files=np.array(files), file_nwin=np.array(nwin),
                        file_split=sp, file_group=gp)
    print(json.dumps({"windows": int(len(y)), "files": len(files),
                      "classes": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
