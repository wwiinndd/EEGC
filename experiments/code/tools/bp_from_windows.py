#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bp_from_windows.py — 从窗张量现算 5 频带 log bandpower（非 DL 特征），供融合头使用。

输入窗目录需含 index.npz（file_win_files/file_nwin）与 .npy 窗（n,C,T@200Hz）。
输出同目录 bandpower.npz：X_bp80（C*5 维，log 平均功率）。
用途：为 TUSL/BCIC/Zyma 等没有预存 bandpower 的数据集补特征，做 bandpower⊕token 融合。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
FS = 200.0


def bp(x):  # x (n,C,T)
    f = np.fft.rfftfreq(x.shape[-1], 1 / FS)
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(np.log10(p[..., m].mean(axis=-1) + 1e-12))
    return np.nan_to_num(np.concatenate(out, axis=-1), nan=0.0, posinf=0.0, neginf=0.0)   # (n, C*5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    wdir = Path(a.windows)
    d = np.load(wdir / "index.npz", allow_pickle=True)
    files = [str(x) for x in d["file_win_files"]]
    rows = []
    for f in files:
        x = np.load(f).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if x.ndim == 2:
            x = x[None]
        rows.append(bp(x))
    X = np.concatenate(rows, axis=0).astype(np.float32)
    out = Path(a.out) if a.out else wdir / "bandpower.npz"
    np.savez_compressed(out, X_bp80=X)
    print(json.dumps({"rows": int(len(X)), "dim": int(X.shape[1]), "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
