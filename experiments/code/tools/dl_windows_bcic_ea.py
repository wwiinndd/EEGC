#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_bcic_ea.py — BCIC-IV-2a 报告口径窗：[2,6] s → 800@200 Hz，逐被试 EA（无标签）。

读服务器 BNCI2014_001 的 X.npy/labels.npy/meta.csv；250→200 Hz；被试级 EA（协方差白化，
只用该被试全部试次的无标签协方差，属转导但不用标签）；A01–05 train / A06–09 val。
输出 <out>/<subj>.npy (n,22,800) float16 + index.npz
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly

CH = 22


def ea(X):  # X (n, ch, t)
    C = np.zeros((CH, CH))
    for x in X:
        x = x - x.mean(axis=1, keepdims=True)
        C += x @ x.T / x.shape[1]
    C /= len(X)
    C += 1e-6 * np.trace(C) / CH * np.eye(CH)
    w, V = np.linalg.eigh(C)
    W = V @ np.diag(w ** -0.5) @ V.T
    return np.stack([W @ x for x in X])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import pandas as pd
    root = Path(args.root); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    X = np.load(root / "X.npy").astype(np.float32)
    y = np.load(root / "labels.npy", allow_pickle=True)
    m = pd.read_csv(root / "meta.csv")
    subj = m["subject"].to_numpy().astype(int)
    X = resample_poly(X, 4, 5, axis=-1)[:, :, :800]
    classes = sorted(set(np.asarray(y).tolist()))
    yi = np.searchsorted(np.array(classes), np.asarray(y)).astype(int)
    files, nwin, ys, units, sp, gp = [], [], [], [], [], []
    for s in sorted(set(subj.tolist())):
        idx = np.where(subj == s)[0]
        xs = ea(X[idx])
        f = out / f"A{s:02d}.npy"; np.save(f, xs.astype(np.float16))
        files.append(str(f)); nwin.append(len(xs))
        ys.append(yi[idx])
        units.append(np.full(len(xs), len(files) - 1, dtype=np.int64))
        split = "train" if s <= 5 else "val"
        sp.append(np.array([split])); gp.append(np.array([f"A{s:02d}"]))
    y = np.concatenate(ys); unit = np.concatenate(units)
    spv = np.concatenate(sp); gpv = np.concatenate(gp)
    np.savez_compressed(out / "index.npz", y=y, unit=unit, split=spv[unit], group=gpv[unit],
                        file_win_files=np.array(files), file_nwin=np.array(nwin),
                        file_split=spv, file_group=gpv)
    print(json.dumps({"windows": int(len(y)), "classes": classes,
                      "subjects": int(len(files)),
                      "splits": {k: int(v) for k, v in zip(*np.unique(spv[unit], return_counts=True))}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
