#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_tusl.py — TUSL 窗张量导出（19 导 / 10 s / 200 Hz；患者级 60/20/20）。

复用 `tools/tusl_rf.anns/edf_segments`（19 导、10 s、256 Hz 原生；`bckg/slow/seiz`）。
本脚本只做：256 → **200 Hz**（25/32 有理重采样）→ 定长 **2000 采样（10 s）**（截断/右侧补零）
→ 逐段保存。split 复用 `tusl_split_dev.split_patients(seed=0)`（患者级分层 60/20/20）。
**test 已由用户 2026-11-19 授权。**

输出：<dump>/seg_XXXX.npy (19, 2000) float16 + index.npz（y/unit/split/group/file_win_files…）

用法：
    .venv-dl/bin/python tools/dl_windows_tusl.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.tusl_rf import CH, FS, anns, edf_segments  # noqa: E402
from tools.tusl_split_dev import split_patients  # noqa: E402

FS_TGT = 200.0
SEG_T = 2000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, pat = edf_segments(anns())
    sp = split_patients(pat, y, args.seed)
    print(f"segments {X.shape}, patients {len(sp['pats'])}", flush=True)

    from scipy.signal import resample_poly

    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    for i in range(len(X)):
        seg = resample_poly(X[i].astype(np.float64), 25, 32, axis=-1)   # 256 → 200
        if seg.shape[1] >= SEG_T:
            seg = seg[:, :SEG_T]
        else:
            seg = np.pad(seg, ((0, 0), (0, SEG_T - seg.shape[1])))
        f = out / f"seg_{i:05d}.npy"
        np.save(f, seg[None, :, :].astype(np.float16))
        win_files.append(str(f)); nwin.append(1)
        ys.append(np.array([int(y[i])])); units.append(np.array([i]))
        p = str(pat[i])
        split = next(s for s, m in sp["masks"].items() if m[i])
        splits.append(np.array([split])); groups.append(np.array([p]))
    yv = np.concatenate(ys); unit = np.concatenate(units)
    spv = np.concatenate(splits); gp = np.concatenate(groups)
    np.savez_compressed(out / "index.npz", y=yv, unit=unit, split=spv, group=gp,
                        file_win_files=np.array(win_files), file_nwin=np.array(nwin))
    summary = {
        "dataset": "TUSL 2.0.1", "protocol": "19ch, 256->200 Hz, 10 s fixed (crop/pad), 1 seg/file",
        "split": f"patient-level stratified 60/20/20, seed {args.seed} (user-authorized test 2026-11-19)",
        "test_authorized_by_user": "2026-11-19",
        "n_segments": int(len(yv)), "n_patients": int(len(sp["pats"])),
        "split_segments": {s: int((spv == s).sum()) for s in ("train", "val", "test")},
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(yv, return_counts=True))},
    }
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n_segments", "split_segments")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
