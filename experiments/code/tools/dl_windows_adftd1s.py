#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_adftd1s.py — ADFTD 的「报告最佳口径」窗导出：1 s / 256 Hz（再降到 200 Hz 给 CBraMod）。

对齐 `notes/arm-t-vs-reported-best-2026-11-21.md`：报告最佳 ADFTD = .660 LOSO，
设置是 88 人、19 导、重采样 256 Hz、**1 s 非重叠段**、5 带 log bandpower、被试级 z ⊕ mean、logreg、LOSO(88)。
本脚本产出 CBraMod 用窗：1 s@200 Hz（200 采样，1 patch），每人最多 300 段；**test 未读**。

输出：<out>/<sid>.npy (n,19,200) float16 + index.npz（y/unit/split/group/file_win_files）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.adftd_rf import CH, subjects  # noqa: E402

FS_SRC = 500.0
FS_MID = 256.0
FS_TGT = 200.0
SEG_T = 200
MAX_SEG = 300


def one(path: Path):
    import mne
    from scipy.signal import resample_poly

    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    miss = sorted(set(CH) - set(names))
    if miss:
        raise SystemExit(f"{path.name}: 缺导 {miss}")
    raw.pick(CH)
    raw.resample(FS_MID, verbose="ERROR")
    x = raw.get_data().astype(np.float32)          # (19, T@256)
    raw.close()
    n = min(x.shape[1] // int(FS_MID), MAX_SEG)    # 1 s @256
    if n == 0:
        return np.zeros((0, len(CH), SEG_T), dtype=np.float16)
    seg = x[:, :n * int(FS_MID)].reshape(len(CH), n, -1).transpose(1, 0, 2)
    seg = resample_poly(seg, 25, 32, axis=-1)[:, :, :SEG_T].astype(np.float16)   # 256 → 200
    return seg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    subs = subjects()
    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    for k, s in enumerate(subs):
        seg = one(s["path"])
        f = out / f"{s['sid']}.npy"; np.save(f, seg)
        win_files.append(str(f)); nwin.append(seg.shape[0])
        ys.append(np.full(seg.shape[0], s["group"], dtype=np.int64))
        units.append(np.full(seg.shape[0], k, dtype=np.int64))
        splits.append(np.array(["dev"]))
        groups.append(np.array([s["sid"]]))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(subs)}", flush=True)
    y = np.concatenate(ys); unit = np.concatenate(units)
    sp = np.concatenate(splits); gp = np.concatenate(groups)
    np.savez_compressed(out / "index.npz", y=y, unit=unit, split=sp[unit], group=gp[unit],
                        file_win_files=np.array(win_files), file_nwin=np.array(nwin),
                        file_split=sp, file_group=gp)
    summary = {"dataset": "ADFTD", "protocol": "19ch, 1 s @256 Hz -> 200 Hz, <=300 seg/subject",
               "n_subjects": len(subs), "n_windows": int(len(y)),
               "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}}
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
