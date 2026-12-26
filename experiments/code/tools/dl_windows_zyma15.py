#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_zyma15.py — Zyma 的 **LaBraM 专用** 15 s 窗口导出。

背景（实测 2026-11-19）：`braindecode/labram-pretrained` 只接受
**恰好 19 个 10-20 通道 + 15 s @200 Hz（3000 采样）**；Zyma 的 19 导全在 128 通道 canonical 表内。
本脚本把每文件「末 60 s」切成 **4 个不重叠 15 s 窗**（3000 采样），标签仍为文件级（`_1`=rest=0）。

⚠️ 口径不同：CBraMod/手工用的是 4 s 窗，这里是 15 s → **不能与 4 s 数字并表**，只作 LaBraM 探索性对照。

用法：
    .venv-dl/bin/python tools/dl_windows_zyma15.py --out runs/<rid> --include-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_neurolm_protocol import (CH, DATA, TEST, TRAIN, VAL,  # noqa: E402
                                         read_last60)

FS = 200
WIN = 3000            # 15 s
NW = 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-test", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("Subject*.edf"))
    kept = []
    for p in files:
        subj = int(p.stem.split("_")[0].replace("Subject", ""))
        if subj in TRAIN + VAL or (args.include_test and subj in TEST):
            kept.append(p)

    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    for k, p in enumerate(kept):
        subj = int(p.stem.split("_")[0].replace("Subject", ""))
        cond = int(p.stem.split("_")[1])
        seg = read_last60(p)                       # (19, 12000)
        W = np.stack([seg[:, i * WIN:(i + 1) * WIN] for i in range(NW)]).astype(np.float16)
        f = out / f"{p.stem}_15s.npy"
        np.save(f, W)
        win_files.append(str(f)); nwin.append(NW)
        ys.append(np.full(NW, 0 if cond == 1 else 1, dtype=np.int64))
        units.append(np.full(NW, k, dtype=np.int64))
        splits.append(np.array(["train" if subj in TRAIN else ("val" if subj in VAL else "test")]))
        groups.append(np.array([f"sub-{subj:02d}"]))
    y = np.concatenate(ys); unit = np.concatenate(units)
    sp = np.concatenate(splits); gp = np.concatenate(groups)
    np.savez_compressed(out / "index.npz", y=y, unit=unit, split=sp[unit], group=gp[unit],
                        file_win_files=np.array(win_files), file_nwin=np.array(nwin),
                        file_split=sp, file_group=gp)
    summary = {"dataset": "Zyma", "model": "LaBraM", "protocol": "19ch, 15 s x4 @200 Hz",
               "test_authorized_by_user": "2026-11-19", "n_windows": int(len(y)),
               "split_windows": {s: int((sp[unit] == s).sum()) for s in ("train", "val", "test")}}
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
