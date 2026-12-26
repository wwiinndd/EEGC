#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_zyma.py — Zyma Workload 窗张量导出（NeuroLM 协议；用户 2026-11-19 授权 test）。

协议逐字复用 `tools/zyma_neurolm_protocol.read_last60/windows`：
  19 EEG、0.1–75 Hz + 50 Hz notch、**200 Hz**、**最后 60 s**、**4 s 窗 hop 2 s → 29 窗/文件**。
split：按文件名字典序 → 被试 00–25（train 52 文件）/ 26–30（val 10）/ **31–35（test 10，已授权）**。

输出：
  <dump>/<Subject>_<cond>.npy   (29, 19, 800) float16
  <dump>/index.npz              y / unit / split / group / file_win_files / file_nwin

用法：
    .venv-dl/bin/python tools/dl_windows_zyma.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_neurolm_protocol import DATA, TEST, TRAIN, VAL, read_last60, windows  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-test", action="store_true",
                    help="用户 2026-11-19 已授权 test；不给出则只导 dev（26+5 被试）")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA.glob("Subject*.edf"))
    assert len(files) == 72, len(files)
    kept = []
    for p in files:
        subj = int(p.stem.split("_")[0].replace("Subject", ""))
        if subj in TRAIN + VAL or (args.include_test and subj in TEST):
            kept.append(p)
    if not args.include_test:
        assert len(kept) == 62, len(kept)

    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    for k, p in enumerate(kept):
        subj = int(p.stem.split("_")[0].replace("Subject", ""))
        cond = int(p.stem.split("_")[1])
        seg = read_last60(p)
        wins = windows(seg).astype(np.float16)                 # (29,19,800)
        f = out / f"{p.stem}.npy"
        np.save(f, wins)
        win_files.append(str(f))
        nwin.append(len(wins))
        ys.append(np.full(len(wins), 0 if cond == 1 else 1, dtype=np.int64))   # _1=rest=0, _2=task=1
        units.append(np.full(len(wins), k, dtype=np.int64))
        splits.append(np.array(["train" if subj in TRAIN else ("val" if subj in VAL else "test")]))
        groups.append(np.array([f"sub-{subj:02d}"]))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(kept)} files", flush=True)

    y = np.concatenate(ys)
    unit = np.concatenate(units)
    split_per_file = np.concatenate(splits)
    group_per_file = np.concatenate(groups)
    np.savez_compressed(
        out / "index.npz", y=y, unit=unit,
        split=split_per_file[unit], group=group_per_file[unit],
        file_win_files=np.array(win_files), file_nwin=np.array(nwin),
        file_split=split_per_file, file_group=group_per_file)
    summary = {
        "dataset": "Zyma Workload (PhysioNet eegmat 1.0.0)",
        "protocol": "19ch, 0.1-75 Hz+notch50, 200 Hz, last 60 s, 4 s/hop2, 29 win/file",
        "test_authorized_by_user": "2026-11-19",
        "n_files": len(kept), "n_windows": int(len(y)),
        "split_files": {s: int((split_per_file == s).sum()) for s in ("train", "val", "test")},
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
    }
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
