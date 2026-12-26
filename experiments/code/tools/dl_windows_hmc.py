#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_hmc.py — HMC 睡眠分期窗张量导出（CSBrain 划分；用户 2026-11-19 授权 test）。

协议复用 `tools/hmc_rf.py` / `tools/hmc_csbrain_split.py`：
  - 151 被试，每人 1 个 8 导 EDF + 1 份评分；
  - **4 EEG**：F4-M1 / C4-M1 / O2-M1 / C3-M2（与 CSBrain 同通道；导联名可映射到 10-20，LaBraM 可用）；
  - 0.5–45 Hz 带通 + 50 Hz notch；256 → **200 Hz**；**30 s epoch**，只取有评分标签的 onset；
  - split：被试文件夹 **natsorted** 后 `[:100]` train / `[100:125]` val / `[125:]` test（CSBrain 划分）。

输出：
  <dump>/<subject>.npy  (n_epoch, 4, 6000) float16
  <dump>/index.npz      y / unit / split / group / file_win_files / file_nwin

用法：
    .venv-dl/bin/python tools/dl_windows_hmc.py --out runs/<rid> [--include-test]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.hmc_rf import BASE, CLS, EEG, SEG, scoring  # noqa: E402

FS_SRC = 256.0
FS_TGT = 200.0
SEG_T = int(SEG * FS_TGT)          # 6000


def natsort_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-test", action="store_true",
                    help="用户 2026-11-19 已授权 test；不给则只导 train+val 125 人")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    subs = sorted({p.name[:-4] for p in BASE.glob("*.edf")
                   if not p.name.endswith("_sleepscoring.edf")}, key=lambda s: s)
    subs = sorted([p.name[:-4] for p in BASE.glob("*.edf")
                   if not p.name.endswith("_sleepscoring.edf")],
                  key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)])
    order = subs
    split_of = {s: ("train" if i < 100 else ("val" if i < 125 else "test"))
                for i, s in enumerate(order)}
    if not args.include_test:
        order = [s for s in order if split_of[s] != "test"]

    import edfio
    from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos

    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    for k, sub in enumerate(order):
        edf = BASE / f"{sub}.edf"
        rows = scoring(BASE / f"{sub}_sleepscoring.txt")
        e = edfio.read_edf(str(edf))
        labels = [s.label for s in e.signals]
        idx = [labels.index(c) for c in EEG if c in labels]
        if len(idx) < 4:
            print(f"  SKIP {sub}: channels {labels}", flush=True)
            continue
        data = np.stack([e.signals[i].data for i in idx]).astype(np.float64)
        sos = butter(4, [0.5, 45.0], btype="bandpass", fs=FS_SRC, output="sos")
        data = sosfiltfilt(sos, data, axis=1)
        b, a = iirnotch(50.0, 30.0, fs=FS_SRC)
        data = sosfiltfilt(tf2sos(b, a), data, axis=1)
        data = resample_poly(data, 25, 32, axis=1).astype(np.float32)   # 256 → 200
        wins, yy = [], []
        for onset, lab in rows:
            a0 = int(round(onset * FS_TGT))
            if a0 < 0 or a0 + SEG_T > data.shape[1]:
                continue
            wins.append(data[:, a0:a0 + SEG_T])
            yy.append(lab)
        if not wins:
            print(f"  SKIP {sub}: no epochs", flush=True)
            continue
        W = np.stack(wins).astype(np.float16)
        f = out / f"{sub}.npy"
        np.save(f, W)
        win_files.append(str(f)); nwin.append(len(W))
        ys.append(np.array(yy, dtype=np.int64))
        units.append(np.full(len(W), k, dtype=np.int64))
        splits.append(np.array([split_of[sub]]))
        groups.append(np.array([sub]))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(order)} subjects", flush=True)

    y = np.concatenate(ys); unit = np.concatenate(units)
    split_per_file = np.concatenate(splits); group_per_file = np.concatenate(groups)
    np.savez_compressed(out / "index.npz", y=y, unit=unit,
                        split=split_per_file[unit], group=group_per_file[unit],
                        file_win_files=np.array(win_files), file_nwin=np.array(nwin),
                        file_split=split_per_file, file_group=group_per_file)
    summary = {
        "dataset": "HMC sleep staging 1.1",
        "protocol": "4 EEG (F4-M1/C4-M1/O2-M1/C3-M2), 0.5-45 Hz+notch50, 256->200 Hz, 30 s epoch",
        "split": "natsorted subjects: [:100] train / [100:125] val / [125:] test (CSBrain)",
        "test_authorized_by_user": "2026-11-19",
        "n_subjects": len(win_files), "n_windows": int(len(y)),
        "split_windows": {s: int((split_per_file[unit] == s).sum()) for s in ("train", "val", "test")},
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "classes": CLS,
    }
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n_subjects", "n_windows", "split_windows")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
