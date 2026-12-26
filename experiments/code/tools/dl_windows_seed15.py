#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_seed15.py — SEED 的 **LaBraM 专用** 15 s 窗导出（19 导 canonical 子集）。

口径：
  - 45 个 `Preprocessed_EEG/*.mat`（15 被试 × 3 session × 15 clip，62×T @200 Hz）；
  - 每个 clip 取**前 16 个 15 s 不重叠窗**（240 s 覆盖完整 clip；标签沿用 clip 标签
    1=positive / 0=neutral / -1=negative 映射为 2/1/0）；
  - split：被试 **sub-01…sub-11 train / sub-12…sub-15 test**（我们的 SEED E-test 是 4 个被试；
    **test 已由用户 2026-11-19 授权**）。
  - 不做额外滤波（Preprocessed_EEG 已 0–75 Hz 预处理，与既有 SEED 实验一致）。

输出：<dump>/<stem>_c<k>.npy (n, 62, 800) float16 + index.npz

用法：
    .venv-dl/bin/python tools/dl_windows_seed.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_seed_sample import DEFAULT_EEG, DEFAULT_LABELS  # noqa: E402
from tools.build_seed_seg_subsets import SEED_CHANNELS  # noqa: E402

# LaBraM 需要的 19 导 canonical 子集（全部在 SEED 62 导与 LaBraM 128 表中）
SUB19 = ["FP1","FP2","F7","F3","FZ","F4","F8","FC3","FCZ","FC4","T7","C3","CZ","C4","T8","CP3","CPZ","CP4","P7"]

WIN = 3000          # 15 s @200 Hz
NW = 16             # 每 clip 前 16 窗（=240 s）
LABEL_MAP = {1: 2, 0: 1, -1: 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    label_vec = np.asarray(loadmat(DEFAULT_LABELS)["label"]).ravel()
    files = sorted(DEFAULT_EEG.glob("*_*.mat"))
    assert len(files) == 45, len(files)
    # 被试映射：按前缀排序，sub-01..sub-15（与 build_seed_sample 一致）
    prefixes = sorted({p.stem.split("_")[0] for p in files})
    assert len(prefixes) == 15, prefixes
    subj_of = {p: f"sub-{i + 1:02d}" for i, p in enumerate(prefixes)}

    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    k = 0
    for path in files:
        sid = subj_of[path.stem.split("_")[0]]
        doc = loadmat(path)
        for trial in range(1, 16):
            keys = [x for x in doc if not x.startswith("__") and x.endswith(f"_eeg{trial}")]
            if len(keys) != 1:
                continue
            arr = np.asarray(doc[keys[0]], dtype=np.float32)      # (62, T)
            sel = [SEED_CHANNELS.index(c) for c in SUB19]          # 19 导 canonical 子集
            arr = arr[sel]
            n = min(NW, arr.shape[1] // WIN)
            if n == 0:
                continue
            W = np.stack([arr[:, i * WIN:(i + 1) * WIN] for i in range(n)]).astype(np.float16)
            f = out / f"{path.stem}_t{trial:02d}_15s.npy"
            np.save(f, W)
            win_files.append(str(f)); nwin.append(n)
            ys.append(np.full(n, LABEL_MAP[int(label_vec[trial - 1])], dtype=np.int64))
            units.append(np.full(n, k, dtype=np.int64))
            splits.append(np.array(["train" if sid <= "sub-11" else "test"]))
            groups.append(np.array([sid]))
            k += 1
        print(f"  {path.name} ok ({k} clips)", flush=True)

    y = np.concatenate(ys); unit = np.concatenate(units)
    sp = np.concatenate(splits); gp = np.concatenate(groups)
    np.savez_compressed(out / "index.npz", y=y, unit=unit, split=sp[unit], group=gp[unit],
                        file_win_files=np.array(win_files), file_nwin=np.array(nwin),
                        file_split=sp, file_group=gp)
    summary = {
        "dataset": "SEED (Preprocessed_EEG)", "protocol": "62ch, 200 Hz, 4 s windows, 60/clip",
        "split": "subjects sub-01..11 train / sub-12..15 test (user-authorized 2026-11-19)",
        "test_authorized_by_user": "2026-11-19",
        "n_clips": len(win_files), "n_windows": int(len(y)),
        "split_windows": {s: int((sp[unit] == s).sum()) for s in ("train", "test")},
        "class_counts": {int(kk): int(v) for kk, v in zip(*np.unique(y, return_counts=True))},
    }
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({kk: summary[kk] for kk in ("n_clips", "n_windows", "split_windows")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
