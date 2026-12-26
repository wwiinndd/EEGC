#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_bcic.py — BCIC-IV-2a 窗张量导出（供 dl_embed 提特征；dev-only）。

复用 `bcic2a_csbrain_protocol.load/preprocess` 的**逐字协议**：
  22 导 → 逐 trial 去均值 → 0.3–40 Hz（butter 5 阶，零相位）→ 取前 1000 → 200 Hz 800 采样。
**test 被试 A08–A09 不加载**（load() 内部已只保留 A01–A07）。

输出：
  <dump>/X.npy        (n, 22, 800) float16
  <dump>/index.npz    y/unit/split/group/session/file_win_files/file_nwin

用法：
    .venv-dl/bin/python tools/dl_windows_bcic.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import TEST, TRAIN, VAL, load, preprocess  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, subj, sess, run = load()
    assert not (set(subj.tolist()) & set(TEST)), "test 被试被加载"
    Xp = preprocess(X)                                # (n, 22, 800) @200Hz
    split = np.where(np.isin(subj, TRAIN), "train", "val")

    win_file = out / "X.npy"
    np.save(win_file, Xp.astype(np.float16))
    np.savez_compressed(out / "index.npz",
                        y=y.astype(np.int64),
                        unit=np.arange(len(y)),
                        split=split,
                        group=subj,
                        session=sess,
                        file_win_files=np.array([str(win_file)]),
                        file_nwin=np.array([len(y)]))
    summary = {
        "dataset": "BCIC-IV-2a", "protocol": "22ch, demean, 0.3-40 Hz, [2,6]s -> 800 @200 Hz, no EA",
        "n_windows": int(len(y)), "n_channels": int(Xp.shape[1]),
        "n_times": int(Xp.shape[2]), "sfreq": 200.0,
        "split_counts": {s: int((split == s).sum()) for s in ("train", "val")},
        "n_subjects": int(len(np.unique(subj))),
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "test_subjects_not_loaded": TEST,
    }
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
