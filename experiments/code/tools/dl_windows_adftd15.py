#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_adftd15.py — ADFTD 的 **LaBraM 专用** 15 s 窗导出（19 导 canonical）。

协议（与我们 ADFTD 主口径同源，见 tools/adftd_rf.py / adftd_1s_dev.py）：
  - 88 人（C/A/F 3 类），19 导（CH 顺序），原始 .set 为 500 Hz、闭眼静息、约 13.5 min；
  - 0.5–45 Hz 带通 + 50 Hz notch → 重采样 **200 Hz**；
  - 每段 **15 s（3,000 采样）不重叠**，每人最多 **40 段**（覆盖 600 s，与 60×10 s 等量）；
  - 不做任何被试内标准化（DL 臂的缩放由 dl_embed 的 --scale 统一处理）。

输出：
  <dump>/sub-XXX.npy   (n_seg, 19, 2000) float16
  <dump>/index.npz     y(被试类)/unit(被试序号)/split/group(sid)/file_win_files/file_nwin

用法：
    .venv-dl/bin/python tools/dl_windows_adftd.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.adftd_rf import BASE, CH, FS, GROUP, subjects  # noqa: E402

FS_TGT = 200.0
SEG_S = 15.0
MAX_SEG = 40


def one(path: Path) -> np.ndarray:
    import mne
    from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos

    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    miss = sorted(set(CH) - set(names))
    if miss:
        raise SystemExit(f"{path.name}: 缺导 {miss}")
    raw.pick(CH)
    x = raw.get_data().astype(np.float64)
    raw.close()
    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=FS, output="sos")
    x = sosfiltfilt(sos, x, axis=1)
    b, a = iirnotch(50.0, 30.0, fs=FS)
    x = sosfiltfilt(tf2sos(b, a), x, axis=1)
    x = resample_poly(x, 2, 5, axis=1)                 # 500 → 200 Hz
    n = x.shape[1] // int(SEG_S * FS_TGT)
    n = min(n, MAX_SEG)
    if n == 0:
        return np.zeros((0, len(CH), int(SEG_S * FS_TGT)), dtype=np.float16)
    seg = x[:, : n * int(SEG_S * FS_TGT)].reshape(len(CH), n, -1).transpose(1, 0, 2)
    return seg.astype(np.float16)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    subs = subjects()
    win_files, nwin, ys, sids = [], [], [], []
    for k, s in enumerate(subs):
        seg = one(s["path"])
        f = out / f"{s['sid']}_15s.npy"
        np.save(f, seg)
        win_files.append(str(f))
        nwin.append(seg.shape[0])
        ys.append(np.full(seg.shape[0], s["group"], dtype=np.int64))
        sids.append(np.full(seg.shape[0], k, dtype=np.int64))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(subs)} subjects", flush=True)

    y = np.concatenate(ys)
    unit = np.concatenate(sids)
    summary = {
        "dataset": "ADFTD", "protocol": "19ch, 0.5-45 Hz+notch50, 500->200 Hz, 10 s, <=60 seg/subject",
        "n_subjects": len(subs), "n_windows": int(len(y)),
        "n_channels": len(CH), "n_times": int(SEG_S * FS_TGT), "sfreq": FS_TGT,
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "segments_per_subject": {subs[i]["sid"]: int(n) for i, n in enumerate(nwin)},
    }
    np.savez_compressed(out / "index.npz",
                        y=y, unit=unit,
                        split=np.array(["dev"] * len(y)),          # 只有 dev；losO/70-30 在探针脚本里切
                        group=np.array([subs[i]["sid"] for i in unit]),
                        file_win_files=np.array(win_files),
                        file_nwin=np.array(nwin),
                        subject_class=np.array([s["group"] for s in subs]),
                        subject_ids=np.array([s["sid"] for s in subs]))
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n_subjects", "n_windows", "class_counts")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
