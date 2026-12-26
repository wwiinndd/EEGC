#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_tdbrain15.py — TDBrain restEC 的 **LaBraM 专用** 15 s 窗导出（19 导子集）。

口径（与 `tools/tdbrain_official.py` 一致）：
  - 1,036 例 restEC（33 通导 → **26 EEG**，CH 顺序见 `tools/tdbrain_rf.py`）；
  - 0.5–45 Hz 带通 + 50 Hz notch；500 → **200 Hz**；
  - 每例取**前 8 个 15 s 不重叠窗**（3000 采样；121 s 覆盖 120 s）；
  - 标签 `y` 与 subject 顺序来自 `runs/exp116-tdbrain-official-20261113/features.npz`
    （口径 C：MDD vs non-MDD，311/725）；
  - split：**subject 级** `train_test_split(arange, test_size=.3, stratify=y, random_state=20261113)`
    （与 `tdbrain_official.py` 逐字相同；用户 2026-11-19 授权用 test）。

输出：<dump>/<sid>.npy (12, 26, 2000) float16 + index.npz（y/unit/split/group/file_win_files…）

用法：
    .venv-dl/bin/python tools/dl_windows_tdbrain.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.tdbrain_rf import BASE, CH, FS  # noqa: E402

FS_TGT = 200.0
WIN_S = 15.0
NW = 8


def one(args):
    sid, dump_dir = args
    import mne
    from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos

    d = BASE / sid / "ses-1" / "eeg"
    files = sorted(d.glob("*_task-restEC_eeg.bdf")) if d.is_dir() else []
    if not files:
        return {"sid": sid, "error": "no restEC bdf"}
    try:
        raw = mne.io.read_raw_bdf(str(files[0]), preload=True, verbose="ERROR")
        names = raw.ch_names
        CH19 = CH[:19]   # LaBraM 需要恰好 19 个 canonical 通道
        idx = [names.index(c) for c in CH19 if c in names]
        if len(idx) != len(CH19):
            return {"sid": sid, "error": f"missing {sorted(set(CH19) - set(names))}"}
        x = raw.get_data(picks=idx).astype(np.float64)
        raw.close()
        sos = butter(4, [0.5, 45.0], btype="bandpass", fs=FS, output="sos")
        x = sosfiltfilt(sos, x, axis=1)
        b, a = iirnotch(50.0, 30.0, fs=FS)
        x = sosfiltfilt(tf2sos(b, a), x, axis=1)
        x = resample_poly(x, 2, 5, axis=1).astype(np.float32)      # 500 → 200
        L = int(WIN_S * FS_TGT)
        n = min(NW, x.shape[1] // L)
        if n == 0:
            return {"sid": sid, "error": "too short"}
        W = np.stack([x[:, i * L:(i + 1) * L] for i in range(n)]).astype(np.float16)
        f = Path(dump_dir) / f"{sid}_15s.npy"
        np.save(f, W)
        return {"sid": sid, "nwin": n, "win_file": str(f)}
    except Exception as e:  # noqa: BLE001
        return {"sid": sid, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dump = out / "wins"
    dump.mkdir(exist_ok=True)

    ref = np.load("runs/exp116-tdbrain-official-20261113/features.npz", allow_pickle=True)
    ids = [str(x) for x in ref["ids"]]
    y_sub = np.asarray(ref["y"]).astype(int)
    from sklearn.model_selection import train_test_split
    tr_idx, te_idx = train_test_split(np.arange(len(ids)), test_size=0.3,
                                      stratify=y_sub, random_state=20261113)
    split = np.array(["train"] * len(ids))
    split[te_idx] = "test"

    todo = ids[:args.limit] if args.limit else ids
    ok = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, (sid, str(dump))): sid for sid in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r.get("win_file"):
                ok.append(r)
            if k % 100 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} ok={len(ok)}", flush=True)
    by_sid = {r["sid"]: r for r in ok}
    keep = [i for i, sid in enumerate(ids) if sid in by_sid]

    win_files, nwin, ys, units, splits, groups = [], [], [], [], [], []
    for k, i in enumerate(keep):
        sid = ids[i]
        r = by_sid[sid]
        win_files.append(r["win_file"]); nwin.append(r["nwin"])
        ys.append(np.full(r["nwin"], y_sub[i], dtype=np.int64))
        units.append(np.full(r["nwin"], k, dtype=np.int64))
        splits.append(np.array([split[i]]))
        groups.append(np.array([sid]))
    y = np.concatenate(ys); unit = np.concatenate(units)
    sp = np.concatenate(splits); gp = np.concatenate(groups)
    np.savez_compressed(out / "index.npz", y=y, unit=unit, split=sp[unit], group=gp[unit],
                        file_win_files=np.array(win_files), file_nwin=np.array(nwin),
                        file_split=sp, file_group=gp)
    summary = {
        "dataset": "TDBrain V3.1 restEC", "label": "口径 C：MDD vs non-MDD", "n_classes": 2,
        "protocol": "26 EEG, 0.5-45 Hz+notch50, 500->200 Hz, 10 s x12 windows",
        "split": "subject-level 70/30 stratified, seed 20261113 (user-authorized test 2026-11-19)",
        "n_subjects": len(keep), "n_errors": len(todo) - len(keep), "n_windows": int(len(y)),
        "split_subjects": {s: int((sp == s).sum()) for s in ("train", "test")},
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "errors": [r.get("error") for r in (by_sid and []) ] or [],
    }
    summary["errors"] = [{"sid": s, "error": "load failed"} for s in todo if s not in by_sid][:10]
    (out / "windows.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n_subjects", "n_windows", "split_subjects")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
