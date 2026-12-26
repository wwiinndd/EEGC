#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_windows_tdbrain_b.py — TDBrain「口径 B」（HEALTHY vs 其他诊断）窗导出。

读 data/imports/tdbrain/participants.csv 的 indication；每被试取 restEC BDF，26 导，
500→200 Hz，10 s 不重叠窗（≤60/人），被试级 70/30 分层切 train/val（test 不动）。
输出 <out>/<sid>.npy (n,26,2000) float16 + index.npz
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.tdbrain_rf import BASE, CH, FS  # noqa: E402
from scipy.signal import resample_poly

WIN = 2000   # 10 s @200 Hz
MAXW = 60


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default="data/imports/tdbrain/participants.csv")
    ap.add_argument("--base", default=None)
    a = ap.parse_args(argv)
    base = Path(a.base) if a.base else BASE
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files, nwin, ys, units, sp, gp, seen = [], [], [], [], [], [], set()
    for r in rows:
        ind = r["indication"].strip()
        if ind in ("", "nan", "UNKNOWN"): continue
        sid = r["TDBRAIN_ID"]
        if sid in seen: continue
        fs = list((base / sid / "ses-1" / "eeg").glob("*_task-restEC_eeg.bdf"))
        if not fs: continue
        seen.add(sid)
        import mne
        raw = mne.io.read_raw_bdf(str(fs[0]), preload=True, verbose="ERROR")
        names = raw.ch_names
        idx = [names.index(c) for c in CH if c in names]
        if len(idx) < len(CH): continue
        x = raw.get_data()[idx].astype(np.float32)
        raw.close()
        x = resample_poly(x, 2, 5, axis=-1)      # 500 → 200
        n = min(x.shape[1] // WIN, MAXW)
        if n == 0: continue
        xs = x[:, :n * WIN].reshape(len(CH), n, WIN).transpose(1, 0, 2).astype(np.float16)
        f = out / f"{sid}.npy"; np.save(f, xs)
        files.append(str(f)); nwin.append(n)
        ys.append(np.full(n, 0 if ind.upper() == "HEALTHY" else 1, dtype=np.int64))
        units.append(np.full(n, len(files) - 1, dtype=np.int64))
        sp.append(np.array(["train"]))
        gp.append(np.array([sid]))
        if len(files) % 30 == 0: print(" ", len(files), flush=True)
    y = np.concatenate(ys); unit = np.concatenate(units)
    # 被试级 70/30 分层
    rng = np.random.RandomState(20261120)
    ysub = np.array([y[unit == i][0] for i in range(len(files))])
    tr_idx, va_idx = [], []
    for c in (0, 1):
        ii = np.where(ysub == c)[0]; rng.shuffle(ii)
        k = int(round(len(ii) * 0.3)); va_idx += ii[:k].tolist(); tr_idx += ii[k:].tolist()
    spv = np.array(["train"] * len(files)); spv[va_idx] = "val"
    np.savez_compressed(out / "index.npz", y=y, unit=unit, split=spv[unit],
                        group=np.concatenate([g for g in gp])[unit],
                        file_win_files=np.array(files), file_nwin=np.array(nwin),
                        file_split=spv, file_group=np.array([g[0] for g in gp]))
    print(json.dumps({"subjects": len(files), "windows": int(len(y)),
                      "healthy": int((ysub == 0).sum()),
                      "val_subjects": len(va_idx)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
