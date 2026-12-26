#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""l_features.py — 臂 L 的固定逐 trial 特征表。

每通道：5 个频带 log variance + 全带 log variance = 6 维；C 通道 = 6C 维（3 通道=18，15 通道=90）。
fit-free、无标签、无训练统计量；仅供 L prompt。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dataset_meta import resolve_sfreq
from subset_any import load_subset_any
from primitives import bandpass_epochs

BANDS = [
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 data/dataset_task_map.yaml 读取（缺字段则报错，不回退 250）")
    ap.add_argument("--channels", default=None, help="逗号分隔；省略时 3 通道用 C3,Cz,C4，否则 ch00..")
    args = ap.parse_args(argv)

    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    m, X, y_str, subjects, sessions, trial_ids, idx = load_subset_any(Path(args.manifest))
    n_ch = int(X.shape[1])
    if args.channels:
        channels = [c.strip() for c in args.channels.split(",") if c.strip()]
        if len(channels) != n_ch:
            raise SystemExit(f"--channels 数量 {len(channels)} 与数据通道数 {n_ch} 不一致")
    elif n_ch == 3:
        channels = ["C3", "Cz", "C4"]
    else:
        channels = [f"ch{i:02d}" for i in range(n_ch)]
    features = []
    names = []
    for ci, ch in enumerate(channels):
        for band, lo, hi in BANDS:
            filtered = bandpass_epochs(X[:, ci:ci+1, :], sfreq, (lo, hi))
            features.append(np.log(np.var(filtered[:, 0, :], axis=-1) + 1e-12))
            names.append(f"{ch}_{band}_logpower")
        features.append(np.log(np.var(X[:, ci, :], axis=-1) + 1e-12))
        names.append(f"{ch}_broadband_logvar")
    F = np.stack(features, axis=1)
    expected = len(channels) * (len(BANDS) + 1)
    if F.shape[1] != expected:
        raise SystemExit(f"feature shape 错误: {F.shape}, expected {expected}")
    meta = {
        "schema": "l_features/v1",
        "manifest": str(Path(args.manifest)),
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "transform": "bandpass(logvar) + broadband(logvar); fit-free",
        "sfreq": sfreq,
        "sfreq_source": sfreq_source,
        "channels": channels,
        "bands": [{"name": n, "low_hz": lo, "high_hz": hi} for n, lo, hi in BANDS],
        "feature_names": names,
        "n_features": len(names),
        "n_trials": int(F.shape[0]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for i, tid in enumerate(trial_ids):
            fh.write(json.dumps({
                "trial_id": str(tid),
                "subject_id": str(subjects[i]),
                "session": str(sessions[i]),
                "feature_names": names,
                "features": [float(v) for v in F[i]],
            }, ensure_ascii=False) + "\n")
    meta_path = out.with_suffix(".meta.json")
    meta["feature_table_sha256"] = sha256_file(out)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({F.shape[0]} x {F.shape[1]}) and {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
