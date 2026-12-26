#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_filter_dev.py — BCIC-IV-2a 滤波带宽对照（用户 2026-11-18 授权可评 test）。

问题：REVE 用 0.5–99.5 Hz（[2,6] s、200 Hz、EA）；我们 CSBrain 对齐协议用 0.3–40 Hz。
换滤波是否会改善 BCIC？本脚本对 7 个**预先写死**的滤波/口径做两阶段评估：
  - 训练 A01–A05；val A06–A07；**test A08–A09（已复用多次，本次为用户授权的 exploratory 评分）**；
  - 特征固定 = bp110 ⊕ tan5（与 `bcic2a_csbrain_protocol.py` 同族）；分类器 LDA；
  - 口径：{无 EA, EA}；trial 删除：{CSBrain 删 96, REVE 不删}；
  - **freeze 阶段只写预测与 sha256，不读 test 标签；score 阶段才读标签**。

预注册候选（写死，不按 test 调）：
  F1 0.3–40  删96  无EA
  F2 0.3–40  删96  EA
  F3 0.3–40  不删  EA
  F4 0.5–99.5 不删 EA   ← REVE 口径
  F5 0.5–99.5 不删 无EA
  F6 0.5–45  不删  EA
  F7 8–30    不删  EA

用法：
  `.venv/bin/python tools/bcic2a_filter_dev.py freeze --out runs/<rid>`
  `.venv/bin/python tools/bcic2a_filter_dev.py score  --out runs/<rid>`
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bcic2a_csbrain_protocol import (BANDS, CLASSES, DROP, FS, FS_SRC, block_cov,
                                     features, tangent)

BASE = Path('/home/argonaut/DataDisk/Action/BNCI2014_001')
VARIANTS = [
    ("F1_0.3-40_drop_noEA", (0.3, 40.0), True, False),
    ("F2_0.3-40_drop_EA", (0.3, 40.0), True, True),
    ("F3_0.3-40_nodrop_EA", (0.3, 40.0), False, True),
    ("F4_0.5-99.5_nodrop_EA", (0.5, 99.5), False, True),
    ("F5_0.5-99.5_nodrop_noEA", (0.5, 99.5), False, False),
    ("F6_0.5-45_nodrop_EA", (0.5, 45.0), False, True),
    ("F7_8-30_nodrop_EA", (8.0, 30.0), False, True),
]
TRAIN, VAL, TEST = ['1', '2', '3', '4', '5'], ['6', '7'], ['8', '9']


def canon(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_meta():
    X = np.load(BASE / 'X.npy').astype(np.float64)
    y = np.load(BASE / 'labels.npy')
    rows = list(csv.DictReader(open(BASE / 'meta.csv')))
    assert len(rows) == len(X) == 5184
    subj = np.array([r['subject'] for r in rows])
    sess = np.array([r['session'] for r in rows])
    run = np.array([r['run'] for r in rows])
    drop = np.array([(s, ss, rr) in DROP for s, ss, rr in zip(subj, sess, run)])
    yv = np.array([CLASSES.index(v) for v in y])
    return X, yv, subj, drop


def preprocess(X: np.ndarray, band) -> np.ndarray:
    X = X - X.mean(axis=-1, keepdims=True)
    sos = butter(5, [band[0], band[1]], btype='bandpass', fs=FS_SRC, output='sos')
    X = sosfiltfilt(sos, X, axis=-1)
    return resample(X[:, :, :1000], 800, axis=-1)


def ea(X: np.ndarray, subj: np.ndarray) -> np.ndarray:
    """逐被试 EA（用该被试自己的无标签 trial）。"""
    out = X.copy()
    for s in np.unique(subj):
        m = subj == s
        C = block_cov(X[m]).mean(axis=0)
        w, v = np.linalg.eigh(C)
        W = (v * np.clip(w, 1e-12, None) ** -0.5) @ v.T
        out[m] = np.einsum('cd,ndt->nct', W, X[m])
    return out


def feats(X: np.ndarray) -> np.ndarray:
    f = features(X)
    return f['bp_tan']


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'score'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y, subj, drop = load_meta()
    if args.cmd == 'freeze':
        # 只取训练标签；val/test 标签不参与
        tr_idx = np.where(np.isin(subj, TRAIN) & ~drop)[0]
        va_idx = np.where(np.isin(subj, VAL))[0]
        te_idx = np.where(np.isin(subj, TEST))[0]
        ytr = y[tr_idx]
        preds = {}
        for name, band, use_drop, use_ea in VARIANTS:
            sel = ~drop if use_drop else np.ones(len(X), bool)
            tr = np.where(np.isin(subj, TRAIN) & sel)[0]
            va = np.where(np.isin(subj, VAL) & sel)[0]
            te = np.where(np.isin(subj, TEST) & sel)[0]
            Xp = preprocess(X, band)
            if use_ea:
                Xp = ea(Xp, subj)
            F = feats(Xp)
            mdl = make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
            mdl.fit(F[tr], y[tr])
            preds[name] = {"val": {str(i): int(mdl.predict(F[i:i + 1])[0]) for i in va},
                           "test": {str(i): int(mdl.predict(F[i:i + 1])[0]) for i in te}}
            print(f"{name}: train {len(tr)} / val {len(va)} / test {len(te)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        pb = canon(preds)
        (out / 'predictions_frozen.json').write_bytes(
            json.dumps(preds, ensure_ascii=False, indent=1, sort_keys=True).encode())
        fz = {"schema": "bcic2a_filter_freeze/v1",
              "predictions_sha256": sha(pb),
              "variants": [v[0] for v in VARIANTS],
              "train": "A01-A05", "val": "A06-A07", "test": "A08-A09（已复用，用户授权 exploratory）",
              "note": "freeze 阶段未读 val/test 标签；score 阶段先校验 sha256"}
        (out / 'freeze.json').write_text(json.dumps(fz, ensure_ascii=False, indent=1) + "\n")
        print("sha256", fz['predictions_sha256'], flush=True)
        return 0

    # score
    fz = json.loads((out / 'freeze.json').read_text())
    preds = json.loads((out / 'predictions_frozen.json').read_text())
    assert sha(canon(preds)) == fz['predictions_sha256'], "sha256 mismatch"
    res = {}
    for name, d in preds.items():
        row = {}
        for split in ('val', 'test'):
            idx = np.array([int(k) for k in d[split]])
            p = np.array([d[split][k] for k in d[split]])
            yy = y[idx]
            rec = recall_score(yy, p, labels=list(range(4)), average=None, zero_division=0)
            row[split] = {"n": int(len(yy)), "ba": float(balanced_accuracy_score(yy, p)),
                          "kappa": float(cohen_kappa_score(yy, p)),
                          "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(4)}}
        res[name] = row
        print(f"{name:26s} val {row['val']['ba']:.4f} test {row['test']['ba']:.4f}",
              flush=True)
    res["_meta"] = {"predictions_sha256": fz['predictions_sha256'],
                    "test_status": "reused (user-authorized 2026-11-18)",
                    "scope": "BCIC filter-band exploratory; test 非盲测"}
    (out / 'scores.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print("wrote", out / 'scores.json', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
