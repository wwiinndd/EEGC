#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""faced_trial_feats.py — FACED trial 级特征/标签试点（只用 dev 被试）。

FACED（2026-11-12 审计，未参与任何既有实验）：
  - `Processed_data/subXXX.pkl`：(28 trial, 32 ch, 7500) @250 Hz，30 s/tr；
  - `Data/subXXX/After_remarks.mat`：28 次报告，`score` 12 项，顺序
    joy/tenderness/inspiration/amusement/anger/disgust/fear/sadness/arousal/valence/familiarity/liking；
    `vid` 是 video index（1–28），EEG 已按 video index 1..28 排列；
  - 通道顺序（预处理后，cohort 2）：Fp1,Fp2,Fz,F3,F4,F7,F8,... → F3=3,F4=4,F7=5,F8=6（0-based）。

本工具只做试点/开发，不写预注册结论；测试被试在正式预注册前不得读。
标签：>3.5 → 1，<3.5 → 0，==3.5 排除（0–7 连续评分）。
特征：30 s × 5 频带 log power 通道均值 + DASM(α F4−F3) + RASM(β F8−F7) = 7 维；
分类器：logreg(balanced, C=1)，LOSO（试点范围内）。

用法：
  .venv-analysis/bin/python tools/faced_trial_feats.py --dim valence --subjects 0-19 \
      --out runs/exp061-faced-pilot-20261112-1615
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs  # noqa: E402

SFREQ = 250
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
BAND_INDEX = {"delta": 0, "theta": 1, "alpha": 2, "beta": 3, "gamma": 4}
CH = {"F3": 3, "F4": 4, "F7": 5, "F8": 6}
ITEM = {"arousal": 8, "valence": 9}


def parse_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load_subject(sub_id: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    base = Path("/home/argonaut/DataDisk/Emotion/FACED")
    X = np.asarray(pickle.load(open(base / f"Processed_data/sub{sub_id:03d}.pkl", "rb")), dtype=np.float64)
    if X.shape != (28, 32, 7500):
        raise SystemExit(f"sub{sub_id:03d} 形状异常：{X.shape}")
    m = loadmat(base / f"Data/sub{sub_id:03d}/After_remarks.mat")
    a = m["After_remark"]
    scores = np.zeros((28, 12), dtype=np.float64)
    for pres in range(28):
        score = np.asarray(a[pres]["score"][0]).ravel()
        vid = int(np.asarray(a[pres]["vid"][0]).ravel()[0])
        if len(score) != 12 or not (1 <= vid <= 28):
            raise SystemExit(f"sub{sub_id:03d} 第 {pres} 次报告异常")
        scores[vid - 1] = score  # 对齐到 video index（EEG 的顺序）
    return X, {"valence": scores[:, ITEM["valence"]], "arousal": scores[:, ITEM["arousal"]]}


def features(X: np.ndarray) -> np.ndarray:
    per_ch = []
    for band in BANDS:
        per_ch.append(np.log(np.var(bandpass_epochs(X, SFREQ, band), axis=-1) + 1e-12))
    per_ch = np.stack(per_ch, axis=1)  # (28, 5, 32)
    band_mean = per_ch.mean(axis=2)
    dasm = per_ch[:, BAND_INDEX["alpha"], CH["F4"]] - per_ch[:, BAND_INDEX["alpha"], CH["F3"]]
    rasm = per_ch[:, BAND_INDEX["beta"], CH["F8"]] - per_ch[:, BAND_INDEX["beta"], CH["F7"]]
    return np.concatenate([band_mean, dasm[:, None], rasm[:, None]], axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FACED trial 级试点（dev 被试）")
    ap.add_argument("--dim", choices=("valence", "arousal"), required=True)
    ap.add_argument("--subjects", default="0-19", help="sub 编号范围，如 0-19 或 0,2,4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    ids = parse_range(args.subjects)
    Fs, ys, subj = [], [], []
    for sid in ids:
        X, ratings = load_subject(sid)
        r = ratings[args.dim]
        y = np.where(r > 3.5, 1, np.where(r < 3.5, 0, -1))
        keep = y >= 0
        Fs.append(features(X)[keep])
        ys.append(y[keep])
        subj.extend([f"sub{sid:03d}"] * int(keep.sum()))
        print(f"  sub{sid:03d}: n={int(keep.sum())} pos={int((y[keep] == 1).sum())} neg={int((y[keep] == 0).sum())}", file=sys.stderr)

    F = np.concatenate(Fs)
    y = np.concatenate(ys)
    subj = np.asarray(subj)
    pred = np.empty(len(y), dtype=int)
    per_subject = {}
    for s in sorted(set(subj.tolist())):
        te = subj == s
        tr = ~te
        if len(set(y[tr].tolist())) < 2:
            pred[te] = 0
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        clf.fit(F[tr], y[tr])
        pred[te] = clf.predict(F[te])
        per_subject[s] = {
            "n": int(te.sum()),
            "ba": float(balanced_accuracy_score(y[te], pred[te])) if len(set(y[te].tolist())) == 2 else None,
        }
    pooled = float(balanced_accuracy_score(y, pred))
    per = [v["ba"] for v in per_subject.values() if v["ba"] is not None]
    result = {
        "schema": "faced_trial_pilot/v1",
        "dim": args.dim,
        "subjects": [f"sub{i:03d}" for i in ids],
        "n_subjects": len(ids),
        "n_trials": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "pooled_ba": pooled,
        "per_subject_ba_mean": float(np.mean(per)) if per else None,
        "per_subject_ba_std": float(np.std(per)) if per else None,
        "per_subject": per_subject,
        "note": "试点/开发用；测试被试未参与；不得当作预注册结论",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"faced_pilot_{args.dim}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    mean = result["per_subject_ba_mean"]
    mean_s = "null" if mean is None else f"{mean:.4f}"
    print(f"SUMMARY: {args.dim} pooled BA={pooled:.4f} n={len(y)} subjects={len(ids)} per-subj {mean_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
