#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_seed_sample.py — SEED 200 条分层样本的确定性 baseline。

输入：`seed_sample/v1`（build_seed_sample.py 产物）+ Preprocessed_EEG。
特征：每个 1 s 段、每导 5 个频带 log variance（62×5=310 维），fit-free。
模型：LDA（shrinkage=auto），**被试级 LOSO**（11 G-dev 被试，10 训练 / 1 测试）。
输出：predictions.jsonl + metrics.json + metrics.md。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from primitives import bandpass_epochs  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402

BANDS = [("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0),
         ("beta", 13.0, 30.0), ("gamma", 30.0, 45.0)]
SFREQ = 200.0
LABEL_MAP = {1: "positive", 0: "neutral", -1: "negative"}


def balanced_accuracy(y_true, y_pred):
    vals = []
    for c in np.unique(y_true):
        m = y_true == c
        vals.append(float(np.mean(y_pred[m] == c)))
    return float(np.mean(vals))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SEED 200 样本 baseline")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--eeg-dir", default="/home/argonaut/DataDisk/Emotion/SEED dataset/Preprocessed_EEG")
    ap.add_argument("--labels", default="/home/argonaut/DataDisk/Emotion/SEED dataset/label.mat")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    from scipy.io import loadmat
    sample_doc = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    label_vec = [int(x) for x in np.asarray(loadmat(args.labels)["label"]).ravel()]
    eeg_dir = Path(args.eeg_dir)
    cache: dict[str, dict] = {}
    rows = []
    for tid in sample_doc["trial_ids"]:
        sid, session, trial_s, seg_s = tid.split(":")
        trial = int(trial_s[1:])
        seg = int(seg_s[1:])
        path = eeg_dir / f"{session}.mat"
        if session not in cache:
            cache[session] = loadmat(path)
        doc = cache[session]
        keys = [k for k in doc if not k.startswith("__") and k.endswith(f"_eeg{trial}")]
        if len(keys) != 1:
            raise SystemExit(f"{path} trial {trial} 键异常：{keys}")
        arr = np.asarray(doc[keys[0]], dtype=np.float64)
        seg_arr = arr[:, seg * 200:(seg + 1) * 200]
        if seg_arr.shape[1] != 200:
            raise SystemExit(f"{tid} 段长度异常：{seg_arr.shape}")
        feats = []
        for _, lo, hi in BANDS:
            f = bandpass_epochs(seg_arr[None, :, :], SFREQ, (lo, hi))
            feats.append(np.log(np.var(f[0], axis=-1) + 1e-12))
        rows.append({
            "trial_id": tid,
            "subject_id": sid,
            "session": session,
            "y_true": LABEL_MAP[label_vec[trial - 1]],
            "features": np.concatenate(feats),
        })

    subjects = sorted({r["subject_id"] for r in rows})
    labels = ["negative", "neutral", "positive"]
    c2i = {c: i for i, c in enumerate(labels)}
    preds = []
    for test in subjects:
        train = [r for r in rows if r["subject_id"] != test]
        held = [r for r in rows if r["subject_id"] == test]
        Xtr = np.stack([r["features"] for r in train]); ytr = np.asarray([c2i[r["y_true"]] for r in train])
        Xte = np.stack([r["features"] for r in held]); yte = np.asarray([c2i[r["y_true"]] for r in held])
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(Xtr, ytr)
        yp = clf.predict(Xte)
        for r, ypi in zip(held, yp):
            preds.append({
                "trial_id": r["trial_id"], "subject_id": r["subject_id"], "session": r["session"],
                "y_true": r["y_true"], "y_pred": labels[int(ypi)], "decided": True, "arm_id": "SEED-baseline",
            })

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")

    yt = np.asarray([c2i[p["y_true"]] for p in preds])
    yp = np.asarray([c2i[p["y_pred"]] for p in preds])
    per_class = {}
    for k, c in enumerate(labels):
        m = yt == k
        per_class[c] = {"support": int(m.sum()), "recall": float(np.mean(yp[m] == k)) if m.any() else None}
    ba = balanced_accuracy(yt, yp)
    acc = float(np.mean(yt == yp))
    pred_dist = Counter(p["y_pred"] for p in preds)
    majority = max(Counter(p["y_true"] for p in preds).values()) / len(preds)
    metrics = {
        "schema": "seed_baseline/v1",
        "sample": str(args.sample),
        "n": len(preds),
        "n_subjects": len(subjects),
        "features": "62 channels x 5 band log-variance = 310",
        "classifier": "LDA(shrinkage=auto), subject-level LOSO",
        "balanced_accuracy": ba,
        "accuracy": acc,
        "majority_baseline": majority,
        "per_class": per_class,
        "prediction_distribution": dict(pred_dist),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# SEED 200 样本 baseline", "",
             f"n={len(preds)}；subjects={len(subjects)}；features=310；LDA shrinkage；subject LOSO", "",
             f"- BA **{ba:.4f}**；accuracy {acc:.4f}；majority baseline {majority:.4f}", "",
             "| class | support | recall |", "|---|---:|---:|"]
    for c, v in per_class.items():
        lines.append(f"| {c} | {v['support']} | {v['recall']:.4f} |")
    lines += ["", f"pred distribution: {dict(pred_dist)}"]
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: BA={ba:.4f} acc={acc:.4f} pred={dict(pred_dist)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
