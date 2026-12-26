#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""faced_dev_features.py — FACED dev 特征缓存 + 交叉被试评估（只碰 dev 被试）。

目的：在 FACED 的 **dev 被试**上开发/比较表示，**test 被试（sub041–060 + sub102–122）
在预注册冻结前不得读取**。

数据（2026-11-12 审计，见 `notes/faced-label-audit-2026-11-12.md`）：
  - `Processed_data/subXXX.pkl`：(28, 32, 7500) @250 Hz，30 s/trial；
  - `Data/subXXX/After_remarks.mat`：28 次报告；score 12 项，arousal=8，valence=9；
    `vid` 是 video index；EEG 已按 video index 排列；
  - 通道（预处理后顺序）：F3=3, F4=4, F7=5, F8=6（0-based）。

本工具做两件事：
  1. 逐被试算 1 s 段特征并缓存：5 频带 × 32 导 × 30 段 log power；
     再给 trial 级均值（bp160 / bp162 / bp7）；
  2. 在 dev 被试上跑 LOSO（E2）与逐被试 5 折（E0），比较三种表示。

任务：
  - valence / arousal：`>3.5 → 1`，`<3.5 → 0`，`==3.5` 排除；
  - emotion9：`Stimuli_info.xlsx` 的 Targeted Emotion（9 类）。

用法：
  .venv-analysis/bin/python tools/faced_dev_features.py \
      --subjects 0-40,61-101 --out runs/exp062-faced-dev-20261112-...
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs  # noqa: E402
from tools.ci_subject_bootstrap import arm_block  # noqa: E402

BASE = Path("/home/argonaut/DataDisk/Emotion/FACED")
SFREQ = 250
SEG = 250  # 1 s
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
BAND_INDEX = {"delta": 0, "theta": 1, "alpha": 2, "beta": 3, "gamma": 4}
CH = {"F3": 3, "F4": 4, "F7": 5, "F8": 6}
EMOTIONS = ["Anger", "Disgust", "Fear", "Sadness", "Amusement", "Inspiration", "Joy", "Tenderness", "Neutral"]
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


def video_emotion_map() -> dict[int, int]:
    # 优先读仓库内的映射（由 Stimuli_info.xlsx 生成），不依赖 /tmp
    mapping = ROOT / "data/imports/faced/video_emotions.json"
    out: dict[int, int] = {}
    if mapping.is_file():
        payload = json.loads(mapping.read_text(encoding="utf-8"))
        for vid, item in payload["videos"].items():
            emo = item["emotion"]
            if emo not in EMOTIONS and item.get("valence") == "Neutral":
                emo = "Neutral"  # 原表 neutral 单元格是符号，CSV 里显示为 '\'
            if emo not in EMOTIONS:
                raise SystemExit(f"未知情绪标签：{emo}")
            out[int(vid)] = EMOTIONS.index(emo)
    else:
        csv_path = Path("/tmp/Stimuli_info.csv")
        if not csv_path.is_file():
            raise SystemExit("缺少 data/imports/faced/video_emotions.json 或 /tmp/Stimuli_info.csv")
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    vid = int((row.get("Video index") or "").strip())
                except ValueError:
                    continue
                emo = (row.get("Targeted Emotion") or "").strip()
                if emo in EMOTIONS:
                    out[vid] = EMOTIONS.index(emo)
    if sorted(out) != list(range(1, 29)):
        raise SystemExit(f"Stimuli_info 视频映射不完整：{sorted(out)}")
    return out


def load_subject(sid: int, emo_map: dict[int, int]) -> dict:
    X = np.asarray(pickle.load(open(BASE / f"Processed_data/sub{sid:03d}.pkl", "rb")), dtype=np.float64)
    if X.shape != (28, 32, 7500):
        raise SystemExit(f"sub{sid:03d} 形状异常 {X.shape}")

    per_band = []
    for band in BANDS:
        filtered = bandpass_epochs(X, SFREQ, band)
        segs = filtered.reshape(28, 32, 30, SEG).transpose(0, 2, 1, 3)  # (28,30,32,250)
        per_band.append(np.log(np.var(segs, axis=-1) + 1e-12).mean(axis=1))  # (28,32)
    bp160 = np.stack(per_band, axis=1)  # (28,5,32)

    m = loadmat(BASE / f"Data/sub{sid:03d}/After_remarks.mat")
    a = m["After_remark"]
    scores = np.zeros((28, 12), dtype=np.float64)
    vids = np.zeros(28, dtype=int)
    for pres in range(28):
        score = np.asarray(a[pres]["score"][0]).ravel()
        vid = int(np.asarray(a[pres]["vid"][0]).ravel()[0])
        scores[vid - 1] = score
        vids[vid - 1] = vid
    return {
        "bp160": bp160.astype(np.float32),
        "valence": scores[:, ITEM["valence"]].astype(np.float32),
        "arousal": scores[:, ITEM["arousal"]].astype(np.float32),
        "emotion9": np.array([emo_map[v] for v in vids], dtype=np.int64),
    }


def variants(bp160: np.ndarray) -> dict[str, np.ndarray]:
    band_mean = bp160.mean(axis=2)  # (28,5)
    dasm = bp160[:, BAND_INDEX["alpha"], CH["F4"]] - bp160[:, BAND_INDEX["alpha"], CH["F3"]]
    rasm = bp160[:, BAND_INDEX["beta"], CH["F8"]] - bp160[:, BAND_INDEX["beta"], CH["F7"]]
    bp7 = np.concatenate([band_mean, dasm[:, None], rasm[:, None]], axis=1)
    bp162 = np.concatenate([bp160.reshape(len(bp160), -1), dasm[:, None], rasm[:, None]], axis=1)
    # 相对功率：每个导减去该导 5 频带均值（log ratio），去掉整体幅度/被试偏移
    bp160_rel = bp160 - bp160.mean(axis=1, keepdims=True)
    bp7_rel_bands = band_mean - band_mean.mean(axis=1, keepdims=True)
    bp7_rel = np.concatenate([bp7_rel_bands, dasm[:, None], rasm[:, None]], axis=1)
    return {
        "bp7": bp7,
        "bp160": bp160.reshape(len(bp160), -1),
        "bp162": bp162,
        "bp7_rel": bp7_rel,
        "bp160_rel": bp160_rel.reshape(len(bp160), -1),
    }


def labels_for(task: str, data: dict) -> tuple[np.ndarray, np.ndarray]:
    if task in ("valence", "arousal"):
        r = data[task]
        y = np.where(r > 3.5, 1, np.where(r < 3.5, 0, -1))
        return y, y >= 0
    return data["emotion9"], np.ones(28, dtype=bool)


def make_clf(n_classes: int, scaled: bool, clf_type: str = "logreg"):
    if clf_type == "lda":
        clf = LDA(solver="lsqr", shrinkage="auto")
    else:
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
    return make_pipeline(StandardScaler(), clf) if scaled else clf


def evaluate(feats: dict[str, np.ndarray], task: str, n_classes: int, scale: bool,
             clf_type: str = "logreg", e3: bool = False) -> dict:
    subjects = sorted(feats)
    labels = {s: labels_for(task, feats[s]) for s in subjects}
    F = {s: feats[s]["bp"][labels[s][1]] for s in subjects}
    y = {s: labels[s][0][labels[s][1]] for s in subjects}
    if e3:
        # E3：用目标被试自己的无标签特征做逐被试 z-score（每特征跨 trial）
        F = {s: (F[s] - F[s].mean(axis=0, keepdims=True)) / (F[s].std(axis=0, keepdims=True) + 1e-9)
             for s in subjects}
    subj = {s: np.array([s] * len(y[s])) for s in subjects}

    # E2 LOSO
    rows = []
    per_subject = {}
    for target in subjects:
        tr = [s for s in subjects if s != target]
        Xtr = np.concatenate([F[s] for s in tr])
        ytr = np.concatenate([y[s] for s in tr])
        clf = make_clf(n_classes, scale, clf_type)
        clf.fit(Xtr, ytr)
        pred = clf.predict(F[target])
        for i, (yt, yp) in enumerate(zip(y[target].tolist(), pred.tolist())):
            rows.append({"trial_id": f"{target}:t{i:02d}", "subject_id": target,
                         "y_true": int(yt), "y_pred": int(yp), "decided": True})
        per_subject[target] = {
            "n": len(y[target]),
            "ba": float(balanced_accuracy_score(y[target], pred))
            if len(set(y[target].tolist())) == n_classes else None,
        }
    pooled = float(balanced_accuracy_score([r["y_true"] for r in rows], [r["y_pred"] for r in rows]))
    boot = arm_block(rows, [str(i) for i in range(n_classes)], 2000, "20261112", f"{task}:{scale}")

    # E0 within-subject 5-fold（trial 级）
    e0 = []
    for s in subjects:
        yy = y[s]
        cnt = {c: int((yy == c).sum()) for c in set(yy.tolist())}
        if len(cnt) < 2:
            continue
        k = min(5, min(cnt.values()))
        if k < 2:
            continue
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=20261111)
        scores = []
        for tr_idx, te_idx in skf.split(F[s], yy):
            clf = make_clf(n_classes, scale, clf_type)
            if len(set(yy[tr_idx].tolist())) < 2:
                continue
            clf.fit(F[s][tr_idx], yy[tr_idx])
            scores.append(balanced_accuracy_score(yy[te_idx], clf.predict(F[s][te_idx])))
        if scores:
            e0.append(float(np.mean(scores)))

    return {
        "task": task,
        "n_classes": n_classes,
        "scaled": scale,
        "clf": clf_type,
        "e3": e3,
        "n_subjects": len(subjects),
        "n_trials": int(sum(len(y[s]) for s in subjects)),
        "pooled_ba": pooled,
        "ci95": boot["ci95"],
        "per_subject_mean": float(np.mean([v["ba"] for v in per_subject.values() if v["ba"] is not None])),
        "per_subject_std": float(np.std([v["ba"] for v in per_subject.values() if v["ba"] is not None])),
        "e0_mean": float(np.mean(e0)) if e0 else None,
        "per_subject": per_subject,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FACED dev 特征与交叉被试评估")
    ap.add_argument("--subjects", default="0-40,61-101", help="dev 被试编号（默认 82 人）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="valence,arousal,emotion9")
    ap.add_argument("--variants", default="bp7,bp160,bp162")
    ap.add_argument("--clf", choices=("logreg", "lda"), default="logreg")
    ap.add_argument("--e3", action="store_true", help="逐被试 z-score（E3，用目标无标签特征）")
    ap.add_argument("--force-features", action="store_true")
    args = ap.parse_args(argv)

    ids = parse_range(args.subjects)
    out = Path(args.out)
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    emo_map = video_emotion_map()

    data: dict[str, dict] = {}
    for i, sid in enumerate(ids):
        cache = feat_dir / f"sub{sid:03d}.npz"
        if cache.is_file() and not args.force_features:
            z = np.load(cache)
            data[f"sub{sid:03d}"] = {k: z[k] for k in z.files}
        else:
            d = load_subject(sid, emo_map)
            np.savez(cache, **d)
            data[f"sub{sid:03d}"] = d
        print(f"  [{i + 1:02d}/{len(ids)}] sub{sid:03d}", file=sys.stderr)

    results = []
    for task in [t for t in args.tasks.split(",") if t]:
        n_classes = 2 if task in ("valence", "arousal") else 9
        for name in [v for v in args.variants.split(",") if v]:
            feats = {s: {**data[s], "bp": variants(data[s]["bp160"])[name]} for s in data}
            scale = (not args.e3) and name not in ("bp7", "bp7_rel")
            print(f"评估 {task} / {name} (scale={scale}, clf={args.clf}, e3={args.e3}) …", file=sys.stderr)
            results.append({"variant": name, **evaluate(feats, task, n_classes, scale,
                                                         clf_type=args.clf, e3=args.e3)})

    payload = {
        "schema": "faced_dev_eval/v1",
        "subjects": [f"sub{i:03d}" for i in ids],
        "n_subjects": len(ids),
        "results": results,
        "note": "仅 dev 被试；test（sub041–060, sub102–122）未读取；不是预注册结论",
    }
    (out / "dev_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for r in results:
        print(f"SUMMARY {r['task']:9s} {r['variant']:6s} E2={r['pooled_ba']:.4f} "
              f"CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}] E0={r['e0_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
