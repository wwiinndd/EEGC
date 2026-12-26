#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_baseline.py — TUAB 2 类异常检测的最小可复现基线（与 Uni-NTFM 对齐用）。

数据：Temple University Hospital Abnormal EEG Corpus（本地 157G EDF）。
  - train: 2,717 个 recording（abnormal 1,346 / normal 1,371）
  - eval : 276 个 recording（abnormal 126 / normal 150）
  - 每个 EDF 约 20 min，36 通道；取 23 个标准 EEG 导：
    FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 A1 A2 FZ CZ PZ T1 T2

协议（**不是** Uni-NTFM 的协议，报告时必须写清）：
  - 每个 recording 均匀取 6 个 10 s 非重叠窗；
  - 每窗每导用 Welch PSD 积分出 5 个频带（1–4/4–8/8–13/13–30/30–45 Hz）的 log power；
  - 特征 = 23 导 × 5 频带 = 115 维；
  - 分类器 = StandardScaler + LogisticRegression(class_weight=balanced, C=1)；
  - 训练用官方 train（window 级），评估用官方 eval：
    (a) window 级 BA/AUC；(b) recording 级：对 6 个窗的概率取均值再判类。

用法：
  .venv-analysis/bin/python tools/tuab_baseline.py --out runs/exp063-tuab-... --limit-train 200 --limit-eval 100
  .venv-analysis/bin/python tools/tuab_baseline.py --out runs/exp063-tuab-... --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import edfio
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
EDF_ROOT = Path("/home/argonaut/DataDisk/Abnormal/TUAB/edf")
CHANNELS = [
    "EEG FP1-REF", "EEG FP2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF",
    "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF", "EEG F7-REF", "EEG F8-REF",
    "EEG T3-REF", "EEG T4-REF", "EEG T5-REF", "EEG T6-REF", "EEG A1-REF", "EEG A2-REF",
    "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF", "EEG T1-REF", "EEG T2-REF",
]
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SEG_S = 10.0


def bandpower_features(signals: np.ndarray, fs: float, nwin: int) -> np.ndarray:
    """signals: (23, T) → (nwin, 115)。均匀取 nwin 个 10 s 窗。"""
    n_ch, n_t = signals.shape
    seg = int(round(SEG_S * fs))
    if n_t < seg:
        raise ValueError("too short")
    starts = np.linspace(0, n_t - seg, nwin).astype(int)
    segs = np.stack([signals[:, s:s + seg] for s in starts], axis=0)  # (nwin,23,seg)
    freqs, psd = welch(segs, fs=fs, nperseg=min(1024, seg), noverlap=min(512, seg // 2), axis=-1)
    feats = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        feats.append(np.log10(psd[..., m].mean(axis=-1) + 1e-12))  # (nwin,23)
    return np.stack(feats, axis=1).reshape(len(starts), n_ch * len(BANDS))


def read_one(args: tuple[str, str, int]) -> dict | None:
    path, normalize, nwin = args
    try:
        edf = edfio.read_edf(path)
        lookup = {s.label: s for s in edf.signals}
        missing = [c for c in CHANNELS if c not in lookup]
        if missing:
            return {"path": path, "error": f"missing channels {missing[:3]}"}
        fs = float(lookup[CHANNELS[0]].sampling_frequency)
        sig = np.stack([np.asarray(lookup[c].data, dtype=np.float64) for c in CHANNELS], axis=0)
        if not np.isfinite(sig).all():
            sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        if normalize == "recording":
            # E3：用该 recording 自己的无标签统计量逐导 z-score（不碰标签）
            sig = (sig - sig.mean(axis=1, keepdims=True)) / (sig.std(axis=1, keepdims=True) + 1e-6)
        X = bandpower_features(sig, fs, nwin)
        return {"path": path, "X": X, "fs": fs}
    except Exception as exc:  # noqa: BLE001 - 单文件失败不应中断全量
        return {"path": path, "error": repr(exc)}


def discover(split: str, limit: int | None) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for cls, label in (("normal", 0), ("abnormal", 1)):
        files = sorted((EDF_ROOT / split / cls).rglob("*.edf"))
        if limit is not None:
            files = files[:limit]
        out.extend((str(f), label) for f in files)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TUAB 2 类异常检测基线")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=None, help="每类最多 N 个 train recording（调试）")
    ap.add_argument("--limit-eval", type=int, default=None, help="每类最多 N 个 eval recording（调试）")
    ap.add_argument("--normalize", choices=("none", "recording"), default="none",
                    help="none = B baseline；recording = E3 逐 recording 无标签归一化")
    ap.add_argument("--cache", default=None, help="把逐窗特征保存为 npz（供 R/F 复用）")
    ap.add_argument("--cache-only", action="store_true", help="只缓存特征，不训练/评估")
    ap.add_argument("--windows", type=int, default=6, help="每个 recording 取多少个 10 s 窗")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_items = discover("train", args.limit_train)
    eval_items = discover("eval", args.limit_eval)
    print(f"train recordings={len(train_items)} eval recordings={len(eval_items)}", file=sys.stderr)

    def collect(items, split):
        Xs, ys, recs, errors = [], [], [], []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (res, (path, label)) in enumerate(zip(ex.map(read_one, [(p, args.normalize, args.windows) for p, _ in items]), items), 1):
                if res is None or "error" in res:
                    errors.append({"path": path, "error": (res or {}).get("error", "unknown")})
                    continue
                Xs.append(res["X"])
                ys.append(np.full(len(res["X"]), label, dtype=int))
                recs.extend([path] * len(res["X"]))
                if i % 200 == 0:
                    print(f"  {split} {i}/{len(items)}", file=sys.stderr)
        if not Xs:
            raise SystemExit(f"{split}: 没有可用数据（errors={len(errors)}）")
        return np.concatenate(Xs), np.concatenate(ys), np.asarray(recs), errors

    Xtr, ytr, rtr, err_tr = collect(train_items, "train")
    Xte, yte, rte, err_te = collect(eval_items, "eval")

    if args.cache:
        cache_path = Path(args.cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            Xtr=Xtr.astype(np.float32), ytr=ytr, rtr=rtr,
            Xte=Xte.astype(np.float32), yte=yte, rte=rte,
        )
        print(f"cached features: {cache_path}  train={Xtr.shape} eval={Xte.shape}", file=sys.stderr)

    if args.cache_only:
        print(f"SUMMARY: cache-only train={Xtr.shape} eval={Xte.shape} errors={len(err_tr)}/{len(err_te)}")
        return 0

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    )
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)

    # recording-level: mean prob over windows
    rec_prob = {}
    for r, p in zip(rte, prob):
        rec_prob.setdefault(r, []).append(p)
    rec_true = {r: int(yte[np.where(rte == r)[0][0]]) for r in rec_prob}
    rec_pred = {r: int(np.mean(v) >= 0.5) for r, v in rec_prob.items()}
    y_rec = [rec_true[r] for r in rec_prob]
    p_rec = [rec_pred[r] for r in rec_prob]
    prob_rec = [float(np.mean(rec_prob[r])) for r in rec_prob]

    result = {
        "schema": "tuab_baseline/v1",
        "arm": "B" if args.normalize == "none" else "E3",
        "arm_name": "bandpower+logreg baseline（不是 R/F/L 三臂之一）" if args.normalize == "none"
                   else "E3 逐 recording 无标签归一化 + bandpower/logreg",
        "normalization": args.normalize,
        "tier": "E2-like cross-patient（训练/测试病人不重叠；目标病人 0 标签）"
                if args.normalize == "none" else "E3（目标 recording 无标签归一化；目标病人 0 标签）",
        "labels": {
            "used_source": True,
            "used_target": 0,
            "used_target_unit": "none",
            "selection_used_target": False,
            "test_used_for_selection": False,
            "transductive_features": args.normalize != "none",
        },
        "protocol": {
            "channels": CHANNELS,
            "n_channels": len(CHANNELS),
            "window_s": SEG_S,
            "windows_per_recording": 6,
            "bands_hz": BANDS,
            "features": "23 channels × 5 band log power (Welch)",
            "classifier": "StandardScaler + LogisticRegression(balanced, C=1)",
            "train_split": "official train",
            "eval_split": "official eval",
        },
        "data": {
            "n_train_recordings": len({r for r in rtr}),
            "n_eval_recordings": len(rec_prob),
            "n_train_windows": int(len(ytr)),
            "n_eval_windows": int(len(yte)),
            "errors": {"train": len(err_tr), "eval": len(err_te)},
        },
        "window_level": {
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
            "auc": float(roc_auc_score(yte, prob)),
            "recall_normal": float(recall_score(yte, pred, pos_label=0)),
            "recall_abnormal": float(recall_score(yte, pred, pos_label=1)),
        },
        "recording_level": {
            "balanced_accuracy": float(balanced_accuracy_score(y_rec, p_rec)),
            "auc": float(roc_auc_score(y_rec, prob_rec)),
            "recall_normal": float(recall_score(y_rec, p_rec, pos_label=0)),
            "recall_abnormal": float(recall_score(y_rec, p_rec, pos_label=1)),
            "n_recordings": len(y_rec),
        },
        "notes": [
            "本地 TUAB 协议与 Uni-NTFM/BIOT 不完全相同（窗口、通道、重采样、聚合均可能不同）",
            "结果只用于同一协议内的横向比较；不要直接把 81.97/78.44 当同条件基线",
        ],
    }
    (out / "tuab_baseline.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"SUMMARY: recording BA={result['recording_level']['balanced_accuracy']:.4f} "
        f"AUC={result['recording_level']['auc']:.4f} | window BA={result['window_level']['balanced_accuracy']:.4f} "
        f"AUC={result['window_level']['auc']:.4f} | errors train/eval={len(err_tr)}/{len(err_te)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
