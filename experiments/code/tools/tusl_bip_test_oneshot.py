#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_bip_test_oneshot.py — TUSL 预注册的一次性 test 评分（纵向双极 + 5 带 bp + SVM）。

严格按 `notes/preregistration-tusl-bipolar-2026-11-17.md` 执行：
  1. 从 `runs/exp203-tusl-patient-split-20261117/tusl_split.json` 读 train/val/test 患者名单；
  2. 用 **train ∪ val** 段拟合冻结 pipeline（双极 8 对 / 5 带 log bandpower / StandardScaler /
     SVC-RBF(C=3, gamma=scale, balanced)）；
  3. 对 test 段算概率与 argmax，**先把预测写成 predictions.jsonl 并冻结 sha256**；
  4. 冻结之后才读 test 标签并评分：BA（主）、Kappa、wF1、逐类 recall、混淆矩阵；
     CI：患者级 bootstrap（主，n=8 患者）+ 段级 bootstrap（仅分析层）。
`INV-035`：本脚本只允许跑一次；输出目录若已存在 `freeze.json` 则拒绝重跑。

用法：`.venv/bin/python tools/tusl_bip_test_oneshot.py --out runs/<rid>`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import BANDS, anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow  # noqa: E402

SPLIT_JSON = "runs/exp203-tusl-patient-split-20261117/tusl_split.json"
PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]
CLASSES = ["bckg", "slow", "seiz"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "freeze.json").exists():
        raise SystemExit("拒绝重跑：freeze.json 已存在（INV-035 一次性）")
    out.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(SPLIT_JSON).read_text(encoding="utf-8"))["split_seed_main"]
    tr_p = set(split["train_patients"]); va_p = set(split["val_patients"])
    te_p = set(split["test_patients"])
    print(f"patients train {len(tr_p)} val {len(va_p)} test {len(te_p)}", flush=True)

    X, y, pat = edf_segments(anns())
    B = np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)
    F = bandpow(B, BANDS).reshape(len(B), -1).astype(np.float64)
    m_tr = np.isin(pat, list(tr_p | va_p))
    m_te = np.isin(pat, list(te_p))
    print(f"segments train+val {int(m_tr.sum())} test {int(m_te.sum())}", flush=True)

    model = make_pipeline(StandardScaler(),
                          SVC(C=3.0, gamma="scale", class_weight="balanced",
                              probability=False))
    model.fit(F[m_tr], y[m_tr])
    d = model.decision_function(F[m_te])
    e = np.exp(d - d.max(axis=1, keepdims=True))
    prob = e / e.sum(axis=1, keepdims=True)
    pred = model.classes_[prob.argmax(1)]

    # ---- 冻结预测（先写、先算 hash，之后才碰标签）----
    rows = []
    for k, (p, pr) in enumerate(zip(pat[m_te], prob)):
        rows.append({"row": int(k), "patient": str(p),
                     "prob_bckg": float(pr[0]), "prob_slow": float(pr[1]),
                     "prob_seiz": float(pr[2]), "pred": int(model.classes_[pr.argmax()])})
    pred_p = out / "predictions.jsonl"
    pred_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                      encoding="utf-8")
    prov = {
        "predictions_sha256": sha256_file(pred_p),
        "script_sha256": sha256_file(Path(__file__)),
        "protocol_note": "notes/preregistration-tusl-bipolar-2026-11-17.md",
        "n_test_windows": int(m_te.sum()),
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "预测在读取 test 标签之前写盘并哈希；此后才评分",
    }
    (out / "freeze.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(f"frozen {prov['predictions_sha256'][:16]}… ({prov['n_test_windows']} 段)", flush=True)

    # ---- 冻结之后才读标签并评分 ----
    y_te = y[m_te]
    pat_te = pat[m_te]
    rec = recall_score(y_te, pred, labels=[0, 1, 2], average=None, zero_division=0)
    res = {
        "schema": "tusl_bip_test_oneshot/v1",
        "scope": "TUSL 预注册一次性 test（纵向双极 + 5 带 bp + SVM C=3）；预测已冻结后评分",
        "frozen": prov,
        "n_test": int(m_te.sum()), "n_train": int(m_tr.sum()),
        "metrics": {
            "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
            "cohen_kappa": float(cohen_kappa_score(y_te, pred)),
            "weighted_f1": float(f1_score(y_te, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)},
            "confusion_matrix": confusion_matrix(y_te, pred, labels=[0, 1, 2]).tolist(),
        },
        "class_counts_test": {CLASSES[k]: int((y_te == k).sum()) for k in range(3)},
        "dev_reference": {"fixed_rule": 0.7437912457912457,
                          "nested": 0.72337822671156,
                          "source": "runs/exp216-tusl-bip-20261117/tusl_bip.json"},
    }

    # 患者级 bootstrap（主 CI）：重抽 8 个患者
    rng = np.random.default_rng(0)
    pats = np.array(sorted(set(pat_te.tolist())))
    vals = []
    for _ in range(2000):
        pick = rng.choice(pats, size=len(pats), replace=True)
        idx = np.concatenate([np.where(pat_te == p)[0] for p in pick])
        if len(np.unique(y_te[idx])) < 2:
            continue
        vals.append(balanced_accuracy_score(y_te[idx], pred[idx]))
    res["metrics"]["balanced_accuracy_ci95_patient_bootstrap"] = [
        float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    res["metrics"]["n_patient_bootstrap"] = len(vals)
    idx_all = rng.integers(0, len(y_te), (2000, len(y_te)))
    seg_vals = [balanced_accuracy_score(y_te[i], pred[i]) for i in idx_all
                if len(np.unique(y_te[i])) > 1]
    res["metrics"]["balanced_accuracy_ci95_segment_bootstrap"] = [
        float(np.percentile(seg_vals, 2.5)), float(np.percentile(seg_vals, 97.5))]
    res["metrics"]["ci_note"] = "患者级 bootstrap 为主 CI（评测单位=患者，n=8）；段级仅分析层"

    # 逐患者明细（评测单位）
    per_pat = {}
    for p in pats:
        rows_p = pat_te == p
        per_pat[str(p)] = {"n": int(rows_p.sum()),
                           "y": [int(v) for v in y_te[rows_p]],
                           "pred": [int(v) for v in pred[rows_p]],
                           "acc": float((y_te[rows_p] == pred[rows_p]).mean())}
    res["per_patient"] = per_pat

    (out / "tusl_bip_test_oneshot.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["metrics"], ensure_ascii=False, indent=1), flush=True)
    print("wrote", out / "tusl_bip_test_oneshot.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
