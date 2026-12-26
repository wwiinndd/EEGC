#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_test_oneshot.py — ADFTD 冻结协议一次性 test 评分（两阶段，2026-11-18）。

预注册：`notes/preregistration-adftd-ens-2026-11-18.md`
（用户 2026-11-18 批准：可调用 test，但不得据 test 调整策略。）

用法：
  1) 冻结预测（不读 test 标签）：
     `.venv/bin/python tools/adftd_test_oneshot.py freeze --out-dir runs/<rid>`
     产出 `split_frozen.json`、`predictions_frozen.json`、`freeze.json`（含 sha256）。
  2) 一次性评分（先校验 sha256，再读 test 标签）：
     `.venv/bin/python tools/adftd_test_oneshot.py score --out-dir runs/<rid>`
     产出 `test_score.json`。

协议（写死，与 EXP-186/187 一致）：
  - 数据：raw + 官方 derivatives（0.5–45 Hz、A1-A2、ASR、ICA）；
  - 1 s / 256 Hz；raw base = zsubj(95) ⊕ mean(95)；deriv zsubj(95)；
  - 6 个模型：ensemble_cross(primary)、logreg_raw、logreg_deriv、ensemble_raw，以及成员各自；
  - 训练=61 人（确定性分层 70/30），test=27 人。
**test 标签只在 `score` 阶段读取一次，且读取前必须校验预测 sha256。**
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030, subject_feats  # noqa: E402
from adftd_deriv_dev import DERIV, deriv_feats  # noqa: E402
from adftd_repr2_dev import zsubj  # noqa: E402
from adftd_rf import subjects  # noqa: E402

PROTOCOL = "adftd-ens-cross-test-once/v1"


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


MEMBERS = {
    "logreg_raw": lr,
    "logreg_deriv": lr,
    "kbest30_raw": lambda: make_pipeline(
        StandardScaler(), SelectKBest(f_classif, k=30),
        LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)),
    "pca40_raw": lambda: make_pipeline(
        StandardScaler(), PCA(n_components=40, random_state=0),
        LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)),
    "lda_raw": lambda: make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
    "svm_raw": lambda: make_pipeline(StandardScaler(),
                                     SVC(kernel="linear", C=0.1, class_weight="balanced")),
}


def canonical_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def proba(mdl, X):
    if hasattr(mdl, "predict_proba"):
        return mdl.predict_proba(X)
    d = mdl.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def raw_feats(path: Path) -> dict[str, np.ndarray]:
    A = subject_feats(path)["1s"].astype(np.float64)
    return {"zsubj": zsubj(A), "mean": A.mean(axis=0).reshape(-1)}


def build_features(items):
    raw, deriv = [], []
    t0 = time.time()
    for k, it in enumerate(items, 1):
        raw.append(raw_feats(it["path"]))
        p = DERIV / it["sid"] / "eeg" / f"{it['sid']}_task-eyesclosed_eeg.set"
        deriv.append(deriv_feats(p))
        if k % 10 == 0 or k == len(items):
            print(f"  feats {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    rawX = np.stack([np.concatenate([r["zsubj"], r["mean"]]) for r in raw])
    dvX = np.stack([d["zsubj"] for d in deriv])
    return rawX, dvX


def freeze(args) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = subjects()
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    split = {"train_sids": [items[i]["sid"] for i in tr],
             "test_sids": [items[i]["sid"] for i in te],
             "n_train": int(len(tr)), "n_test": int(len(te)),
             "rule": "stratified 70/30, sorted sid per group (identical to adftd_rf.py)"}
    split_b = canonical_bytes(split)
    (out / "split_frozen.json").write_bytes(json.dumps(split, ensure_ascii=False, indent=1).encode())
    print(f"split frozen: train {len(tr)} / test {len(te)}", flush=True)

    rawX, dvX = build_features(items)
    y_train = np.array([items[i]["group"] for i in tr])       # 只取训练被试标签
    X = {"raw": rawX, "deriv": dvX}
    src = {"logreg_raw": "raw", "logreg_deriv": "deriv", "kbest30_raw": "raw",
           "pca40_raw": "raw", "lda_raw": "raw", "svm_raw": "raw"}

    preds: dict[str, dict] = {}
    for name, mk in MEMBERS.items():
        Xs = X[src[name]]
        mdl = mk().fit(Xs[tr], y_train)
        P = proba(mdl, Xs[te])
        preds[name] = {items[i]["sid"]: [round(float(v), 12) for v in P[j]]
                       for j, i in enumerate(te)}

    # 集成：primary = 4 成员（raw logreg + deriv logreg + kbest30 + pca40）
    def ens(names):
        rows = []
        for i in te:
            sid = items[i]["sid"]
            rows.append([sum(preds[n][sid][c] for n in names) / len(names) for c in range(3)])
        return {items[i]["sid"]: [round(float(v), 12) for v in rows[j]]
                for j, i in enumerate(te)}

    preds["ensemble_cross"] = ens(["logreg_raw", "logreg_deriv", "kbest30_raw", "pca40_raw"])
    preds["ensemble_raw"] = ens(["logreg_raw", "kbest30_raw", "pca40_raw", "lda_raw", "svm_raw"])

    pred_b = canonical_bytes(preds)
    (out / "predictions_frozen.json").write_bytes(
        json.dumps(preds, ensure_ascii=False, indent=1, sort_keys=True).encode())
    freeze_obj = {
        "schema": "adftd_test_oneshot_freeze/v1",
        "protocol": PROTOCOL,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split_sha256": sha256_bytes(split_b),
        "predictions_sha256": sha256_bytes(pred_b),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "models": sorted(preds),
        "primary": "ensemble_cross",
        "note": "test 标签尚未读取；score 阶段先校验 predictions_sha256 再评分",
        "data": {"participants_sha256": sha256_bytes(
            Path("/home/argonaut/DataDisk/ADFTD/participants.tsv").read_bytes())},
    }
    (out / "freeze.json").write_text(json.dumps(freeze_obj, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8")
    print("predictions_sha256", freeze_obj["predictions_sha256"], flush=True)
    print("wrote", out / "predictions_frozen.json", flush=True)
    return 0


def load_test_labels(test_sids: list[str]) -> dict[str, int]:
    import csv
    rows = list(csv.DictReader(open("/home/argonaut/DataDisk/ADFTD/participants.tsv",
                                    encoding="utf-8"), delimiter="\t"))
    g = {r["participant_id"]: r["Group"].strip().upper() for r in rows}
    return {sid: {"C": 0, "A": 1, "F": 2}[g[sid]] for sid in test_sids}


def metrics(y: np.ndarray, pred: np.ndarray, seed: int = 0, n_boot: int = 2000) -> dict:
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    rng = np.random.default_rng(seed)
    bas = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        bas.append(balanced_accuracy_score(y[j], pred[j]))
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "ba_ci95_subject_bootstrap": [float(np.percentile(bas, 2.5)),
                                          float(np.percentile(bas, 97.5))],
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def score(args) -> int:
    out = Path(args.out_dir)
    freeze_obj = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    preds = json.loads((out / "predictions_frozen.json").read_text(encoding="utf-8"))
    got = sha256_bytes(canonical_bytes(preds))
    if got != freeze_obj["predictions_sha256"]:
        raise SystemExit(f"sha256 不一致：冻结 {freeze_obj['predictions_sha256']} vs 当前 {got}")
    print("sha256 OK", got, flush=True)

    split = json.loads((out / "split_frozen.json").read_text(encoding="utf-8"))
    test_sids = split["test_sids"]
    labels = load_test_labels(test_sids)            # 只在评分阶段读 test 标签
    y = np.array([labels[s] for s in test_sids])

    score_obj = {"schema": "adftd_test_oneshot_score/v1",
                 "protocol": PROTOCOL,
                 "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "predictions_sha256": freeze_obj["predictions_sha256"],
                 "split_sha256": freeze_obj["split_sha256"],
                 "n_test": int(len(test_sids)),
                 "test_sids": test_sids,
                 "primary": "ensemble_cross",
                 "results": {}}
    preds_argmax = {}
    for name, d in preds.items():
        P = np.array([d[s] for s in test_sids])
        pred = P.argmax(axis=1)
        preds_argmax[name] = pred
        score_obj["results"][name] = metrics(y, pred)
        print(f"{name:16s} BA {score_obj['results'][name]['ba']:.4f} "
              f"K {score_obj['results'][name]['kappa']:.4f}", flush=True)

    # 配对 bootstrap（描述性）：ensemble_cross − logreg_raw
    rng = np.random.default_rng(0)
    d = []
    pa, pb = preds_argmax["ensemble_cross"], preds_argmax["logreg_raw"]
    for _ in range(2000):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        d.append(balanced_accuracy_score(y[j], pa[j]) - balanced_accuracy_score(y[j], pb[j]))
    score_obj["paired_ensemble_cross_minus_logreg_raw"] = {
        "delta": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    score_obj["contamination_note"] = (
        "该 27 人 test 同时属于 dev LOSO(88)，且 70/30 数字在 dev 报告中已出现过；"
        "本次为固定切分上的确认性评分，不是盲测。协议于评分前冻结，评分后未改动。")
    (out / "test_score.json").write_text(
        json.dumps(score_obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("paired Δ", round(score_obj["paired_ensemble_cross_minus_logreg_raw"]["delta"], 4),
          score_obj["paired_ensemble_cross_minus_logreg_raw"]["ci95"], flush=True)
    print("wrote", out / "test_score.json", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    return freeze(args) if args.cmd == "freeze" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
