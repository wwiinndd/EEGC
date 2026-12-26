#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_probe_subject.py — 被试级冻结特征探针（ADFTD 口径）。

协议（与项目既有 ADFTD dev 口径一致）
-------------------------------------
1. **段级嵌入 → 被试级均值**（`--seg-agg mean`；可选 `mean_std` 拼接段级离散度）。
2. **LOSO(88)**：留一被试，其余 87 人拟合 logreg；C 在训练集内 5 折（按被试分组）选一次。
3. **固定 70/30**：复用 `adftd_1s_dev.split_7030`（按类分层、sid 排序，确定性）。
4. **CI**：对被试做 2000 次 bootstrap。
5. **配对比较**：`--features2` 时同一折、同一协议各跑一遍，ΔBA 用同一 bootstrap。
6. 逐被试预测落盘（`predictions.jsonl`）。

用法
----
    .venv-dl/bin/python tools/dl_probe_subject.py \
        --features runs/<rid>/features_dl_adftd.npz --out runs/<rid>/probe_adftd.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.adftd_1s_dev import split_7030  # noqa: E402
from tools.adftd_rf import subjects  # noqa: E402

C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def _clf(C):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def _metrics(y, p) -> dict:
    return {"n": int(len(y)),
            "ba": float(balanced_accuracy_score(y, p)),
            "kappa": float(cohen_kappa_score(y, p)),
            "weighted_f1": float(f1_score(y, p, average="weighted")),
            "recall_per_class": [float(recall_score(y, p, labels=[k], average="macro",
                                                    zero_division=0)) for k in (0, 1, 2)],
            "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}


def subject_matrix(feats: Path, agg: str = "mean", keys: list[str] | None = None):
    d = np.load(feats, allow_pickle=True)
    _subs = subjects()
    if keys:
        # 被试级特征（如 ADFTD 的 zsubj⊕mean）直接使用
        Xs = np.concatenate([np.asarray(d[k], dtype=np.float64) for k in keys], axis=1)
        y_sub = np.asarray(d["y"]).astype(int)
        sids = [str(x) for x in np.asarray(d.get("sid", d.get("sids", _subs and [s["sid"] for s in _subs])))]
        assert Xs.shape[0] == len(_subs) == len(y_sub), (Xs.shape, len(_subs), len(y_sub))
        return Xs, y_sub, sids
    X = d["X_emb"].astype(np.float64)
    unit = d["unit"].astype(int) if "unit" in d else d["group"]
    groups = np.asarray(d["group"]) if "group" in d else None
    subs = subjects()
    sids = [s["sid"] for s in subs]
    y_sub = np.array([s["group"] for s in subs])
    # 段 → 被试
    uniq = np.unique(unit)
    if len(uniq) != len(subs):
        raise SystemExit(f"段级 unit 数 {len(uniq)} != 被试数 {len(subs)}")
    rows = []
    for u in uniq:
        Xi = X[unit == u]
        m = Xi.mean(axis=0)
        if agg == "mean":
            rows.append(m)
        elif agg == "mean_std":
            rows.append(np.concatenate([m, Xi.std(axis=0)]))
        else:
            raise ValueError(agg)
    Xs = np.stack(rows)
    # 校验顺序与 subjects() 一致（index.npz 的 unit 是按 subjects() 顺序编号的）
    if groups is not None:
        got = [str(groups[unit == u][0]) for u in uniq]
        assert got == sids, f"被试顺序不一致：{got[:3]} vs {sids[:3]}"
    return Xs, y_sub, sids


def select_c(X, y, groups, seed=20261119):
    best, best_ba = C_GRID[0], -1.0
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for C in C_GRID:
        sc = []
        for tr, te in skf.split(X, y, groups):
            m = _clf(C).fit(X[tr], y[tr])
            sc.append(balanced_accuracy_score(y[te], m.predict(X[te])))
        if np.mean(sc) > best_ba:
            best, best_ba = C, float(np.mean(sc))
    return best, best_ba


def loso(X, y, C):
    pred = np.zeros(len(y), dtype=int)
    prob = np.zeros((len(y), 3))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = _clf(C).fit(X[tr], y[tr])
        prob[i] = m.predict_proba(X[i:i + 1])[0]
        pred[i] = int(prob[i].argmax())
    return pred, prob


def fixed_7030(X, y, C):
    subs = subjects()
    items = [{"sid": s["sid"], "group": s["group"]} for s in subs]
    tr, te = split_7030(items)
    m = _clf(C).fit(X[tr], y[tr])
    prob = m.predict_proba(X[te])
    return np.asarray(tr), np.asarray(te), prob.argmax(1), prob


def boot_ci(y, pred, n_boot=2000, seed=20261119):
    rng = np.random.RandomState(seed)
    out = [balanced_accuracy_score(y[i], pred[i])
           for i in (rng.randint(0, len(y), size=len(y)) for _ in range(n_boot))]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def paired(y, pred_a, pred_b, n_boot=2000, seed=20261119):
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), size=len(y))
        d.append(balanced_accuracy_score(y[i], pred_b[i])
                 - balanced_accuracy_score(y[i], pred_a[i]))
    d = np.asarray(d)
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)),
                                               float(np.percentile(d, 97.5))],
            "p_win": float((d > 0).mean())}


def one(feats: Path, agg: str = "mean", keys: list[str] | None = None):
    X, y, sids = subject_matrix(feats, agg, keys)
    groups = np.array(sids)
    C, sel_ba = select_c(X, y, groups)
    pred_loso, prob_loso = loso(X, y, C)
    tr, te, pred_7030, prob_7030 = fixed_7030(X, y, C)
    return {
        "features": str(feats), "dim": int(X.shape[1]), "n_subjects": int(len(y)),
        "selected_C": C, "inner_cv_ba": sel_ba,
        "loso": {**_metrics(y, pred_loso), "ci95": boot_ci(y, pred_loso)},
        "fixed_7030": {"n_train": int(len(tr)), "n_test": int(len(te)),
                       **_metrics(y[te], pred_7030)},
    }, dict(X=X, y=y, sids=sids, pred_loso=pred_loso, prob_loso=prob_loso,
            tr=tr, te=te, pred_7030=pred_7030)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--features2", default=None)
    ap.add_argument("--keys2", default=None)
    ap.add_argument("--seg-agg", default="mean", choices=("mean", "mean_std"))
    ap.add_argument("--keys", default=None, help="被试级特征的键（逗号分隔；默认按段级 X_emb 聚合）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    keys = args.keys.split(",") if args.keys else None
    r1, c1 = one(Path(args.features), args.seg_agg, keys)
    res = {"schema": "dl_probe_subject/v1",
           "probe": "StandardScaler+LogisticRegression(balanced); C selected once in train (5-fold grouped)",
           "primary": r1}
    if args.features2:
        keys2 = None
        if args.keys2:
            keys2 = args.keys2.split(",")
        r2, c2 = one(Path(args.features2), args.seg_agg, keys2)
        res["secondary"] = r2
        res["paired_delta_loso"] = {"secondary_minus_primary": paired(c1["y"], c1["pred_loso"],
                                                                      c2["pred_loso"])}
        res["paired_delta_7030"] = {"secondary_minus_primary": paired(
            c1["y"][c1["te"]], c1["pred_7030"], c2["pred_7030"])}
    res["elapsed_s"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out.parent / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for split, pred, prob, idx in (
                ("loso", c1["pred_loso"], c1["prob_loso"], np.arange(len(c1["y"]))),
                ("fixed_7030", c1["pred_7030"], None, c1["te"])):
            for j, i in enumerate(idx):
                rec = {"split": split, "subject": c1["sids"][i], "y_true": int(c1["y"][i]),
                       "y_pred": int(pred[j])}
                if prob is not None:
                    rec["prob"] = [round(float(p), 6) for p in prob[i]]
                f.write(json.dumps(rec) + "\n")
    print(json.dumps({"loso": r1["loso"]["ba"], "loso_ci": r1["loso"]["ci95"],
                      "fixed_7030": r1["fixed_7030"]["ba"], "C": r1["selected_C"]},
                     ensure_ascii=False))
    if args.features2:
        print("delta loso", res["paired_delta_loso"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
