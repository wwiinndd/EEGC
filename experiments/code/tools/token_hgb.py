#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""token_hgb.py — 冻结 token 的「强分类器」对照：每通道 mean/std/max 池化 + HGB。

动机：手工特征是 128 维 bandpower + HGB；这里用 token 的通道统计量（3×C 维）喂同样的 HGB，
判断"DL 表示 + 同等强分类器"能否追上手工特征。只读 train/val；grouped CV（患者/被试）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold


def feats(X):
    m = X.mean(axis=2); s = X.std(axis=2); mx = X.max(axis=2)
    return np.concatenate([m, s, mx], axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--iter", type=int, default=300)
    a = ap.parse_args(argv)
    d = np.load(Path(a.tokens) / "index.npz", allow_pickle=True)
    X = np.load(Path(a.tokens) / "tokens.npy", mmap_mode="r")
    y_raw = np.asarray(d["y"]).astype(int); cls = np.unique(y_raw); y = np.searchsorted(cls, y_raw)
    sp = np.asarray(d["split"]); g = np.asarray(d["group"])
    tr = np.where(sp == "train")[0]; va = np.where(sp == "val")[0]
    if a.max_train and len(tr) > a.max_train:
        rng = np.random.RandomState(0); parts = []
        for c in np.unique(y[tr]):
            ic = tr[y[tr] == c]; k = max(1, int(round(len(ic) * a.max_train / len(tr))))
            parts.append(rng.choice(ic, size=min(k, len(ic)), replace=False))
        tr = np.sort(np.concatenate(parts))
    F = feats(np.asarray(X, dtype=np.float32)) if len(y) < 150000 else None
    if F is None:
        F = np.concatenate([feats(np.asarray(X[i:i+20000], dtype=np.float32)) for i in range(0, len(y), 20000)], axis=0)
    clf_kw = dict(max_iter=a.iter, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
    skf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=0)
    oof = np.zeros(len(tr), dtype=int)
    for f, (a_i, b_i) in enumerate(skf.split(tr, y[tr], g[tr])):
        c = HistGradientBoostingClassifier(**clf_kw).fit(F[tr[a_i]], y[tr[a_i]])
        oof[b_i] = c.predict(F[tr[b_i]])
    res = {"schema": "token_hgb/v1", "tokens": str(a.tokens),
           "train_oof": float(balanced_accuracy_score(y[tr], oof)),
           "n_train": int(len(tr)), "n_val": int(len(va)), "folds": a.folds}
    if len(va):
        c = HistGradientBoostingClassifier(**clf_kw).fit(F[tr], y[tr])
        p = c.predict(F[va])
        res["val"] = {"balanced_accuracy": float(balanced_accuracy_score(y[va], p)),
                      "confusion": confusion_matrix(y[va], p).tolist()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("train_oof", "n_train")}, ensure_ascii=False),
          json.dumps(res.get("val", {}), ensure_ascii=False)[:120])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
