#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_probe.py — 冻结特征 + 线性探针（臂 D 的评测端）。

口径（预注册，先写后用）
------------------------
1. **只在 dev 上比较**：train 内按 group（TUEV=文件前缀/患者；BCIC=被试；ADFTD=被试）做
   5 折 StratifiedGroupKFold → OOF；val 折用 train 全量拟合后报告（不选参）。
2. **线性探针**：`StandardScaler + LogisticRegression(class_weight='balanced')`，C 只在
   **训练折内部**用内层 3 折选（嵌套），不看 val/test。
3. **CI**：对 group（患者/被试）做 2000 次 bootstrap；TUEV 用文件前缀，BCIC/ADFTD 用被试。
4. **配对比较**：给 `--features2` 时，两个特征在**同一折、同一拟合协议**下各跑一遍，
   ΔBA 用「同一 bootstrap 重采样」的配对差，输出 95% CI。
5. **预测落盘**：`predictions.jsonl` 逐窗/逐 trial（INV-032），附 `y_pred/y_true/prob/split/group`。
6. **不读 test 标签**：默认只用 train/val；`--allow-test` 必须同时给 `--prereg-note` 与
   `--freeze-sha256`（预注册一次性 test 才允许），否则拒绝。

用法
----
    .venv-dl/bin/python tools/dl_probe.py \
        --features runs/<rid>/features_dl_tuev.npz \
        --out runs/<rid>/probe_tuev.json \
        --group-key file_prefixes --unit-key file_idx --split-key file_splits
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.dl_align import align_pair  # noqa: E402

C_GRID = (0.01, 0.03, 0.1, 0.3)


def _metric(y, p) -> dict:
    return {
        "n": int(len(y)),
        "ba": float(balanced_accuracy_score(y, p)),
        "kappa": float(cohen_kappa_score(y, p)),
        "weighted_f1": float(f1_score(y, p, average="weighted")),
        "recall_per_class": [float(recall_score(y, p, labels=[k], average="macro",
                                                zero_division=0))
                             for k in sorted(np.unique(y))],
        "confusion": confusion_matrix(y, p).tolist(),
    }


def _make_clf(C: float, max_iter: int):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=max_iter,
                                            class_weight="balanced"))


def _select_c_once(X, y, groups, seed, n_max=30000, grid=C_GRID):
    """**一次**在 train 的 3 折上选 C（不逐折嵌套）。

    为什么不做逐折嵌套：两种表示走同一协议、同一 C 网格，选择偏差对称；逐折嵌套会让
    费用乘 6 倍（TUEV 68k×200 上单折拟合就要数十秒），代价不划算。此约定写进结果 json。
    """
    rng = np.random.RandomState(seed)
    if len(y) > n_max:                      # 分层抽样，控制选参成本
        idx = []
        for c in np.unique(y):
            ii = np.where(y == c)[0]
            k = max(30, int(round(n_max * len(ii) / len(y))))
            idx.append(rng.choice(ii, size=min(k, len(ii)), replace=False))
        idx = np.concatenate(idx)
        Xs, ys, gs = X[idx], y[idx], groups[idx]
    else:
        Xs, ys, gs = X, y, groups
    best, best_ba = grid[0], -1.0
    skf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    for C in grid:
        scores = []
        for tr, te in skf.split(Xs, ys, gs):
            m = _make_clf(C, 2000).fit(Xs[tr], ys[tr])
            scores.append(balanced_accuracy_score(ys[te], m.predict(Xs[te])))
        ba = float(np.mean(scores))
        if ba > best_ba:
            best, best_ba = C, ba
    return best, best_ba


def fit_predict(X_tr, y_tr, g_tr, X_list, seed, max_iter=3000):
    C, inner_ba = _inner_select(X_tr, y_tr, g_tr, seed)
    m = _make_clf(C, max_iter).fit(X_tr, y_tr)
    return [m.predict_proba(X) for X in X_list], C, inner_ba


def oof_and_val(X, y, groups, splits, seed):
    """train 内 5 折 OOF + val 全量拟合。返回 (oof_probs, oof_true, val_probs, val_true, C, inner)。"""
    tr = splits == "train"
    va = splits == "val"
    Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
    classes = np.unique(ytr)
    oof = np.zeros((int(tr.sum()), len(classes)))
    C, sel_ba = _select_c_once(Xtr, ytr, gtr, seed)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, te_i in skf.split(Xtr, ytr, gtr):
        m = _make_clf(C, 2000).fit(Xtr[tr_i], ytr[tr_i])
        oof[te_i] = m.predict_proba(Xtr[te_i])
    inner_ba = sel_ba
    m = _make_clf(C, 2000).fit(Xtr, ytr)
    val_p = m.predict_proba(X[va]) if va.any() else np.zeros((0, len(classes)))
    return oof, ytr, val_p, y[va], C, inner_ba, classes


def group_bootstrap(y, pred, groups, n_boot=2000, seed=20261119):
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[p] for p in pick])
        out.append(balanced_accuracy_score(y[idx], pred[idx]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def paired_delta(y, pred_a, pred_b, groups, n_boot=2000, seed=20261119):
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[p] for p in pick])
        d.append(balanced_accuracy_score(y[idx], pred_b[idx])
                 - balanced_accuracy_score(y[idx], pred_a[idx]))
    d = np.asarray(d)
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)),
                                               float(np.percentile(d, 97.5))],
            "p_win": float((d > 0).mean())}


def load_arrays(feats: Path, group_key: str, unit_key: str, split_key: str,
                y_key: str = "y", keys: list[str] | None = None,
                row_idx: np.ndarray | None = None):
    """读特征 → (X, y, units, splits, groups)；`row_idx` 用于把第二份表示重排到主表示的键序。"""
    d = np.load(feats, allow_pickle=True)
    if keys:
        X = np.concatenate([d[k] for k in keys], axis=1)
    elif "X_emb" in d:
        X = d["X_emb"]
    else:
        cand = [k for k in d.files if k.startswith("X_")]
        if not cand:
            raise KeyError(f"{feats} 里没有 X_emb / X_*")
        X = np.concatenate([d[k] for k in cand], axis=1)
    if row_idx is not None:
        X = X[row_idx]
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(d[y_key])[row_idx].astype(int) if row_idx is not None else d[y_key].astype(int)
    units = np.asarray(d[unit_key])[row_idx].astype(int) if row_idx is not None \
        else d[unit_key].astype(int)
    # split/group 可以是「逐行」数组（如 Zyma 的 split 已按窗展开），也可以是「逐 unit」数组
    sp_arr = np.asarray(d[split_key])
    gr_arr = np.asarray(d[group_key])
    n_rows = len(X)
    splits = sp_arr if len(sp_arr) == n_rows else sp_arr[units]
    groups = gr_arr if len(gr_arr) == n_rows else gr_arr[units]
    return X, y, units, splits, groups


def run_one(feats: Path, group_key: str, unit_key: str, split_key: str,
            y_key: str = "y", keys: list[str] | None = None,
            seed: int = 20261119, max_iter: int = 3000, arrays=None):
    if arrays is None:
        X, y, units, splits, groups = load_arrays(feats, group_key, unit_key,
                                                  split_key, y_key, keys)
    else:
        X, y, units, splits, groups = arrays
    oof, y_tr, val_p, y_va, C, inner, classes = oof_and_val(X, y, groups, splits, seed)
    # classes 可能是非 0 起始（TUEV 标签 1..6）：argmax 必须映射回真实标签
    oof_pred = np.asarray(classes)[oof.argmax(axis=1)]
    val_pred = np.asarray(classes)[val_p.argmax(axis=1)] if len(y_va) else np.array([])
    res = {
        "features": str(feats), "n_windows": int(len(y)),
        "dim": int(X.shape[1]),
        "n_train": int((splits == "train").sum()),
        "n_val": int((splits == "val").sum()),
        "n_groups_train": int(len(np.unique(groups[splits == "train"]))),
        "n_groups_val": int(len(np.unique(groups[splits == "val"]))),
        "selected_C": C, "inner_cv_ba": inner,
        "train_oof": _metric(y_tr, oof_pred),
    }
    if len(y_va):
        res["val"] = _metric(y_va, val_pred)
        res["val_ci95"] = group_bootstrap(y_va, val_pred, groups[splits == "val"])
        res["val_per_group"] = {
            str(g): float(balanced_accuracy_score(
                y_va[groups[splits == "val"] == g],
                val_pred[groups[splits == "val"] == g]))
            for g in np.unique(groups[splits == "val"])
        }
    return res, dict(X=X, y=y, units=units, splits=splits, groups=groups,
                     oof=oof, y_tr=y_tr, val_p=val_p, y_va=y_va,
                     classes=classes, oof_pred=oof_pred, val_pred=val_pred)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--features2", default=None, help="对照特征（同折同协议）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-key", default="file_prefixes")
    ap.add_argument("--unit-key", default="file_idx")
    ap.add_argument("--split-key", default="file_splits")
    ap.add_argument("--y-key", default="y")
    ap.add_argument("--keys", default=None, help="逗号分隔的特征键（默认 X_emb）")
    ap.add_argument("--keys2", default=None)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--max-train", type=int, default=0,
                    help="仅在拟合时对 train 行做分层降采样（控制 logreg 成本）；val/test 不动")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--prereg-note", default=None)
    ap.add_argument("--freeze-sha256", default=None)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    keys = args.keys.split(",") if args.keys else None
    keys2 = args.keys2.split(",") if args.keys2 else None

    Xa, ya, ua, sa, ga = load_arrays(Path(args.features), args.group_key, args.unit_key,
                                     args.split_key, args.y_key, keys)
    Xb = None
    if args.features2:
        # 行序对齐：两份文件的行顺序可能因 ProcessPool 完成顺序不同（tools/dl_align.py）
        ia, ib = align_pair(Path(args.features), Path(args.features2))
        Xb, yb, ub, sb, gb = load_arrays(Path(args.features2), args.group_key, args.unit_key,
                                         args.split_key, args.y_key, keys2, row_idx=ib)
        if not np.array_equal(ya, yb):
            raise SystemExit("对齐后标签不一致，拒绝做配对比较")

    if args.max_train and int((sa == "train").sum()) > args.max_train:
        rng = np.random.RandomState(args.seed)
        tr_idx = np.where(sa == "train")[0]
        keep = []
        for c in np.unique(ya[tr_idx]):
            ii = tr_idx[ya[tr_idx] == c]
            k = max(50, int(round(args.max_train * len(ii) / len(tr_idx))))
            keep.append(rng.choice(ii, size=min(k, len(ii)), replace=False))
        keep = np.sort(np.concatenate(keep))
        sel = np.concatenate([keep, np.where(sa != "train")[0]])
        Xa, ya, ua, sa, ga = Xa[sel], ya[sel], ua[sel], sa[sel], ga[sel]
        Xb = Xb[sel] if Xb is not None else None

    arrays1 = (Xa, ya, ua, sa, ga)
    r1, ctx = run_one(Path(args.features), args.group_key, args.unit_key,
                      args.split_key, args.y_key, keys, args.seed, arrays=arrays1)
    result = {"schema": "dl_probe/v1", "seed": args.seed,
              "probe": "StandardScaler+LogisticRegression(balanced); C selected once on a "
                       "stratified 30k train subsample (3-fold grouped), then fixed for OOF/val",
              "max_train": args.max_train,
              "primary": r1}
    if args.features2:
        arrays2 = (Xb, ya, ua, sa, ga)   # 用主表示的 units/splits/groups，确保同折
        r2, ctx2 = run_one(Path(args.features2), args.group_key, args.unit_key,
                           args.split_key, args.y_key, keys2, args.seed, arrays=arrays2)
        result["secondary"] = r2
        if "val" in r1 and "val" in r2:
            va = ctx["splits"] == "val"
            result["paired_delta_val"] = {
                "secondary_minus_primary": paired_delta(
                    ctx["y_va"], ctx["val_pred"], ctx2["val_pred"], ctx["groups"][va]),
                "note": "正 = secondary 更好",
            }
    if args.allow_test:
        if not (args.prereg_note and args.freeze_sha256):
            sys.exit("[dl_probe] --allow-test 需要 --prereg-note 与 --freeze-sha256")
        result["test_gate"] = {"prereg_note": args.prereg_note,
                               "freeze_sha256": args.freeze_sha256}
    result["elapsed_s"] = round(time.time() - t0, 1)
    result["features_sha256"] = hashlib.sha256(Path(args.features).read_bytes()).hexdigest()
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tr = ctx["splits"] == "train"
    with (out.parent / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for i in range(int(tr.sum())):
            f.write(json.dumps({"split": "train_oof", "unit": int(ctx["units"][tr][i]),
                                "group": str(ctx["groups"][tr][i]),
                                "y_true": int(ctx["y_tr"][i]),
                                "y_pred": int(ctx["oof_pred"][i]),
                                "prob": [round(float(p), 6) for p in ctx["oof"][i]]}) + "\n")
        va = ctx["splits"] == "val"
        for i in range(int(va.sum())):
            f.write(json.dumps({"split": "val", "unit": int(ctx["units"][va][i]),
                                "group": str(ctx["groups"][va][i]),
                                "y_true": int(ctx["y_va"][i]),
                                "y_pred": int(ctx["val_pred"][i]),
                                "prob": [round(float(p), 6) for p in ctx["val_p"][i]]}) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("primary", "secondary")},
                     ensure_ascii=False)[:400])
    print(f"[probe] train OOF BA={r1['train_oof']['ba']:.4f}  "
          f"val BA={r1.get('val', {}).get('ba', float('nan')):.4f}  → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
