#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_hier_dev.py — ADFTD 第二轮（dev-only）：层级分类 + 被试内时间统计 + SVM。

背景（`notes/adftd-1s-2026-11-17.md`）：1 s/256 Hz + 被试级聚合 ≈ .55–.62，
没有超过切空间 `.5969`；段长不是缺口。本轮试三件不改变数据口径的事：
  1. **层级**：先 C vs {A,F}（正常/异常），再 A vs F（亚型）——把难分的 A/F 从 3 类里拆出来；
  2. **被试内时间统计**：段 bandpower 的 sd / IQR / 时间漂移斜率（600 s 内的线性趋势），
     捕捉「状态稳定性」而不是只取均值；
  3. **分类器**：RBF-SVM（之前 logreg ≫ LDA，说明边界非线性可能有收益）。

预注册口径（跑前写死）：
  - 数据：88 人（A36/C29/F23），19 导，重采样 256 Hz，非重叠 1 s 段（复用 adftd_1s_dev）；
  - 被试级特征（每被试一个向量）：bandpower 的 mean（95）+ sd（95）+ IQR（95）+ 漂移斜率（95），
    以及各自组合；默认主配置 = 1 s + mean；
  - 划分：P1 分层 70/30（与 adftd_rf.py 相同的确定性切分，61/27）；P2 LOSO(88)；
  - 指标：被试级 BA / Kappa / wF1 / 逐类 recall；LOSO 附被试 bootstrap 95% CI；
  - 层级实现：stage1 `C vs (A or F)` 二分类，stage2 `A vs F` 二分类（用同一特征、同一 train）；
    预测：p(C)=1-p_abn；p(A)=p_abn·p_A|abn；p(F)=p_abn·(1-p_A|abn) → argmax；
  - 选择：只看 LOSO + 70/30 都报；**无 test 评分**。

用法：`.venv/bin/python tools/adftd_hier_dev.py --out runs/<rid>/adftd_hier.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, subject_feats, split_7030, metrics  # noqa: E402
from adftd_rf import subjects  # noqa: E402

SEG = "1s"


def clf(kind: str):
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale",
                                                   class_weight="balanced"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def feat_vec(feats: list[dict], kind: str) -> np.ndarray:
    """每个被试 → 一个特征向量。"""
    rows = []
    for f in feats:
        A = f[SEG].astype(np.float64)          # (n_seg, 5, 19)
        mean = A.mean(axis=0)
        if kind == "mean":
            v = mean
        elif kind == "mean_sd":
            v = np.concatenate([mean, A.std(axis=0)])
        elif kind == "mean_iqr":
            v = np.concatenate([mean, np.percentile(A, 75, axis=0) - np.percentile(A, 25, axis=0)])
        elif kind == "mean_drift":
            t = np.linspace(-1, 1, len(A))
            slope = (A * t[:, None, None]).mean(axis=0)     # 归一化时间上的线性趋势
            v = np.concatenate([mean, slope])
        elif kind == "full":
            sd = A.std(axis=0)
            iqr = np.percentile(A, 75, axis=0) - np.percentile(A, 25, axis=0)
            t = np.linspace(-1, 1, len(A))
            slope = (A * t[:, None, None]).mean(axis=0)
            v = np.concatenate([mean, sd, iqr, slope])
        elif kind == "zsubj":
            mu = A.mean(axis=(0, 2), keepdims=True)
            sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
            v = ((A - mu) / sd).mean(axis=0)      # 被试内标准化后再平均
        else:
            raise ValueError(kind)
        rows.append(v.reshape(-1))
    return np.stack(rows)


def proba(m, X) -> np.ndarray:
    """二分类概率；SVM 用 expit(decision_function) 作单调代理。"""
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    from scipy.special import expit
    return expit(m.decision_function(X))


def flat_pred(Ztr, ytr, Zte, kind) -> np.ndarray:
    return clf(kind).fit(Ztr, ytr).predict(Zte)


def hier_pred(Ztr, ytr, Zte, kind) -> np.ndarray:
    """C vs (A|F) → A vs F。"""
    y_abn = (ytr != 0).astype(int)
    m1 = clf(kind).fit(Ztr, y_abn)
    p_abn = proba(m1, Zte)
    m2 = clf(kind).fit(Ztr[ytr != 0], (ytr[ytr != 0] == 2).astype(int))
    p_a = proba(m2, Zte)
    p = np.stack([1 - p_abn, p_abn * p_a, p_abn * (1 - p_a)], axis=1)
    return p.argmax(axis=1)


def boot_ci(y, pred, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        v.append(balanced_accuracy_score(y[i], pred[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = subjects()
    print(f"subjects {len(items)}", flush=True)
    feats = [subject_feats(it["path"]) for it in items]
    ys = np.array([it["group"] for it in items])
    train, test = split_7030(items)
    tr, te = np.array(train), np.array(test)

    out = {"schema": "adftd_hier_dev/v1",
           "scope": "ADFTD 3 类 dev-only；70/30（同 adftd_rf 切分）与 LOSO；无 test 评分",
           "data": {"subjects": len(items),
                    "groups": {CLASSES[g]: int((ys == g).sum()) for g in range(3)},
                    "segment": SEG, "fs": 256.0},
           "results": {}, "paired_vs_flat": {}}

    fkinds = ["mean", "mean_sd", "mean_iqr", "mean_drift", "full", "zsubj"]
    Zs = {k: feat_vec(feats, k) for k in fkinds}
    print("features " + ", ".join(f"{k}{v.shape[1]}" for k, v in Zs.items()), flush=True)

    for fk in fkinds:
        Z = Zs[fk]
        for kind in ("logreg", "svm"):
            for mode, fn in (("flat", flat_pred), ("hier", hier_pred)):
                name = f"{fk}_{kind}_{mode}"
                # 70/30
                pred = fn(Z[tr], ys[tr], Z[te], kind)
                r = metrics(ys[te], pred)
                r.update({"split": "strat70/30", "features": fk, "clf": kind, "mode": mode})
                # LOSO
                pred_l = np.empty(len(ys), dtype=int)
                for i in range(len(ys)):
                    m = np.arange(len(ys)) != i
                    pred_l[i] = int(fn(Z[m], ys[m], Z[i:i + 1], kind)[0])
                rl = metrics(ys, pred_l)
                rl["ba_ci95_subject_bootstrap"] = boot_ci(ys, pred_l)
                rl.update({"split": "LOSO(88)", "features": fk, "clf": kind, "mode": mode})
                out["results"][name] = {"7030": r, "loso": rl}
                print(f"{name:32s} 70/30 {r['ba']:.4f}  LOSO {rl['ba']:.4f} "
                      f"[{rl['ba_ci95_subject_bootstrap'][0]:.3f},"
                      f"{rl['ba_ci95_subject_bootstrap'][1]:.3f}]", flush=True)

    # 对比：同一特征/分类器下 hier − flat；以及全部 vs 基线 1s mean logreg flat
    base_key = "mean_logreg_flat"
    base = out["results"][base_key]
    for name, r in out["results"].items():
        out["paired_vs_flat"][name] = {
            "loso_delta": float(r["loso"]["ba"] - base["loso"]["ba"]),
            "7030_delta": float(r["7030"]["ba"] - base["7030"]["ba"]),
        }
    best = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])
    out["baseline"] = {"config": base_key, "loso": base["loso"], "7030": base["7030"]}
    out["best"] = {"config": best[0], "loso": best[1]["loso"], "7030": best[1]["7030"],
                   "loso_delta_vs_baseline": out["paired_vs_flat"][best[0]]["loso_delta"]}
    out["improved"] = bool(out["best"]["loso"]["ba"] > base["loso"]["ba"] + 1e-9)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("baseline LOSO", round(base["loso"]["ba"], 4), "best", out["best"]["config"],
          round(out["best"]["loso"]["ba"], 4), "improved", out["improved"], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
