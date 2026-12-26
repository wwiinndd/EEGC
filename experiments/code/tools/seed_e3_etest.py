#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_e3_etest.py — SEED E3（无标签逐被试归一化）在 **E-test** 上的一次性评分（test 已复用，见下）。

背景：`docs/analagent/29-seed-report.md` §3.3 的 E3 只在 **G-dev** 上评估（vote .6566 / fm .7273）；
E-test 上只有 E3+E4（N=20）组合的结果（.6202/.8376），且该臂因 E4 退役（`INV-035`）不可引用。
用户要求"在 test 上再跑出个结果"，本轮补 **E3-only**（无任何目标标签）在 E-test 上的评分。

协议（写死）：
  - 源：`data/subsets/dev-seed-3000-s11.json`（G-dev，11 被试 / 33,000 段 / 1000 段每类每被试）；
  - 目标：`data/subsets/eval-seed-3000-s4.json`（E-test，4 被试 / 12,000 段 / 180 clip）；
  - 特征：310-D log-bandpower（62 导 × 5 带）；
  - E3 full：**每个被试（源与目标各自）用自己全部无标签段**估 μ/σ，逐维 z-score；
  - 分类器：LDA(lsqr, shrinkage=auto) 在**源域全部段**上训练；目标域零标签；
  - 聚合：vote（clip 内多数投票，并列弃权 ITT 记错，主）/ feature_mean（次）；
  - 冻结：先把 clip 级预测写入 `predictions.jsonl` + sha256，再读标签评分（`INV-035` 流程）。
**合规提示**：E-test 此前已被 E3+E4 臂使用（`test_used: reused`），本 run 是又一次复用，
因此结果只能标 `status: dev`、`test_used: reused`，**不得当干净 held-out**。

用法：`.venv-analysis/bin/python tools/seed_e3_etest.py --out runs/<rid>`
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SFREQ = 200.0
DEV = "data/subsets/dev-seed-3000-s11.json"
EVAL = "data/subsets/eval-seed-3000-s4.json"


def ba_itt(y_true, y_pred) -> float:
    vals = []
    for c in sorted(set(y_true)):
        m = np.asarray(y_true) == c
        vals.append(float(np.mean([p == c for p, mm in zip(y_pred, m) if mm])))
    return float(np.mean(vals))


CACHE = Path("/tmp/seed_e3_cache")


def load(manifest: str):
    """带 /tmp 特征缓存（同一 manifest 只算一次 bandpower）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    ck = CACHE / (Path(manifest).stem + ".npz")
    if ck.exists():
        z = np.load(ck, allow_pickle=True)
        return (z["F"], z["y"], z["subj"], z["sess"], z["trials"].astype(int))
    m, X, y, subj, sess, tid, _ = load_subset_any(Path(manifest))
    X = np.asarray(X, dtype=np.float64)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12)
                        for b in BANDS], axis=1)
    out = (F, np.asarray(y), np.asarray(subj), np.asarray(sess), np.asarray(trials))
    np.savez_compressed(ck, F=out[0], y=out[1], subj=out[2], sess=out[3], trials=out[4])
    return out


def z_per_subject(F, subj, subjects):
    out = F.copy()
    for s in subjects:
        idx = np.where(subj == s)[0]
        mu = F[idx].mean(axis=0)
        sd = F[idx].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        out[idx] = (F[idx] - mu) / sd
    return out


def clips_of(subj, sess, trials):
    keys = list(zip(subj.tolist(), sess.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups)
    return order, [np.asarray(groups[k]) for k in order]


def agg_clip(Fn, y, order, idxs, clf, y_c):
    preds, feats = [], []
    for ix in idxs:
        p = clf.predict(Fn[ix])
        cnt = Counter(p); top = cnt.most_common()
        preds.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
        feats.append(clf.predict(Fn[ix].mean(axis=0, keepdims=True))[0])
    yt = [y_c[i] for i in idxs]
    return ba_itt(yt, preds), ba_itt(yt, feats), preds, feats, yt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Fd, yd, subjd, sessd, trd = load(DEV)
    sd = sorted(set(subjd.tolist()))
    Fn_d = z_per_subject(Fd, subjd, sd)
    order_d, idx_d = clips_of(subjd, sessd, trd)
    y_cd = np.asarray([Counter(yd[ix]).most_common(1)[0][0] for ix in idx_d])
    print(f"dev {Fd.shape} clips {len(order_d)} ({time.time()-t0:.0f}s)", flush=True)

    Fe, ye, subje, sesse, tre = load(EVAL)
    se = sorted(set(subje.tolist()))
    Fn_e = z_per_subject(Fe, subje, se)
    order_e, idx_e = clips_of(subje, sesse, tre)
    print(f"eval {Fe.shape} clips {len(order_e)} subjects {se} ({time.time()-t0:.0f}s)", flush=True)

    # 源域训练（全段）
    clf_vote = LDA(solver="lsqr", shrinkage="auto").fit(Fn_d, yd)
    clf_feat = LDA(solver="lsqr", shrinkage="auto").fit(
        np.stack([Fn_d[ix].mean(axis=0) for ix in idx_d]), y_cd)

    # 目标域：per-subject z 已做；零标签预测
    y_ce = np.asarray([Counter(ye[ix]).most_common(1)[0][0] for ix in idx_e])
    preds, feats = [], []
    for ix in idx_e:
        p = clf_vote.predict(Fn_e[ix])
        cnt = Counter(p); top = cnt.most_common()
        preds.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
        feats.append(clf_feat.predict(Fn_e[ix].mean(axis=0, keepdims=True))[0])

    # ---- 冻结（先写预测 + hash，再评分）----
    rows = [{"clip": i, "subject": str(k[0]), "session": str(k[1]), "trial": int(k[2]),
             "pred_vote": (None if p is None else str(p)), "pred_fm": str(f)}
            for i, (k, p, f) in enumerate(zip(order_e, preds, feats))]
    pp = out / "predictions.jsonl"
    pp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    h = hashlib.sha256(pp.read_bytes()).hexdigest()
    freeze = {"predictions_sha256": h, "n_clips": len(order_e), "subjects": se,
              "protocol": "E3 full per-subject z (no target labels); LDA on G-dev all segments",
              "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "test_usage": "E-test 复用（此前 E3+E4 N=20 已用）"}
    (out / "freeze.json").write_text(json.dumps(freeze, indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    print(f"frozen {h[:16]}… clips {len(order_e)}", flush=True)

    # ---- 评分 ----
    vote_ba = ba_itt(y_ce, preds)
    fm_ba = ba_itt(y_ce, feats)
    per_subj = {}
    for s in se:
        sel = [i for i, k in enumerate(order_e) if k[0] == s]
        per_subj[str(s)] = {"n_clips": len(sel),
                            "vote": ba_itt([y_ce[i] for i in sel], [preds[i] for i in sel]),
                            "fm": ba_itt([y_ce[i] for i in sel], [feats[i] for i in sel])}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        pick = rng.choice(se, size=len(se), replace=True)
        sel = [i for i, k in enumerate(order_e) if k[0] in pick]
        try:
            boot.append(ba_itt([y_ce[i] for i in sel], [preds[i] for i in sel]))
        except ZeroDivisionError:
            continue
    res = {"schema": "seed_e3_etest/v1",
           "scope": "SEED E3-only（无目标标签）在 E-test 上的评分；E-test 已复用，非干净 held-out",
           "frozen": freeze,
           "n_clips": int(len(order_e)), "n_subjects": len(se),
           "vote_ba_itt": vote_ba, "feature_mean_ba_itt": fm_ba,
           "vote_ci95_subject_bootstrap": [float(np.percentile(boot, 2.5)),
                                           float(np.percentile(boot, 97.5))],
           "per_subject": per_subj,
           "gdev_reference": {"vote": 0.6566, "fm": 0.7273,
                              "source": "docs/analagent/29-seed-report.md §3.3"},
           "prior_etest_reference": {"E3+E4_N20_vote": 0.6202, "fm": 0.8376,
                                     "status": "E4 退役（INV-035），不可引用"},
           "elapsed_s": round(time.time() - t0, 1)}
    (out / "seed_e3_etest.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                                            encoding="utf-8")
    print(f"E3-only E-test: vote {vote_ba:.4f}  fm {fm_ba:.4f} "
          f"(CI {res['vote_ci95_subject_bootstrap']})", flush=True)
    print("wrote", out / "seed_e3_etest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
