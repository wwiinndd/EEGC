#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_1s_dev.py — ADFTD-1：1 s / 256 Hz 分段 + 被试级聚合（3 类 A/C/F，dev-only）。

问题：外部（Uni-NTFM）用 1 s / 256 Hz 段；我们现结果用 10 s / 500 Hz + 切空间（.5969）。
      换成 1 s / 256 Hz 的 5 频带 log bandpower + 被试级聚合后，3 类 BA/Kappa/wF1 变好还是变差？

协议（写死，不在跑后改）：
  - 数据：`/home/argonaut/DataDisk/ADFTD`（BIDS），88 人（A=36 / C=29 / F=23），
    每被试一个 eyes-closed `.set`，19 导 @500 Hz ≈ 600 s；标签 participants.tsv Group；
  - 预处理（每人）：读 `.set` → 取 19 导（`adftd_rf.CH` 顺序）→ **重采样 256 Hz**；
  - 分段：**非重叠 1 s**（主口径）；同一份重采样信号另外切 10 s 作段长对照（不重采样已对齐）；
  - 特征：每段 5 频带 log10 bandpower（welch nperseg=256 → 1 Hz 分辨率；10 s 段用 nperseg=1024）；
  - 被试级聚合两种：段特征 **均值** / **中位数**；另给「段级模型 + 被试内概率均值」口径；
  - 划分（都不是 test，只是 dev）：
      P1 `strat70/30`：与 `adftd_rf.py` 完全相同的确定性分层 70/30（每组按 sid 排序取前 70%）
         → 用于和 .5969 对照（但特征/聚合不同，是**换表示**对照，不是同一 pipeline）；
      P2 `LOSO`：88 折留一被试（只用于被试级特征，快；给出跨被试稳定性）；
  - 分类器：logreg(C=1, balanced) / LDA(lsqr, shrinkage=auto)，StandardScaler 只 fit train；
  - 指标：被试级 BA / Kappa / weighted F1 / 逐类 recall（chance=1/3）。

产出 `runs/<rid>/adftd_1s.json`。
用法：`.venv/bin/python tools/adftd_1s_dev.py --out runs/<rid>/adftd_1s.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score,
                            recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_rf import BANDS, CH, GROUP, subjects  # noqa: E402

CLASSES = ["C", "A", "F"]     # GROUP 映射：C=0, A=1, F=2
FS_TGT = 256.0


def logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def lda():
    return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))


def clf(kind):
    return lda() if kind == "lda" else logreg()


def bandpower(segs: np.ndarray, nper: int) -> np.ndarray:
    """segs (n,ch,t) → (n,5,ch) log10 bandpower（单个 Welch 平均谱）。"""
    f, psd = welch(segs.astype(np.float64), fs=FS_TGT, nperseg=min(nper, segs.shape[-1]),
                   noverlap=0, axis=-1)
    out = np.empty((len(segs), len(BANDS), segs.shape[1]), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        out[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return out


def subject_feats(path: Path) -> dict[str, np.ndarray]:
    """一个被试：重采样 256 Hz，返回 1 s / 10 s 的段特征 (n,5,19)。"""
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    if len(idx) != len(CH):
        raise SystemExit(f"{path.name}: 缺导 {sorted(set(CH) - set(names))}")
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()
    out = {}
    for seg_s, nper in ((1, 256), (10, 1024)):
        n = data.shape[1] // int(seg_s * FS_TGT)
        segs = data[:, : n * int(seg_s * FS_TGT)].reshape(len(idx), n,
                                                          int(seg_s * FS_TGT)).transpose(1, 0, 2)
        out[f"{seg_s}s"] = bandpower(segs, nper)
    return out


def metrics(y: np.ndarray, pred: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """被试级指标 + 被试聚类 bootstrap 95% CI（重抽被试）。"""
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    rng = np.random.default_rng(seed)
    bas = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], pred[idx]
        if len(np.unique(yy)) < 2:
            continue
        bas.append(balanced_accuracy_score(yy, pp))
    ci = [float(np.percentile(bas, 2.5)), float(np.percentile(bas, 97.5))] if bas else None
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "ba_ci95_subject_bootstrap": ci, "n_boot": len(bas),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def split_7030(items: list[dict]) -> tuple[list[int], list[int]]:
    """与 adftd_rf.py 逐字相同的确定性分层 70/30（返回索引）。"""
    train, test = [], []
    for g in sorted(GROUP.values()):
        gi = [i for i, it in enumerate(items) if it["group"] == g]
        gi = sorted(gi, key=lambda i: items[i]["sid"])
        k = max(1, int(round(len(gi) * 0.7)))
        train += gi[:k]
        test += gi[k:]
    return train, test


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个被试（冒烟）")
    args = ap.parse_args(argv)
    items = subjects()
    if args.limit:
        items = items[: args.limit]
    print(f"subjects {len(items)} groups "
          f"{ {CLASSES[g]: sum(1 for it in items if it['group'] == g) for g in sorted(GROUP.values())} }",
          flush=True)

    feats: list[dict] = []
    t0 = time.time()
    for k, it in enumerate(items, 1):
        feats.append(subject_feats(it["path"]))
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} feats, {time.time() - t0:.0f}s", flush=True)

    ys = np.array([it["group"] for it in items])
    train, test = split_7030(items)
    tr = np.array(train)
    te = np.array(test)

    cfgs = []
    for seg in ("1s", "10s"):
        for agg in ("mean", "median"):
            for kind in ("logreg", "lda"):
                cfgs.append((seg, agg, kind))
    results: dict[str, dict] = {}
    def agg_feat(idx: list[int], seg: str, agg: str) -> np.ndarray:
        rows = [(np.median(feats[i][seg], axis=0) if agg == "median"
                 else feats[i][seg].mean(axis=0)).reshape(-1) for i in idx]
        return np.stack(rows)

    for seg, agg, kind in cfgs:
        Ztr = agg_feat(train, seg, agg)
        Zte = agg_feat(test, seg, agg)
        mdl = clf(kind).fit(Ztr, ys[tr])
        r = metrics(ys[te], mdl.predict(Zte))
        r.update({"unit": "subject", "segment_s": float(seg[:-1]), "aggregate": agg,
                  "clf": kind, "split": "strat70/30 (adftd_rf identical split)"})
        results[f"{seg}_{agg}_{kind}_7030"] = r
        print(f"{seg} {agg} {kind}  BA {r['ba']:.4f} K {r['kappa']:.4f}", flush=True)

    # 段级模型 → 被试内概率均值
    for seg in ("1s", "10s"):
        Xtr = np.concatenate([feats[i][seg].reshape(len(feats[i][seg]), -1) for i in train])
        ytr = np.concatenate([[ys[i]] * len(feats[i][seg]) for i in train])
        mdl = logreg().fit(Xtr, ytr)
        pred = []
        for i in test:
            p = mdl.predict_proba(feats[i][seg].reshape(len(feats[i][seg]), -1))
            pred.append(int(p.mean(axis=0).argmax()))
        r = metrics(ys[te], np.array(pred))
        r.update({"unit": "subject", "segment_s": float(seg[:-1]),
                  "aggregate": "segment-model + mean prob", "clf": "logreg",
                  "split": "strat70/30 (adftd_rf identical split)"})
        results[f"{seg}_segprobmean_7030"] = r
        print(f"{seg} segprobmean  BA {r['ba']:.4f} K {r['kappa']:.4f}", flush=True)

    # LOSO（被试级特征，快）
    for seg in ("1s", "10s"):
        for agg in ("mean", "median"):
            Zall = agg_feat(list(range(len(items))), seg, agg)
            pred = np.empty(len(items), dtype=int)
            for i in range(len(items)):
                m = np.arange(len(items)) != i
                mdl = logreg().fit(Zall[m], ys[m])
                pred[i] = int(mdl.predict(Zall[i:i + 1])[0])
            r = metrics(ys, pred)
            r.update({"unit": "subject", "segment_s": float(seg[:-1]), "aggregate": agg,
                      "clf": "logreg", "split": "LOSO (88 folds)"})
            results[f"{seg}_{agg}_logreg_LOSO"] = r
            print(f"LOSO {seg} {agg}  BA {r['ba']:.4f} K {r['kappa']:.4f}", flush=True)

    # 配对 bootstrap：LOSO 下 (10s median) − (1s mean) 的 BA 差（同一批被试）
    def loso_pred(seg: str, agg: str) -> np.ndarray:
        Zall = agg_feat(list(range(len(items))), seg, agg)
        pr = np.empty(len(items), dtype=int)
        for i in range(len(items)):
            m = np.arange(len(items)) != i
            pr[i] = int(logreg().fit(Zall[m], ys[m]).predict(Zall[i:i + 1])[0])
        return pr

    p1 = loso_pred("1s", "mean")
    p10 = loso_pred("10s", "median")
    rng = np.random.default_rng(0)
    deltas = []
    for _ in range(2000):
        idx = rng.integers(0, len(ys), len(ys))
        if len(np.unique(ys[idx])) < 2:
            continue
        deltas.append(float(balanced_accuracy_score(ys[idx], p1[idx]))
                      - float(balanced_accuracy_score(ys[idx], p10[idx])))
    paired = {"diff_definition": "BA(1s mean LOSO) − BA(10s median LOSO)",
              "point": float(balanced_accuracy_score(ys, p1)
                             - balanced_accuracy_score(ys, p10)),
              "ci95": [float(np.percentile(deltas, 2.5)),
                       float(np.percentile(deltas, 97.5))] if deltas else None,
              "note": "同一批 88 被试的配对 bootstrap；区间跨 0 = 段长差异不可分辨"}

    out = {
        "paired_bootstrap_loso_1s_vs_10s": paired,
        "schema": "adftd_1s_dev/v1",
        "scope": "ADFTD 3 类 A/C/F dev-only（88 人）；无 test 评分；仅用 70/30 与 LOSO",
        "data": {"subjects": len(items),
                 "group_counts": {CLASSES[g]: int((ys == g).sum()) for g in sorted(GROUP.values())},
                 "channels": len(CH), "channel_order": CH,
                 "native_fs": 500.0, "resampled_fs": FS_TGT,
                 "bands": BANDS, "segments": [1.0, 10.0],
                 "segments_per_subject_1s_typical": int(len(feats[0]["1s"]))},
        "split": {"7030": {"train": len(train), "test": len(test),
                           "train_groups": {CLASSES[g]: int(sum(1 for i in train if ys[i] == g))
                                            for g in sorted(GROUP.values())},
                           "test_groups": {CLASSES[g]: int(sum(1 for i in test if ys[i] == g))
                                           for g in sorted(GROUP.values())}},
                  "type": "stratified 70/30, deterministic by sorted sid (same as adftd_rf.py)"},
        "results": results,
        "anchors": {"ours_tangent_10s_500hz_subject_BA": 0.5969,
                    "unie_ntfm_reported_65_subj_3class": 0.7568,
                    "note": "两者都不与本轮同 pipeline；.5969 是切空间 10 s 的固定 test（已用尽），"
                            "Uni 的 65 人是另一队列子集（不可复现），只能作量级参考"},
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
