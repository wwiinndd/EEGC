#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""farm_candidates.py — 把 F 臂「折内逐候选打分」的完整矩阵导出来（只读，不训练新模型）。

背景：`pipelines/arm_f_ref.py` 每折会遍历 18 个候选（3 band × 3 特征族 × 2 分类器），
但只把**胜出者**写进 metrics.json。演示台需要看到「18 个候选都被试过、谁赢、赢多少」，
所以这里按同一份代码路径重算一遍，把每折 18 个 inner BA 全导出。

**不改任何既有实现**：全程 import `pipelines.arm_f_ref` 的既有函数与常量，
同样的 manifest / split / seed。跑完会与 `runs/exp004-.../pipeline/metrics.json`
的折内胜出者逐折比对，不一致就报错退出。

用法：.venv/bin/python tools/farm_candidates.py --manifest data/subsets/smoke-bnci2014-004-s3.json \
        --out docs/analagent/mockups/clips/farm.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from arm_f_ref import (  # noqa: E402
    BANDS, CLASSIFIERS, FEATURE_FAMILIES, PLANS, SFREQ,
    balanced_accuracy, bandpass_epochs, build_splits, fit_predict, load_subset,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/subsets/smoke-bnci2014-004-s3.json")
    ap.add_argument("--out", default="docs/analagent/mockups/clips/farm.json")
    ap.add_argument("--reference", default="runs/exp004-basic-f-ref-20261103-043244/pipeline/metrics.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    manifest = ROOT / args.manifest
    m, X, y, y_str, subjects, sessions, trial_ids, idx = load_subset(manifest)
    splits = build_splits(subjects, sessions, trial_ids, idx, X)

    filtered = {band: bandpass_epochs(X, SFREQ, BANDS[band]) for band in BANDS}
    subject_order = sorted(set(subjects.tolist()))

    folds, fit_calls, failures = [], 0, 0
    for fold, test_subject in enumerate(subject_order, 1):
        train_idx = np.where(subjects != test_subject)[0]
        test_idx = np.where(subjects == test_subject)[0]
        inner_subjects = sorted(set(subjects[train_idx].tolist()))

        scores = []
        for band, family, clf in PLANS:
            fs = []
            for val_subject in inner_subjects:
                inner_train = train_idx[subjects[train_idx] != val_subject]
                inner_val = train_idx[subjects[train_idx] == val_subject]
                if len(inner_train) == 0 or len(inner_val) == 0:
                    continue
                try:
                    y_hat, _ = fit_predict(family, clf, filtered[band][inner_train],
                                           y[inner_train], filtered[band][inner_val])
                    fit_calls += 1
                    fs.append(float(balanced_accuracy(y[inner_val], y_hat)))
                except Exception:  # noqa: BLE001
                    failures += 1
            scores.append(float(np.mean(fs)) if fs else -1.0)

        bi = int(np.argmax([(s, -i) for i, s in enumerate(scores)], axis=0)[0]) if False else \
             max(range(len(scores)), key=lambda i: (scores[i], -i))
        band, family, clf = PLANS[bi]
        y_hat, _ = fit_predict(family, clf, filtered[band][train_idx], y[train_idx],
                               filtered[band][test_idx])
        fit_calls += 1
        outer = float(balanced_accuracy(y[test_idx], y_hat))
        folds.append({
            "fold": fold, "test_subject": test_subject, "train_subjects": inner_subjects,
            "scores": [round(s, 4) for s in scores], "best": int(bi),
            "inner_ba": round(scores[bi], 4), "outer_ba": round(outer, 4),
            "n_test": int(len(test_idx)),
        })

    plans = [{"idx": i, "band": b, "family": f, "clf": c} for i, (b, f, c) in enumerate(PLANS)]
    out = {
        "schema": "farm_demo/v1",
        "dataset": {
            "dataset_id": m.get("dataset_id"), "subset_id": m.get("subset_id"),
            "n_trials": int(len(y)), "n_subjects": len(subject_order),
            "n_channels": int(X.shape[1]), "sfreq": SFREQ,
            "classes": m.get("classes") or ["left_hand", "right_hand"],
            "split_manifest_hash": splits["split_manifest_hash"],
            "scheme": "leave-one-subject-out (3 折)",
        },
        "space": {
            "bands": {k: list(v) for k, v in BANDS.items()},
            "families": list(FEATURE_FAMILIES),
            "classifiers": list(CLASSIFIERS),
            "n_plans": len(PLANS),
        },
        "plans": plans,
        "folds": folds,
        "fit_calls": fit_calls,
        "failures": failures,
        "wall_clock_s": round(time.time() - t0, 2),
    }

    # 与既有 run 的折内胜出者比对（防口径漂移）
    ref_path = ROOT / args.reference
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        for got, want in zip(folds, ref.get("selected_plans", [])):
            sp = want["selected_plan"]
            if (got["test_subject"] != want["test_subject"]
                    or abs(got["inner_ba"] - want["inner_ba"]) > 1e-4
                    or abs(got["outer_ba"] - want["outer_ba"]) > 1e-4):
                raise SystemExit(f"与参考 run 不一致：{got} vs {want}")
            w = (sp["band"], sp["family"], sp["classifier"])
            g = (PLANS[got["best"]])
            if w != g:
                raise SystemExit(f"胜出者不一致：{g} vs {w}")
        out["verified_against"] = str(args.reference)
        print("✓ 与参考 run 逐折一致")

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("fit_calls", "failures", "wall_clock_s")}, ensure_ascii=False))
    for f in folds:
        print(f"  fold{f['fold']} test={f['test_subject']} best={PLANS[f['best']]} "
              f"inner={f['inner_ba']} outer={f['outer_ba']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
