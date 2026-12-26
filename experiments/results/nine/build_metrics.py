#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_metrics.py — unified metrics.json for the nine report values.

Reads each <dataset>/predictions.jsonl (+ probabilities.npz) written by the run_*.py
scripts / collect_frozen.py and writes <dataset>/metrics.json via common.compute_metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import compute_metrics  # noqa: E402

CFG = [
    dict(ds="tuab", report_value=0.8461,
         report_protocol="全量 5 折 OOF，记录级聚合",
         pipeline=("all128 (bp80+se16+slope16+tot16) + HGB(300, lr .1, leaves 63)"),
         class_order=[0, 1], class_names=["normal", "abnormal"],
         evaluation_unit="recording (mean window probability > .5)",
         grouping_key="patient (253 val/276 test patients in the report; full cache 2,328 patients)",
         ba_mode="fold_mean",
         notes=("Reported .8461 is the mean of the five fold-level recording BAs; "
                "pooled OOF recording BA is stored as balanced_accuracy_pooled.")),
    dict(ds="tuev", report_value=0.6737,
         report_protocol="全量 5 折 OOF，窗级",
         pipeline="morph224⊕morph2 等权 + StandardScaler+logreg(C=.5, balanced)",
         class_order=[1, 2, 3, 4, 5, 6],
         class_names=["spsw", "gped", "pled", "eyem", "artf", "bckg"],
         evaluation_unit="window",
         grouping_key=("patient prefix (train/val) / recording index (official test; "
                       "no patient key)"),
         ba_mode="fold_mean",
         notes=("Reported .6737 is the mean of the five fold-level window BAs; "
                "pooled OOF is stored as balanced_accuracy_pooled. This is the "
                "full-data CV of the reported pipeline; it is not the one-shot test "
                ".5546.")),
    dict(ds="seed", report_value=0.7911,
         report_protocol="全量 5 折，clip 级（feature_mean）",
         pipeline=("310-D log bandpower + 逐被试×session z（转导）+ LDA(lsqr, shrinkage=auto)"),
         class_order=[0, 1, 2], class_names=["negative", "neutral", "positive"],
         evaluation_unit="clip (trial), feature_mean aggregation",
         grouping_key="subject (sub-01..sub-15)",
         ba_mode="fold_mean",
         notes=("Reported .7911 is the mean of the five fold-level clip BAs; "
                "pooled OOF equals it to 1e-4. Session z uses the evaluated subject's "
                "own unlabelled session statistics (transductive, no target labels).")),
    dict(ds="tusl", report_value=0.7625,
         report_protocol="全量 LOSO 合并 OOF",
         pipeline=("纵向双极 8 对 × 5 带 + StandardScaler + SVC(C=3, balanced)"),
         class_order=[0, 1, 2], class_names=["bckg", "slow", "seiz"],
         evaluation_unit="segment",
         grouping_key="patient (38 patients, LOSO)",
         ba_mode="pooled",
         notes=("Reported .7625 is the pooled OOF over all 299 segments; 9/38 LOSO "
                "folds have a single-class test set and have no fold-level BA.")),
    dict(ds="tdbrain", frozen=True, report_value=0.8498,
         report_protocol="test once（固定 70/30 eval，健康 vs 患者轴）",
         pipeline="5 带切空间 + bandpower(130)；tan5_bp_logreg05（train OOF 选型）",
         class_order=[0, 1], class_names=["healthy", "MDD"],
         evaluation_unit="subject",
         grouping_key="subject (147 eval subjects; one row each)",
         ba_mode="pooled",
         notes=("Frozen fixed 70/30 eval split; test used once in the original run. "
                "Predictions re-executed from the frozen exp108 caches; plan selection "
                "is identical to runs/exp109-tdbrain-models2-20261113.")),
    dict(ds="adftd", report_value=0.8099,
         report_protocol="65 人二分类 LOSO",
         pipeline="5 带 log bandpower + 被试内 z ⊕ raw mean + logreg(C=1)",
         class_order=[0, 1], class_names=["C", "A"],
         evaluation_unit="subject",
         grouping_key="subject (65 A/C subjects, LOSO)",
         ba_mode="pooled",
         notes=("Dev LOSO over the 65-subject A-vs-C subset; not a held-out test. "
                "Same branch as adftd_spatial_dev.py two_class.ref.loso.")),
    dict(ds="bcic", frozen=True, report_value=0.5851,
         report_protocol="test 预注册（转导）",
         pipeline="EA+CORAL+自训练+LDA（bcic-f-e3-transductive-final）",
         class_order=[0, 1, 2, 3], class_names=["feet", "left_hand", "right_hand", "tongue"],
         evaluation_unit="trial",
         grouping_key="subject (2 test subjects A08/A09)",
         ba_mode="pooled",
         notes=("Frozen one-shot test predictions from runs/audit-replay-20261117 "
                "(aggregate_diff verdict=identical); not re-fitted here. Only two "
                "clusters, so no clustered CI is reported.")),
    dict(ds="zyma", frozen=True, report_value=0.7690,
         report_protocol="test 预注册（转导）",
         pipeline="逐被试中心化 + logreg(C=3)（zyma-f-e3-calib-final）",
         class_order=[0, 1], class_names=["rest", "task"],
         evaluation_unit="window",
         grouping_key="subject (5 test subjects)",
         ba_mode="pooled",
         notes=("Frozen one-shot test predictions from runs/audit-replay-20261117 "
                "(aggregate_diff verdict=identical); not re-fitted here. Window BA is "
                "the reported primary metric; file-level BA is not recomputed.")),
    dict(ds="hmc", frozen=True, report_value=0.7334,
         report_protocol="test once",
         pipeline="4 导 30 s + HGB（hmc-f-e2-final）",
         class_order=[0, 1, 2, 3, 4], class_names=["W", "N1", "N2", "N3", "R"],
         evaluation_unit="epoch",
         grouping_key="patient (26 test patients)",
         ba_mode="pooled",
         notes=("Frozen one-shot test predictions from runs/audit-replay-20261117 "
                "(aggregate_diff verdict=identical); not re-fitted here.")),
]


def main():
    out = []
    for c in CFG:
        c = dict(c)
        ds = c.pop("ds")
        res = compute_metrics(ds, **c)
        out.append({k: res[k] for k in (
            "dataset", "n", "n_groups", "report_value", "balanced_accuracy",
            "balanced_accuracy_mode", "balanced_accuracy_ci95", "cohen_kappa",
            "macro_f1", "auc", "ece", "ba_delta_vs_report", "ba_within_0.001",
            "majority_prediction_fraction")})
        print(json.dumps(out[-1], ensure_ascii=False))
    print("\nSUMMARY")
    for r in out:
        print(f"{r['dataset']:9s} n={r['n']:6d} BA={r['balanced_accuracy']:.4f} "
              f"report={r['report_value']:.4f} delta={r['ba_delta_vs_report']:+.4f} "
              f"ok={r['ba_within_0.001']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
