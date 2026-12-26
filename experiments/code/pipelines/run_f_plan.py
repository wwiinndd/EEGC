#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_f_plan.py — 执行一个已选定的臂 F decode_plan

只做三件事：
  1. 校验 decode_plan/v1：候选空间、selection report hash、chosen_rank、steps；
  2. 在训练被试上 fit 选中 plan，在测试被试上预测；
  3. 写 predictions.jsonl + metrics.json。

禁止：写新数值代码、改原语、读测试标签做选择、在 E 阶段生成新 plan。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_f_ref import balanced_accuracy, load_subset  # noqa: E402
from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402
from primitives import (BANDS, CLASSIFIERS, FEATURE_FAMILIES, bandpass_epochs, fit_predict,  # noqa: E402
                        bandpower_multiband_features, fit_predict_features)

ROOT = Path(__file__).resolve().parents[1]


def die(msg: str) -> None:
    raise SystemExit(f"E_F_PLAN: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def derive_steps(steps, bands_map=None):
    if not isinstance(steps, list) or len(steps) not in (2, 3):
        die("steps 必须是 [bandpass?, feature, classifier]（band=raw 时省略 bandpass）")
    band = fam = clf = None
    for step in steps:
        if not isinstance(step, dict):
            die("step 必须是对象")
        pid = step.get("primitive_id")
        params = step.get("params", {})
        if pid == "bandpass":
            band = params.get("band")
        elif pid in ("bandpower", "bandpower5", "covariance", "csp"):
            fam = pid
        elif pid in ("lda", "logreg"):
            clf = pid
        else:
            die(f"未知 primitive_id: {pid}")
    if band is None:
        band = "raw"   # 无 bandpass 步（只允许 bandpower5 这种自带多频带处理的族）
    allowed = set((bands_map or BANDS).keys()) | {"raw"}
    if band not in allowed:
        die(f"band 不在允许集合内: {band}（允许 {sorted(allowed)}）")
    if fam not in FEATURE_FAMILIES and fam != "bandpower5":
        die(f"feature family 不在枚举内: {fam}")
    if clf not in CLASSIFIERS:
        die(f"classifier 不在枚举内: {clf}")
    if band == "raw" and fam != "bandpower5":
        die("band=raw 只允许配 bandpower5")
    return band, fam, clf


def validate(plan, manifest, report, selection_path: Path, split, expected_hash: str | None = None, bands_map=None):
    for key in ("schema", "arm", "round", "fold", "selected_on", "candidate_space", "steps", "selection", "rationale"):
        if key not in plan:
            die(f"decode_plan 缺字段 {key}")
    if plan["schema"] != "decode_plan/v1":
        die("schema 必须是 decode_plan/v1")
    if plan["arm"].get("id") != "F" or plan["arm"].get("decision_rule_source") != "frozen_primitives":
        die("arm 必须是 F / frozen_primitives")
    if plan.get("selected_on") != "inner_fold":
        die("selected_on 必须是 inner_fold")
    if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
        die("rationale 不能为空")
    sel = plan.get("selection", {})
    if sel.get("selection_mode") != "precomputed_report" or sel.get("selection_tool_calls") != 0:
        die("主 F 必须是 precomputed_report + selection_tool_calls=0（A 方案）")
    if sel.get("criterion") != "mean_inner_balanced_accuracy":
        die("criterion 必须是 mean_inner_balanced_accuracy")
    expected = expected_hash or manifest.get("candidate_space_hash")
    if expected_hash is None and plan["candidate_space"].get("n_plans") != 18:
        die("candidate_space.n_plans 必须是 18（全局空间）")
    if plan["candidate_space"].get("hash") != expected:
        die("candidate_space.hash 与期望空间（--space 或 primitives.manifest）不一致")
    if report.get("schema") != "selection_report/v1":
        die("selection report schema 错误")
    if report.get("test_used") is not False:
        die("selection report 必须 test_used=false")
    if report.get("outer_fold") != plan.get("fold"):
        die("plan.fold 与 selection report.outer_fold 不一致")
    if report.get("candidate_space", {}).get("hash") != expected:
        die("selection report 的 candidate_space.hash 与期望空间不一致")
    actual_sha = sha256_file(selection_path)
    if sel.get("selection_report_sha256") != actual_sha:
        die("selection_report_sha256 与文件不一致")
    chosen = sel.get("chosen_rank")
    if not isinstance(chosen, int):
        die("chosen_rank 必须是整数")
    cand = next((c for c in report.get("candidates", []) if c.get("rank") == chosen), None)
    if cand is None:
        die(f"selection report 中没有 rank={chosen} 的候选")
    if cand.get("steps") != plan["steps"]:
        die("plan.steps 与 selection report 中该 rank 的 steps 不一致")
    band, fam, clf = derive_steps(plan["steps"], bands_map)
    if split.get("split_manifest_hash") != report.get("split_manifest_hash"):
        die("split_manifest_hash 与 selection report 不一致")
    return band, fam, clf, cand.get("plan_id", f"p{cand.get('plan_idx'):02d}")


def recording_id_for(session) -> str:
    """数字开头（T1/T2 的 '0'/'0train'）→ rec01..；命名 session（如 SEED）→ rec_<session>。"""
    s = str(session)
    if s[:1].isdigit():
        return f"rec{int(s[0]) + 1:02d}"
    return f"rec_{s}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="执行已选定的 F decode_plan（A 方案）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--selection-report", required=True)
    ap.add_argument("--decode-plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 dataset_task_map 读取（缺字段报错）")
    ap.add_argument("--labels", default=None, help="逗号分隔标签顺序；省略时从 dataset_task_map 读取")
    ap.add_argument("--test-manifest", default=None,
                    help="可选：测试集使用独立 manifest（跨 manifest 训练→评估，如 G-dev→E-test）")
    ap.add_argument("--space", default=None,
                    help="任务级候选空间 YAML（26-task-design §4）；省略时用全局空间")
    ap.add_argument("--subject-zscore", action="store_true",
                    help="F-adapt：特征提取后按被试做 z-score（无标签；transductive）")
    ap.add_argument("--adapt-calib-n", type=int, default=None,
                    help="§8.1.3 fixed-N：测试被试只用 N 条无标签 trial 估计 μ/σ（需配合 --subject-zscore）")
    ap.add_argument("--adapt-seed", type=int, default=None,
                    help="fixed-N 的抽样 seed（逐被试派生；N>0 时必填）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    labels, labels_source = resolve_label_space(Path(args.manifest), args.labels)
    test_manifest_path = Path(args.test_manifest) if args.test_manifest else None
    if test_manifest_path is not None:
        test_sfreq, _ = resolve_sfreq(test_manifest_path, args.sfreq)
        test_labels, _ = resolve_label_space(test_manifest_path, args.labels)
        if test_sfreq != sfreq or test_labels != labels:
            die(f"train/test manifest 口径不一致：sfreq {sfreq} vs {test_sfreq}，labels {labels} vs {test_labels}")

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        die(f"输出已存在：{out}")
    out.mkdir(parents=True, exist_ok=True)

    # Minimal read of the manifest hash; avoids PyYAML dependency in .venv-analysis.
    try:
        text = (ROOT / "pipelines" / "primitives.manifest.yaml").read_text(encoding="utf-8")
    except OSError as exc:
        die(f"无法读取 primitives.manifest.yaml: {exc}")
    m = re.search(r"^candidate_space_hash:\s*([0-9a-f]{64})\s*$", text, re.MULTILINE)
    if not m:
        die("primitives.manifest.yaml 缺 candidate_space_hash")
    manifest = {"candidate_space_hash": m.group(1)}

    split = load_json(Path(args.split))
    selection_path = Path(args.selection_report)
    report = load_json(selection_path)
    plan = load_json(Path(args.decode_plan))
    expected_hash = None
    expected_space_id = None
    bands_map = None
    if args.space:
        from candidate_space import load_space as _load_space
        _space = _load_space(args.space)
        expected_hash = _space["hash"]
        expected_space_id = _space["space_id"]
        bands_map = _space["bands"]
    band, fam, clf, plan_id = validate(plan, manifest, report, selection_path, split,
                                       expected_hash=expected_hash, bands_map=bands_map)
    fold_no = plan["fold"]
    fold = next((f for f in split["folds"] if int(f["fold"]) == fold_no), None)
    if fold is None:
        die(f"split 中没有 fold {fold_no}")
    train_subjects = set(fold["train_subjects"])
    test_subjects = set(fold["test_subjects"])
    if train_subjects & test_subjects:
        die("split train/test 被试重叠")

    m_train, X_tr, y_tr, ystr_tr, subj_tr, sess_tr, tid_tr, _ = load_subset(
        Path(args.manifest), class_names=labels
    )
    subj_tr_arr = np.asarray(subj_tr)
    train_idx = np.where(np.isin(subj_tr_arr, sorted(train_subjects)))[0]
    if len(train_idx) == 0:
        die("train 为空")

    if test_manifest_path is not None:
        if set(map(str, subj_tr_arr.tolist())) != set(map(str, train_subjects)):
            die("跨 manifest 模式下 train manifest 的被试必须恰好等于 split.train_subjects")
        m_test, X_te, y_te, ystr_te, subj_te, sess_te, tid_te, _ = load_subset(
            test_manifest_path, class_names=labels
        )
        subj_te_arr = np.asarray(subj_te)
        if set(map(str, subj_te_arr.tolist())) != set(map(str, test_subjects)):
            die("跨 manifest 模式下 test manifest 的被试必须恰好等于 split.test_subjects")
        if set(map(str, subj_te_arr.tolist())) & train_subjects:
            die("测试被试混入训练集")
        test_idx = np.arange(len(subj_te_arr))
        y_test_int = np.asarray(y_te, dtype=int)
        y_test_str = ystr_te
        test_subject = subj_te
        test_session = sess_te
        test_trial = tid_te
        if band == "raw" or fam == "bandpower5":
            F_tr_all = bandpower_multiband_features(X_tr, sfreq)
            F_te_all = bandpower_multiband_features(X_te, sfreq)
            F_tr, F_te = F_tr_all[train_idx], F_te_all[test_idx]
            if args.subject_zscore:
                from primitives import zscore_by_subject
                F_tr = zscore_by_subject(F_tr, np.asarray(subj_tr)[train_idx])
                F_te = zscore_by_subject(F_te, np.asarray(subj_te)[test_idx],
                                         calib_n=args.adapt_calib_n, seed=args.adapt_seed)
            y_hat, conf = fit_predict_features(F_tr, y_tr[train_idx], F_te, clf)
        else:
            filtered_tr = bandpass_epochs(X_tr, sfreq, BANDS[band])
            filtered_te = bandpass_epochs(X_te, sfreq, BANDS[band])
            y_hat, conf = fit_predict(fam, clf, filtered_tr[train_idx], y_tr[train_idx], filtered_te[test_idx],
                                      subject_ids_train=np.asarray(subj_tr)[train_idx],
                                      subject_ids_test=np.asarray(subj_te)[test_idx],
                                      subject_zscore=args.subject_zscore,
                                      calib_n_test=args.adapt_calib_n,
                                      calib_seed=args.adapt_seed,
                                      sfreq=sfreq)
        n_test_channels = int(X_te.shape[1])
    else:
        X_tr = np.asarray(X_tr)
        subject_arr = subj_tr_arr
        test_idx = np.where(np.isin(subject_arr, sorted(test_subjects)))[0]
        if len(test_idx) == 0:
            die("test 为空")
        if set(subject_arr[test_idx].tolist()) & train_subjects:
            die("测试被试混入训练集")
        if band == "raw" or fam == "bandpower5":
            F_all = bandpower_multiband_features(X_tr, sfreq)
            F_tr, F_te = F_all[train_idx], F_all[test_idx]
            if args.subject_zscore:
                from primitives import zscore_by_subject
                F_tr = zscore_by_subject(F_tr, subject_arr[train_idx])
                F_te = zscore_by_subject(F_te, subject_arr[test_idx],
                                         calib_n=args.adapt_calib_n, seed=args.adapt_seed)
            y_hat, conf = fit_predict_features(F_tr, y_tr[train_idx], F_te, clf)
        else:
            _range = (bands_map or BANDS)[band]
            filtered = bandpass_epochs(X_tr, sfreq, tuple(_range))
            y_hat, conf = fit_predict(fam, clf, filtered[train_idx], y_tr[train_idx], filtered[test_idx],
                                      subject_ids_train=subject_arr[train_idx],
                                      subject_ids_test=subject_arr[test_idx],
                                      subject_zscore=args.subject_zscore,
                                      calib_n_test=args.adapt_calib_n,
                                      calib_seed=args.adapt_seed,
                                      sfreq=sfreq)
        y_test_int = np.asarray(y_tr, dtype=int)
        y_test_str = ystr_tr
        test_subject = subj_tr
        test_session = sess_tr
        test_trial = tid_tr
        n_test_channels = int(X_tr.shape[1])

    predictions = []
    for j, local in enumerate(test_idx):
        predictions.append({
            "trial_id": str(test_trial[local]),
            "subject_id": str(test_subject[local]),
            "recording_id": recording_id_for(test_session[local]),
            "session": str(test_session[local]),
            "fold": fold_no,
            "y_true": str(y_test_str[local]),
            "y_pred": labels[int(y_hat[j])] if y_hat[j] is not None else None,
            "score": float(conf[j]) if conf[j] is not None else None,
            "confidence": float(conf[j]) if conf[j] is not None else None,
            "decided": bool(y_hat[j] is not None),
            "split_digest": split.get("split_manifest_hash"),
            "arm_id": "F",
            "plan_id": plan_id,
        })

    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row in predictions:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    ba = balanced_accuracy(y_test_int[test_idx], np.asarray(y_hat))
    coverage = float(np.mean([p["decided"] for p in predictions]))
    metrics = {
        "arm_id": "F",
        "fold": fold_no,
        "plan_id": plan_id,
        "band": band,
        "feature_family": fam,
        "classifier": clf,
        "n": len(predictions),
        "n_subjects": len(test_subjects),
        "n_channels": n_test_channels,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_manifest": str(test_manifest_path) if test_manifest_path is not None else None,
        "subject_zscore": bool(args.subject_zscore),
        "adapt_calib_n": args.adapt_calib_n,
        "adapt_seed": args.adapt_seed,
        "condition": ("F-adapt-fixedN" if args.adapt_calib_n is not None
                      else ("F-adapt" if args.subject_zscore else "F")),
        "sfreq": sfreq,
        "sfreq_source": sfreq_source,
        "labels": labels,
        "labels_source": labels_source,
        "balanced_accuracy": ba,
        "coverage": coverage,
        "failures": 0,
        "split_manifest_hash": split.get("split_manifest_hash"),
        "selection_report_sha256": sha256_file(selection_path),
        "decode_plan_sha256": sha256_file(Path(args.decode_plan)),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # 过程索引（03-trace §4bis）：F 是确定性执行，过程 = 冻结 plan + selection + split 摘要。
    process = {
        "schema": "process/v1",
        "arm": "F" if not args.subject_zscore else "F-adapt",
        "run_dir": str(out),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "deterministic": True,
        "fold": fold_no,
        "inputs": {
            "manifest": args.manifest,
            "test_manifest": args.test_manifest,
            "split": args.split,
            "split_manifest_hash": split.get("split_manifest_hash"),
            "selection_report": str(selection_path),
            "selection_report_sha256": metrics.get("selection_report_sha256"),
            "decode_plan": args.decode_plan,
            "decode_plan_sha256": metrics.get("decode_plan_sha256"),
            "sfreq": sfreq,
            "labels": labels,
        },
        "candidate_space": ({"space_id": expected_space_id, "hash": expected_hash}
                            if args.space else {"space_id": "global",
                                                "hash": manifest.get("candidate_space_hash")}),
        "plan": {"plan_id": plan_id, "band": band, "feature_family": fam, "classifier": clf,
                 "subject_zscore": bool(args.subject_zscore),
                 "adapt_calib_n": args.adapt_calib_n, "adapt_seed": args.adapt_seed},
        "records": {"predictions": "predictions.jsonl", "metrics": "metrics.json"},
        "notes": ["无逐调用对话：F 不调用 LLM", "选计划过程在 selection_report；执行只用冻结 plan"],
    }
    process.setdefault("labels", {"used_source": True, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "F：源域标签训练/内层选择；目标标签 0"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print(f"wrote {out}: plan={plan_id} BA={ba:.4f} coverage={coverage:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
