#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_r_rules.py — 臂 R：冻结 AB-R 规则库的确定性 evaluator（T1 / T2 共用）。

默认（T1，3 通道，left_hand/right_hand）保持 EXP-010 的行为：
  delta = C4 mu/beta log power - C3 mu/beta log power
  delta > 0 -> right_hand; < 0 -> left_hand
  confidence = clip(|delta| / scale, 0, 1); 无训练拟合，无测试标签选择。

T2（15 通道，feet/right_hand）需要显式给出通道轴与正类：
  delta = P(C3) - P(Cz)（假定 C3=5, Cz=7；见 dataset_task_map.yaml 的 channels）
  delta > 0 -> feet; < 0 -> right_hand
  依据 AB-R-T2 PR-001/PR-002：right_hand 时左半球手区（C3）ERD、中线足区（Cz）ERS；
  feet 时相反。7-8 Hz 不参与（PR-003）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datetime import datetime, timezone
import yaml

from arm_f_ref import balanced_accuracy
from dataset_meta import parse_delta_channels, resolve_channel_layout, resolve_label_space, resolve_sfreq
from primitives import bandpass_epochs
from subset_any import load_subset_any

ROOT = Path(__file__).resolve().parents[1]
T1_LABELS = ["left_hand", "right_hand"]


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def band_from_rules(rules: dict, key: str, default):
    for rule in rules.get("rules", []):
        params = rule.get("params", {})
        if key in params and params[key].get("allowed_range"):
            lo, hi = params[key]["allowed_range"][:2]
            return float(lo), float(hi), rule.get("id")
    return default[0], default[1], None


def load_subset_checked(manifest_path: Path):
    """校验 source 三个文件的 sha256，再按 manifest 行号取 trial（与 arm_f_ref 同口径）。"""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for key in ("x", "labels", "meta"):
        path = Path(m["source"][key]["path"])
        if sha256_file(path) != m["source"][key]["sha256"]:
            raise SystemExit(f"source.{key} sha256 不符：{path}")
    return load_subset_any(manifest_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="臂 R：AB-R 规则 evaluator（T1/T2）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sfreq", type=float, default=None,
                    help="采样率；省略时从 dataset_task_map 读取（缺字段报错）")
    ap.add_argument("--labels", default=None, help="逗号分隔标签顺序；省略时从 dataset_task_map 读取")
    ap.add_argument("--delta-channels", default=None,
                    help="两个通道索引：delta = P(第一个) - P(第二个)；T1 默认 2,0")
    ap.add_argument("--positive-label", default=None,
                    help="delta > 0 对应的标签；T1 默认 right_hand，其他数据集必须显式给")
    ap.add_argument("--rule-id", default="PR-002")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--abstain-margin", type=float, default=0.02)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    labels, labels_source = resolve_label_space(Path(args.manifest), args.labels)
    label_to_int = {label: i for i, label in enumerate(labels)}

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}")
    out.mkdir(parents=True, exist_ok=True)

    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    if rules.get("schema") != "prior_rules/v1":
        raise SystemExit("rules schema 必须是 prior_rules/v1")
    mu = band_from_rules(rules, "mu_band", (8.0, 12.0))
    beta = band_from_rules(rules, "beta_band", (18.0, 26.0))
    if len(mu) != 3 or len(beta) != 3:
        raise SystemExit("band parse failed")

    m, X, y_str, subjects, sessions, trial_ids, idx = load_subset_checked(Path(args.manifest))
    unknown = sorted(set(map(str, y_str)) - set(labels))
    if unknown:
        raise SystemExit(f"manifest 含标签集外标签：{unknown}（labels={labels}）")
    n_ch = int(X.shape[1])
    a, b = parse_delta_channels(args.delta_channels, n_ch)
    if args.positive_label is None:
        if labels == T1_LABELS and (a, b) == (2, 0):
            positive_label = "right_hand"
        else:
            raise SystemExit("非 T1 默认轴必须显式给 --positive-label")
    else:
        positive_label = args.positive_label
    if positive_label not in label_to_int:
        raise SystemExit(f"--positive-label {positive_label!r} 不在标签集 {labels}")
    negative_label = next(label for label in labels if label != positive_label)

    channel_layout = resolve_channel_layout(Path(args.manifest))
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    filtered = {
        "mu": bandpass_epochs(X, sfreq, (mu[0], mu[1])),
        "beta": bandpass_epochs(X, sfreq, (beta[0], beta[1])),
    }
    deltas = {}
    for band in ("mu", "beta"):
        logp = np.log(np.var(filtered[band], axis=-1) + 1e-12)
        deltas[band] = logp[:, a] - logp[:, b]
    delta = (deltas["mu"] + deltas["beta"]) / 2.0

    predictions = []
    for fold in split["folds"]:
        test_subjects = set(fold["test_subjects"])
        for i, subject in enumerate(subjects):
            if subject not in test_subjects:
                continue
            d = float(delta[i])
            decided = abs(d) >= args.abstain_margin
            y_pred = None if not decided else (positive_label if d > 0 else negative_label)
            predictions.append({
                "trial_id": str(trial_ids[i]),
                "subject_id": str(subject),
                "recording_id": f"rec{int(str(sessions[i])[0]) + 1:02d}",
                "session": str(sessions[i]),
                "fold": int(fold["fold"]),
                "y_true": str(y_str[i]),
                "y_pred": y_pred,
                "score": float(np.clip(abs(d) / args.scale, 0.0, 1.0)),
                "confidence": float(np.clip(abs(d) / args.scale, 0.0, 1.0)),
                "decided": bool(decided),
                "rule_id": args.rule_id,
                "rule_margin": d,
                "params_resolved": {
                    "mu_band": list(mu[:2]), "beta_band": list(beta[:2]),
                    "scale": args.scale, "abstain_margin": args.abstain_margin,
                },
                "split_digest": split.get("split_manifest_hash"),
                "arm_id": "R",
            })

    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row in predictions:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    decided = [p for p in predictions if p["decided"]]
    if decided:
        yt = np.asarray([label_to_int[p["y_true"]] for p in decided])
        yp = np.asarray([label_to_int[p["y_pred"]] for p in decided])
        ba = balanced_accuracy(yt, yp)
    else:
        ba = None
    metrics = {
        "arm_id": "R",
        "n": len(predictions),
        "n_decided": len(decided),
        "coverage": len(decided) / len(predictions) if predictions else 0.0,
        "balanced_accuracy_decided": ba,
        "n_subjects": len({p["subject_id"] for p in predictions}),
        "n_channels": n_ch,
        "sfreq": sfreq,
        "sfreq_source": sfreq_source,
        "labels": labels,
        "labels_source": labels_source,
        "delta_channels": [a, b],
        "positive_label": positive_label,
        "rule_id": args.rule_id,
        "channel_layout": channel_layout,
        "rules_sha256": sha256_file(Path(args.rules)),
        "split_manifest_hash": split.get("split_manifest_hash"),
        "params_resolved": {
            "mu_band": list(mu[:2]), "beta_band": list(beta[:2]),
            "scale": args.scale, "abstain_margin": args.abstain_margin,
            "delta_channels": [a, b], "positive_label": positive_label,
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # 过程索引（03-trace §4bis）：R 是确定性求值器，过程信息逐 trial 已写入 predictions 的
    # rule_id / rule_margin / params_resolved；这里给出文件级入口与解析后的参数快照。
    process = {
        "schema": "process/v1",
        "arm": "R",
        "run_dir": str(out),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "deterministic": True,
        "inputs": {
            "manifest": args.manifest,
            "split": args.split,
            "rules": args.rules,
            "rules_sha256": sha256_file(Path(args.rules)),
            "sfreq": sfreq,
            "sfreq_source": sfreq_source,
            "labels": labels,
            "channel_layout": channel_layout,
        },
        "params_resolved": {
            "mu_band": list(mu[:2]), "beta_band": list(beta[:2]),
            "delta_channels": [a, b], "positive_label": positive_label,
            "abstain_margin": args.abstain_margin, "scale": args.scale,
        },
        "records": {"predictions": "predictions.jsonl", "metrics": "metrics.json"},
        "per_trial_fields": ["rule_id", "rule_margin", "score", "decided", "params_resolved"],
        "notes": [
            "无逐调用对话：R 不调用 LLM",
            "规则命中与 margin 在 predictions.jsonl 每一行；规则原文哈希见 inputs.rules_sha256",
        ],
    }
    process.setdefault("labels", {"used_source": True, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "R：规则来自文献；参数校准用训练折标签；目标标签 0"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print(f"wrote {out}: n={len(predictions)} coverage={metrics['coverage']:.4f} BA(decided)={ba}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
