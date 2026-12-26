#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pred_io.py — 一次性 test 的逐 trial 预测落盘（证据层，**不改任何指标计算**）。

背景：2026-11-14 起的一批 benchmark run 只落聚合值（`*_test.json`），
违反 `12-metrics.md` §0 纪律 1 / `INV-032` / `05-data-leakage.md L21`。
本模块只做一件事：把脚本**已经算出来**的逐 trial 数组写盘，供事后重算与审计。

产物（`<out>/predictions/`）：

```
predictions/
  manifest.json                  每个 arm 的字段定义、输入/脚本 sha256、写入时间
  <arm>/predictions.jsonl        每 trial 一行，字段 = 02-core-contract §3.5 的十项
  <arm>/probabilities.npz        prob(n×K) + y_true/y_pred/trial_id（AUC、校准可重算）
```

**这不是 L21 合规产物**，不要按 `report.predictions` 的投影去读它：

- 这些 run 没有 `meta.json` / `splits.json`，因此没有 `split_digest` / `arm_id`，
  也没有 `frozen_at < 首行` 的时间链（事后补写不可能诚实满足 `INV-031`）；
- 字段里的 `fold` 恒为 `1`（一次性 test 视为 holdout 的 test 折，`02` §3.5）；
- 一次运行出主/附两个口径，故按 arm 分目录，而不是 03 §4.7 的根级单文件。

`confidence` 的语义：这些臂是分类器、没有"自报置信度"，此处记 **预测类最大概率**，
并写进 manifest 的 `confidence_definition`；**禁止**把它当作 LLM 自报置信度去和
`claims[].confidence` 之类混算（`02` §3.5 规则 1）。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

SCHEMA = "predictions_evidence/v1"


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _as_int_list(a) -> list:
    return [int(x) for x in np.asarray(a).tolist()]


def write_predictions(out, arms, *, script, inputs, classes, table, extra=None):
    """写 `predictions/` 证据层。

    arms: list of dict，每个含
        name            arm 目录名（`[a-z0-9_-]`）
        trial_id        str 数组，n
        subject_id      str 数组，n
        recording_id    str 数组，n
        y_true          int 数组，n（原始标签值）
        y_pred          int 数组，n（原始标签值）
        prob            float 数组，n×K（列顺序 = `classes`）
        score_kind      `probability_pos`（K=2）或 `probability_predicted_class`
        confidence_kind `max_prob`（默认）或 `one_minus_max_prob`
    classes: 标签值列表，长度 K，顺序与 `prob` 列一致。
    table:   该 run 的产物表（写进 manifest，便于人读）。
    """
    out = Path(out)
    pdir = out / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    classes = [c for c in classes]
    manifest = {
        "schema": SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script": {"path": str(script), "sha256": sha256_file(script)},
        "inputs": [{"path": str(p), "sha256": sha256_file(p)} for p in inputs],
        "classes": classes,
        "n_classes": len(classes),
        "fold_convention": "1 = one-shot test (holdout test fold)",
        "confidence_definition": (
            "max predicted-class probability — 分类器没有自报置信度；"
            "禁止与 claims[].confidence（五档序数）混算，见 02-core-contract §3.5 规则 1"
        ),
        "l21_compliance": "NO — 缺 meta.json / splits.json / split_digest / frozen_at 链",
        "note": table,
        "arms": [],
    }
    for arm in arms:
        name = arm["name"]
        y_true = np.asarray(arm["y_true"]).astype(int)
        y_pred = np.asarray(arm["y_pred"]).astype(int)
        prob = np.asarray(arm["prob"], dtype=np.float64)
        n = len(y_true)
        assert prob.shape == (n, len(classes)), (name, prob.shape, (n, len(classes)))
        assert len(y_pred) == len(arm["trial_id"]) == len(arm["subject_id"]) == n
        sk = arm.get("score_kind", "probability_pos" if len(classes) == 2
                      else "probability_predicted_class")
        if sk == "probability_pos":
            assert len(classes) == 2
            score = prob[:, 1]
        elif sk == "probability_predicted_class":
            score = prob[np.arange(n), np.searchsorted(classes, y_pred)]
        else:
            raise ValueError(f"未知 score_kind: {sk}")
        if arm.get("confidence_kind", "max_prob") == "one_minus_max_prob":
            conf = 1.0 - prob.max(1)
        else:
            conf = prob.max(1)

        d = pdir / name
        d.mkdir(parents=True, exist_ok=True)
        lines = []
        tid = [str(x) for x in arm["trial_id"]]
        sid = [str(x) for x in arm["subject_id"]]
        rid = [str(x) for x in arm["recording_id"]]
        for i in range(n):
            lines.append(json.dumps({
                "trial_id": tid[i],
                "subject_id": sid[i],
                "recording_id": rid[i],
                "seizure_id": None,
                "fold": 1,
                "y_true": int(y_true[i]),
                "y_pred": int(y_pred[i]),
                "score": float(score[i]),
                "confidence": float(conf[i]),
                "decided": True,
            }, ensure_ascii=False))
        pj = d / "predictions.jsonl"
        pj.write_text("\n".join(lines) + "\n", encoding="utf-8")
        npz = d / "probabilities.npz"
        np.savez_compressed(npz, prob=prob, y_true=y_true, y_pred=y_pred,
                            classes=np.array(classes), trial_id=np.array(tid))
        manifest["arms"].append({
            "name": name, "n": n,
            "n_subjects": len(set(sid)),
            "score_kind": sk,
            "confidence_kind": arm.get("confidence_kind", "max_prob"),
            "files": {
                "predictions": {"path": str(pj), "sha256": sha256_file(pj)},
                "probabilities": {"path": str(npz), "sha256": sha256_file(npz)},
            },
        })
    (pdir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def read_predictions(arm_dir):
    """读回一个 arm 目录：返回 (rows, prob, classes)。"""
    arm_dir = Path(arm_dir)
    rows = [json.loads(l) for l in
            (arm_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    d = np.load(arm_dir / "probabilities.npz", allow_pickle=True)
    return rows, d["prob"], [c.item() if hasattr(c, "item") else c for c in d["classes"]]
