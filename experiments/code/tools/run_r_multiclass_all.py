#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_r_multiclass_all.py — 多分类 R 求值器的多折驱动（每折独立进程）。

为什么单独进程：`run_r_multi_rules.py` 在**同一进程内连续跑多折**时，第二折的校准会异常
变慢（2026-11-11 实测：单折 6 s，两折时第二折 >45 s 仍未完成）。这里按折起独立子进程，
与 `select_plan_all.py` 的“每折独立”模式一致；折级产物在各 `fold-<k>/` 下，最后合并
predictions 并调用 `tools/report_metrics.py` 重算指标。

用法
----
    .venv-analysis/bin/python tools/run_r_multiclass_all.py \
      --manifest data/subsets/dev-seed-180-s11.json \
      --split runs/<rid>/g-dev/splits.json \
      --rules experiments/EXP-043-ab-r-seed/items/ab-r-seed-candidate.yaml \
      --out runs/<rid>/r-arm --labels negative,neutral,positive --sfreq 200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-analysis" / "bin" / "python"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--test-manifest", default=None)
    ap.add_argument("--evaluator", choices=("auto", "v1", "v2"), default="auto",
                    help="按 rules 的 evaluator.kind 自动选 v1/v2 求值器（默认 auto）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}（加 --overwrite）")
    out.mkdir(parents=True, exist_ok=True)
    rules_kind = (yaml.safe_load(Path(args.rules).read_text(encoding="utf-8")).get("evaluator") or {}).get("kind")
    if args.evaluator == "auto":
        script = "pipelines/run_r_multi_rules_v2.py" if rules_kind == "r_multiclass_v2" else "pipelines/run_r_multi_rules.py"
    else:
        script = f"pipelines/run_r_multi_rules{'_v2' if args.evaluator == 'v2' else ''}.py"
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    folds = sorted({int(f["fold"]) for f in split["folds"]}) if not args.test_manifest else [1]

    fold_dirs = []
    for fold in folds:
        fd = out / f"fold-{fold}"
        cmd = [str(PYTHON), script,
               "--manifest", args.manifest, "--split", args.split,
               "--rules", args.rules, "--labels", args.labels, "--out", str(fd)]
        if args.sfreq is not None:
            cmd += ["--sfreq", str(args.sfreq)]
        if args.test_manifest:
            cmd += ["--test-manifest", args.test_manifest]
        else:
            cmd += ["--outer-fold", str(fold)]
        print("$", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write((proc.stdout or "")[-2000:] + "\n" + (proc.stderr or "")[-4000:] + "\n")
            raise SystemExit(f"fold {fold} 失败（exit {proc.returncode}）")
        print("  " + (proc.stdout or "").strip().splitlines()[-1], flush=True)
        fold_dirs.append(fd)

    preds = []
    for fd in fold_dirs:
        for line in (fd / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                preds.append(json.loads(line))
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")

    fold_params = []
    for fd in fold_dirs:
        m = json.loads((fd / "metrics.json").read_text(encoding="utf-8"))
        fold_params.extend(m.get("fold_params") or [])

    # 统一指标（标准库实现）
    subprocess.run([sys.executable, "tools/report_metrics.py", "--pred", f"R={out/'predictions.jsonl'}",
                    "--labels", args.labels, "--out", str(out / "metrics")],
                   cwd=ROOT, check=True, capture_output=True, text=True)

    # v2 汇总（binary neutral-vs-rest、通道状态、names 依赖）
    fold_metas = [json.loads((fd / "metrics.json").read_text(encoding="utf-8")) for fd in fold_dirs]
    v2_extra = {}
    if rules_kind == "r_multiclass_v2":
        bin_pred = [p for p in preds if "binary_y_pred" in p]
        vals = {}
        for c in ("neutral", "emotional"):
            ys = [q for q in bin_pred if (q["y_true"] == "neutral") == (c == "neutral")]
            if ys:
                vals[c] = float(np.mean([q["binary_y_pred"] == c for q in ys]))
        v2_extra = {
            "evaluator": "r_multiclass_v2",
            "names_available": any(m.get("names_available") for m in fold_metas),
            "channel_mapping": fold_metas[0].get("channel_mapping") if fold_metas else None,
            "binary_neutral_vs_emotional": {
                "decision": "neutral_if_neutral_top_else_emotional",
                "n": len(bin_pred),
                "balanced_accuracy": float(np.mean(list(vals.values()))) if vals else None,
            },
        }
        (out / "v2_summary.json").write_text(json.dumps(v2_extra, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8")
    process = {
        "schema": "process/v1",
        "arm": "R",
        "run_dir": str(out),
        "deterministic": True,
        "evaluator": rules_kind or "r_multiclass_v1",
        "driver": "tools/run_r_multiclass_all.py（每折独立进程）",
        "inputs": {"manifest": args.manifest, "split": args.split, "rules": args.rules,
                   "rules_sha256": sha256_file(Path(args.rules)),
                   "test_manifest": args.test_manifest, "labels": args.labels},
        "fold_params": fold_params,
        "v2_summary": v2_extra or None,
        "records": {"predictions": "predictions.jsonl", "metrics": "metrics/metrics.json",
                    "per_fold": "fold-<k>/{predictions,metrics,process}.json"},
        "notes": ["每次 fetch 都是确定性求值；校准只在训练折内（inner LOSO）",
                  "每折独立进程：规避同进程多折时的异常变慢（见工具 docstring）"],
    }
    process.setdefault("labels", {"used_source": True, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "R 汇总：目标标签 0"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    print(f"wrote {out}: {len(preds)} predictions, {len(folds)} folds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
