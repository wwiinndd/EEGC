#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""floor_random.py — 地板条件 A：`Floor-random`（随机决策，§8.1.4）。

预注册见 `docs/analagent/08-eval.md` §8.1.4：
- 与目标条件**完全相同**的 trial 集合（从该条件的 predictions.jsonl 复制 trial_id /
  subject_id / session / y_true）；
- 逐 trial 均匀随机抽一个声明类，逐 trial 独立，固定 seed；
- coverage 恒 1.0、不弃权；主指标 BA(ITT) + 被试聚类 bootstrap 95% CI；
- 只作地板，**不得**混进 R/F/L 主表。

用法
----
    .venv/bin/python tools/floor_random.py \
      --from-pred runs/<rid>/l-arm/predictions.jsonl --labels left_hand,right_hand \
      --seeds 20261016,20261017,20261018 --out runs/<floor-rid>
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def ba_itt(rows: list[dict], labels: list[str]) -> float | None:
    agg = {c: [0, 0] for c in labels}
    for r in rows:
        yt = str(r["y_true"])
        agg[yt][0] += 1
        if str(r["y_pred"]) == yt:
            agg[yt][1] += 1
    if any(n == 0 for n, _ in agg.values()):
        return None
    return sum(k / n for n, k in agg.values()) / len(labels)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-pred", required=True, help="复制 trial 集合与真值的 predictions.jsonl")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seeds", default="20261016,20261017,20261018")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    src = load_jsonl(Path(args.from_pred))
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = {"schema": "floor_random/v1", "source_predictions": str(args.from_pred),
               "labels": labels, "seeds": seeds, "runs": []}
    for seed in seeds:
        rng = random.Random(f"floor-random:{seed}")
        run_dir = out / f"seed-{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        preds = []
        for r in src:
            preds.append({
                "trial_id": r["trial_id"],
                "subject_id": r["subject_id"],
                "session": r.get("session"),
                "recording_id": r.get("recording_id"),
                "y_true": r["y_true"],
                "y_pred": labels[rng.randrange(len(labels))],
                "score": None,
                "confidence": None,
                "decided": True,
                "arm_id": "Floor-random",
                "floor_seed": seed,
            })
        with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
            for p in preds:
                fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
        # 指标复用统一实现
        subprocess.run([sys.executable, "tools/report_metrics.py",
                        "--pred", f"Floor-random={run_dir/'predictions.jsonl'}",
                        "--labels", args.labels, "--out", str(run_dir / "metrics")],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        # 被试聚类 CI
        subprocess.run([sys.executable, "tools/ci_subject_bootstrap.py",
                        "--pred", f"Floor-random={run_dir/'predictions.jsonl'}",
                        "--labels", args.labels, "--bootstrap", "10000", "--seed", str(seed),
                        "--out", str(run_dir / "ci")],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        ba = ba_itt(preds, labels)
        summary["runs"].append({"seed": seed, "ba_itt": ba, "n": len(preds),
                                "run_dir": str(run_dir)})
        print(f"seed {seed}: n={len(preds)} BA(ITT)={ba:.4f}")

    (out / "floor.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
