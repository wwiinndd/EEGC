#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f_adapt_calib_curve.py — §8.1.3 `F-adapt-fixedN` 校准曲线驱动（纯标准库 + 子进程）。

预注册见 `docs/analagent/08-eval.md` §8.1.3。要点：
- 分类器/特征族/频带**冻结**为全 trial F-adapt 选出的 `decode_plan`；
- 只改测试被试 μ/σ 的估计样本数 N；训练被试始终用全部 trial；
- N=0 等价于 V0（不做 z-score，但用同一冻结 plan）；
- `full` = 全 trial z-score（§8.1.2 正式条件；用于校验实现与冻结 plan 可复现）。

调用 `pipelines/run_f_plan_all.py`（G-dev）或 `pipelines/run_f_plan.py`（跨 manifest E-test），
把每个 (N, seed) 的 predictions 落到 `<out>/<stage>/N<N>-s<seed>/`，再聚合 BA(ITT)。

用法
----
    .venv-analysis/bin/python tools/f_adapt_calib_curve.py \
      --manifest data/subsets/dev-bnci2014-004-s6.json \
      --split runs/<rid>/g/splits.json \
      --selection-dir runs/<rid>/f-arm/selection --plans-dir runs/<rid>/f-arm/plans \
      --labels left_hand,right_hand --n-grid 0,20,40,80,160,full \
      --seeds 20261110,20261111,20261112 --out runs/<rid>/calib-curve/t1-gdev
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv-analysis" / "bin" / "python"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def ba_itt(rows: list[dict], labels: list[str]) -> float | None:
    agg = {c: [0, 0] for c in labels}
    for r in rows:
        yt = str(r["y_true"])
        if yt not in agg:
            raise SystemExit(f"未知 y_true: {yt}")
        agg[yt][0] += 1
        if r.get("decided") and r.get("y_pred") is not None and str(r["y_pred"]) == yt:
            agg[yt][1] += 1
    if any(n == 0 for n, _ in agg.values()):
        return None
    return sum(k / n for n, k in agg.values()) / len(labels)


def run_one(stage_args: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY)] + stage_args + ["--out", str(out)]
    shown = " ".join(cmd)
    print(f"$ {shown}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-2000:] + "\n" + proc.stderr[-4000:] + "\n")
        raise SystemExit(f"子进程失败（exit {proc.returncode}）：{shown}")
    tail = (proc.stdout or "").strip().splitlines()
    if tail:
        print("  " + tail[-1], flush=True)


def adapt_flags(token: str, seed: int) -> list[str]:
    """full=全 trial z-score（§8.1.2）；0=V0（不做 z-score）；N>0=fixed-N。"""
    if token == "full":
        return ["--subject-zscore"]
    n = int(token)
    if n <= 0:
        return []
    return ["--subject-zscore", "--adapt-calib-n", str(n), "--adapt-seed", str(seed)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--plans-dir", required=True)
    ap.add_argument("--test-manifest", default=None, help="给了就是跨 manifest E-test 模式")
    ap.add_argument("--etest-selection-report", default=None)
    ap.add_argument("--etest-plan", default=None)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--n-grid", default="0,20,40,80,160,full")
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    grid = [x.strip() for x in args.n_grid.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    stage = "etest" if args.test_manifest else "gdev"

    common = ["--manifest", args.manifest, "--split", args.split, "--labels", args.labels]
    if args.sfreq is not None:
        common += ["--sfreq", str(args.sfreq)]

    results = []
    for token in grid:
        n = None if token == "full" else int(token)
        for seed in seeds:
            tag = f"N{token}-s{seed}"
            run_dir = out_root / stage / tag
            if args.test_manifest:
                sel = args.etest_selection_report
                plan = args.etest_plan
                if not sel or not plan:
                    raise SystemExit("跨 manifest 模式需要 --etest-selection-report 与 --etest-plan")
                extra = ["--test-manifest", args.test_manifest,
                         "--selection-report", sel, "--decode-plan", plan]
                extra += adapt_flags(token, seed)
                run_one(["pipelines/run_f_plan.py"] + common + extra, run_dir)
            else:
                extra = ["--selection-dir", args.selection_dir, "--plans-dir", args.plans_dir]
                extra += adapt_flags(token, seed)
                run_one(["pipelines/run_f_plan_all.py"] + common + extra, run_dir)
            rows = load_jsonl(run_dir / "predictions.jsonl")
            per_subj = {}
            for s in sorted({str(r["subject_id"]) for r in rows}):
                sub = [r for r in rows if str(r["subject_id"]) == s]
                per_subj[s] = ba_itt(sub, labels)
            results.append({
                "n": token,
                "seed": seed,
                "n_rows": len(rows),
                "ba_itt": ba_itt(rows, labels),
                "per_subject_ba": per_subj,
                "run_dir": str(run_dir),
            })
            print(f"  -> {stage} {tag}: BA={results[-1]['ba_itt']:.4f}", flush=True)

    (out_root / "curve.json").write_text(
        json.dumps({"schema": "f_adapt_calib_curve/v1", "stage": stage, "labels": labels,
                    "grid": grid, "seeds": seeds, "points": results},
                   ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [f"# F-adapt fixed-N 校准曲线（{stage}）", "",
             f"labels: {labels}；seeds: {seeds}；冻结 plan（全 trial F-adapt 选择）", "",
             "| N | seed | BA(ITT) |", "|---|---:|---:|"]
    for r in results:
        lines.append(f"| {r['n']} | {r['seed']} | {r['ba_itt']:.4f} |")
    (out_root / "curve.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_root/'curve.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
