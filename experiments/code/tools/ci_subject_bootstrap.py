#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ci_subject_bootstrap.py — 被试级（cluster）bootstrap CI 与被试配对比较（纯标准库）。

依据
----
- `docs/analagent/12-metrics.md` §0 纪律 2（区间必须按分组键聚类，禁止把同一被试的
  trial 当独立样本）、§2.2（balanced_accuracy 的 ITT 口径）；
- `docs/analagent/08-eval.md` §9.3（CI）/§9.4（配对与置换）；
- `notes/session-handoff-2026-11-06.md` §5 P1（固定 N 校准 + 被试级 CI，不要 trial 级）。

做什么
------
1. 单臂：按 `subject_id` 聚类重抽样 → 主指标 `balanced_accuracy` 的 95% CI；
   同时报逐被试 BA（小样本下 CI 不可靠，逐被试值必须并列）。
2. 双臂配对：**同一组被试重抽样**同时应用到两臂 → `BA_A − BA_B` 的 95% CI 与
   `P(diff>0)`；要求两臂 trial 集合逐 trial 相同（否则拒绝，不静默对齐）。
3. 配对 McNemar（精确二项，未判定 trial 单独计数）——**只作诊断**：trial 不是独立
   样本，不得据此做总体显著性声明。

口径
----
- 主指标 `balanced_accuracy` 用 **ITT**（未判定记 0 分；分母含弃权项）；
- 弃权（`decided=false`）计入分母、不计入 TP；`coverage` 并列报告；
- BA 的类集合在重抽样里**冻结**为该臂全部声明类；重抽样若缺类则该 replicate 作废
  （并记录作废数），不重新归一。

用法
----
    .venv/bin/python tools/ci_subject_bootstrap.py \
      --pred F=runs/x/predictions.jsonl --pred F-adapt=runs/y/predictions.jsonl \
      --labels left_hand,right_hand --bootstrap 10000 --seed 20261016 --out runs/z/ci
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ba_counts(rows: list[dict], labels: list[str]) -> float | None:
    """ITT balanced accuracy：逐类 recall（分母=该类全部 trial，未判定算错）取宏平均。"""
    rec = {c: [0, 0] for c in labels}  # [support, correct]
    for r in rows:
        yt = str(r["y_true"])
        rec[yt][0] += 1
        if r.get("decided") and r.get("y_pred") is not None and str(r["y_pred"]) == yt:
            rec[yt][1] += 1
    recalls = []
    for c in labels:
        n, k = rec[c]
        if n == 0:
            return None
        recalls.append(k / n)
    return sum(recalls) / len(recalls)


def ba_itt(rows: list[dict], labels: list[str]) -> float | None:
    return ba_counts(rows, labels)


def cluster_bootstrap(rows, labels, n_boot, rng):
    by_subj = defaultdict(list)
    for r in rows:
        by_subj[str(r["subject_id"])].append(r)
    keys = sorted(by_subj)
    point = ba_itt(rows, labels)
    vals, dropped = [], 0
    for _ in range(n_boot):
        pick = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        sample = [r for k in pick for r in by_subj[k]]
        v = ba_itt(sample, labels)
        if v is None:
            dropped += 1
            continue
        vals.append(v)
    vals.sort()
    return point, vals, dropped, keys, by_subj


def pct(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def paired_bootstrap(rows_a, rows_b, labels, n_boot, rng):
    """两臂配对：同一被试重抽样同时作用两臂；要求 trial 集合相同。"""
    ta = {str(r["trial_id"]): r for r in rows_a}
    tb = {str(r["trial_id"]): r for r in rows_b}
    if set(ta) != set(tb):
        only_a = len(set(ta) - set(tb))
        only_b = len(set(tb) - set(ta))
        raise SystemExit(f"两臂 trial 集合不同（A独有 {only_a}，B独有 {only_b}）；配对比较拒绝执行")
    by_subj = defaultdict(list)
    for tid, r in ta.items():
        by_subj[str(r["subject_id"])].append(tid)
    keys = sorted(by_subj)
    diffs, ba_a_vals, ba_b_vals = [], [], []
    dropped = 0
    for _ in range(n_boot):
        pick = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        tids = [t for k in pick for t in by_subj[k]]
        ra = [ta[t] for t in tids]
        rb = [tb[t] for t in tids]
        va, vb = ba_itt(ra, labels), ba_itt(rb, labels)
        if va is None or vb is None:
            dropped += 1
            continue
        ba_a_vals.append(va)
        ba_b_vals.append(vb)
        diffs.append(va - vb)
    diffs.sort()
    return diffs, ba_a_vals, ba_b_vals, dropped


def mcnemar(rows_a, rows_b):
    """配对 McNemar（精确二项）：只在两臂都 decided 且真值可用的 trial 上算。"""
    tb = {str(r["trial_id"]): r for r in rows_b}
    n01 = n10 = 0
    for ra in rows_a:
        rb = tb.get(str(ra["trial_id"]))
        if rb is None:
            continue
        if not (ra.get("decided") and rb.get("decided")):
            continue
        if ra.get("y_pred") is None or rb.get("y_pred") is None:
            continue
        yt = str(ra["y_true"])
        a_ok = str(ra["y_pred"]) == yt
        b_ok = str(rb["y_pred"]) == yt
        if a_ok and not b_ok:
            n10 += 1
        elif b_ok and not a_ok:
            n01 += 1
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p_exact": None}
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n) * 2
    return {"n01": n01, "n10": n10, "p_exact": min(1.0, p)}


def arm_block(rows, labels, n_boot, rng_master, seed_label):
    rng = random.Random(f"{rng_master}:{seed_label}")
    point, vals, dropped, keys, by_subj = cluster_bootstrap(rows, labels, n_boot, rng)
    per_subj = {}
    for k in keys:
        per_subj[k] = {
            "n": len(by_subj[k]),
            "ba_itt": ba_itt(by_subj[k], labels),
            "coverage": sum(1 for r in by_subj[k] if r.get("decided") and r.get("y_pred") is not None) / len(by_subj[k]),
        }
    return {
        "n": len(rows),
        "n_subjects": len(keys),
        "ba_itt": point,
        "ci95": [pct(vals, 0.025), pct(vals, 0.975)],
        "ci_method": "subject_cluster_bootstrap",
        "n_boot": n_boot,
        "n_boot_dropped": dropped,
        "per_subject": per_subj,
    }


def fmt(x, nd=4):
    return "null" if x is None else f"{x:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, help="ARM=path，可重复")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", default="20261016")
    ap.add_argument("--pair", default=None, help="配对两臂，如 F-adapt=vs-F（A=基准，B=对照）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    arms = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        arms[name] = load_jsonl(Path(path))

    out = {"schema": "ci_subject_bootstrap/v1", "labels": labels, "arms": {}}
    for name, rows in arms.items():
        out["arms"][name] = arm_block(rows, labels, args.bootstrap, args.seed, name)

    if args.pair:
        a, b = args.pair.split("=", 1)
        a = a.strip()
        b = b.strip().removeprefix("vs-")
        if a not in arms or b not in arms:
            raise SystemExit(f"--pair 引用了未提供的臂：{a} / {b}")
        diffs, ba_a, ba_b, dropped = paired_bootstrap(arms[a], arms[b], labels, args.bootstrap, random.Random(f"{args.seed}:paired"))
        diffs_sorted = sorted(diffs)
        out["paired"] = {
            "a": a, "b": b,
            "ba_diff_a_minus_b": (out["arms"][a]["ba_itt"] - out["arms"][b]["ba_itt"])
            if out["arms"][a]["ba_itt"] is not None and out["arms"][b]["ba_itt"] is not None else None,
            "diff_ci95": [pct(diffs_sorted, 0.025), pct(diffs_sorted, 0.975)],
            "p_diff_gt0": (sum(1 for d in diffs if d > 0) / len(diffs)) if diffs else None,
            "n_boot_dropped": dropped,
            "mcnemar_trial_level_diagnostic": mcnemar(arms[a], arms[b]),
            "per_subject_ba": {
                s: {
                    "a": out["arms"][a]["per_subject"].get(s, {}).get("ba_itt"),
                    "b": out["arms"][b]["per_subject"].get(s, {}).get("ba_itt"),
                } for s in sorted(set(out["arms"][a]["per_subject"]) | set(out["arms"][b]["per_subject"]))
            },
            "caveat": "被试为聚类单位；E-test 仅 3–4 被试时 CI 近似粗网格，只能报方向性",
        }

    outp = Path(args.out)
    outp.mkdir(parents=True, exist_ok=True)
    (outp / "ci.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# 被试级 bootstrap CI", "", f"labels: {labels}；bootstrap={args.bootstrap}；seed={args.seed}", "",
             "| arm | n | subjects | BA(ITT) | 95% CI |", "|---|---:|---:|---:|---|"]
    for name, blk in out["arms"].items():
        ci = blk["ci95"]
        lo = "null" if ci[0] is None else f"{ci[0]:.4f}"
        hi = "null" if ci[1] is None else f"{ci[1]:.4f}"
        lines.append(f"| {name} | {blk['n']} | {blk['n_subjects']} | {fmt(blk['ba_itt'])} | [{lo}, {hi}] |")
    if "paired" in out:
        p = out["paired"]
        ci = p["diff_ci95"]
        lo = "null" if ci[0] is None else f"{ci[0]:+.4f}"
        hi = "null" if ci[1] is None else f"{ci[1]:+.4f}"
        lines += ["", f"## 配对：{p['a']} − {p['b']}", "",
                  f"- ΔBA = {fmt(p['ba_diff_a_minus_b'])}，95% CI [{lo}, {hi}]",
                  f"- P(Δ>0) = {fmt(p['p_diff_gt0'])}",
                  f"- McNemar（trial 级，仅诊断）：n01={p['mcnemar_trial_level_diagnostic']['n01']}, "
                  f"n10={p['mcnemar_trial_level_diagnostic']['n10']}, "
                  f"p={fmt(p['mcnemar_trial_level_diagnostic']['p_exact'])}",
                  "", "### 逐被试 BA(ITT)", "", "| subject | " + p["a"] + " | " + p["b"] + " |", "|---|---:|---:|"]
        for s, v in p["per_subject_ba"].items():
            lines.append(f"| {s} | {fmt(v['a'])} | {fmt(v['b'])} |")
        lines += ["", f"> {p['caveat']}"]
    (outp / "ci.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
