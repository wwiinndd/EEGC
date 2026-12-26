#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r_t2_channel_sensitivity.py — T2 通道轴的稳健性诊断（只用 G-dev）。

背景：BNCI2014-002 的 15 导顺序由 `/home/argonaut/DataDisk/DataInfo.txt`
给出（curated；MOABB 默认 EEG1..EEG15），即 FZ,FC3,FCZ,FC4,C5,C3,C1,CZ,C2,C4,C6,CP3,CPZ,CP4,PZ，即 C3=5 / Cz=7 / C4=9
（见 `data/dataset_task_map.yaml` 与 notes/data-info-audit-2026-11-06.md）。
本工具不选通道、不改规则，只回答：

  - 在 G-dev 上，主分析用的 (5,7) 在全部有序通道对里排第几？
  - 其它候选轴（分组中心/列主序/反向）会得到什么 BA？
  - G-dev BA 的分布有多宽？

禁止：读 E-test、按结果改主分析。输出仅作确认后的稳健性检查。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))

from primitives import bandpass_epochs  # noqa: E402
from run_r_rules import band_from_rules, load_subset_checked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_MAPPINGS = {
    "M-A primary (DataInfo-confirmed C3=5, Cz=7)": (5, 7),
    "M-B alternative: grouped by centre": (0, 5),
    "M-C alternative: column-major": (1, 6),
    "M-D alternative: reversed C3/C4": (9, 7),
    "M-E swapped hand/foot axis": (7, 5),
}


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    vals = []
    for c in np.unique(y_true):
        m = y_true == c
        vals.append(float(np.mean(y_pred[m] == c)))
    return float(np.mean(vals))


def decide(delta: np.ndarray, positive_label: str, negative_label: str,
           positive_int: int, negative_int: int, margin: float):
    y_pred = np.full(delta.shape[0], -1, dtype=int)
    y_pred[delta >= margin] = positive_int
    y_pred[delta <= -margin] = negative_int
    return y_pred


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T2 R 通道轴敏感性（G-dev only）")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--labels", default="feet,right_hand")
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--primary", default="5,7", help="主分析 delta = P(a) - P(b)")
    ap.add_argument("--positive-label", default="feet")
    ap.add_argument("--abstain-margin", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from dataset_meta import resolve_sfreq
    sfreq, _ = resolve_sfreq(Path(args.manifest), args.sfreq)
    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    c2i = {c: i for i, c in enumerate(labels)}
    pos, neg = args.positive_label, next(c for c in labels if c != args.positive_label)

    rules = yaml.safe_load(Path(args.rules).read_text(encoding="utf-8"))
    if rules.get("schema") != "prior_rules/v1":
        raise SystemExit("rules schema 必须是 prior_rules/v1")
    mu = band_from_rules(rules, "mu_band", (8.0, 12.0))
    beta = band_from_rules(rules, "beta_band", (18.0, 26.0))

    m, X, y_str, subjects, sessions, trial_ids, idx = load_subset_checked(Path(args.manifest))
    y = np.asarray([c2i[str(s)] for s in y_str])
    n_ch = int(X.shape[1])
    logp = {}
    for name, band in (("mu", mu), ("beta", beta)):
        filtered = bandpass_epochs(X, sfreq, (band[0], band[1]))
        logp[name] = np.log(np.var(filtered, axis=-1) + 1e-12)

    a0, b0 = (int(v) for v in args.primary.split(","))
    rows = []
    for a in range(n_ch):
        for b in range(n_ch):
            if a == b:
                continue
            delta = ((logp["mu"][:, a] - logp["mu"][:, b]) +
                     (logp["beta"][:, a] - logp["beta"][:, b])) / 2.0
            yp = decide(delta, pos, neg, c2i[pos], c2i[neg], args.abstain_margin)
            covered = yp >= 0
            if not covered.any():
                rows.append({"a": a, "b": b, "ba": None, "coverage": 0.0})
                continue
            rows.append({
                "a": a, "b": b,
                "ba": balanced_accuracy(y[covered], yp[covered]),
                "coverage": float(covered.mean()),
                "n_feet_pred": int((yp == c2i[pos]).sum()),
                "n_right_pred": int((yp == c2i[neg]).sum()),
            })
    valid = [r for r in rows if r["ba"] is not None]
    valid.sort(key=lambda r: (-r["ba"], r["a"], r["b"]))
    primary = next((r for r in valid if r["a"] == a0 and r["b"] == b0), None)
    bas = np.asarray([r["ba"] for r in valid])
    named = {}
    for name, (a, b) in CANDIDATE_MAPPINGS.items():
        if a < n_ch and b < n_ch and a != b:
            hit = next((r for r in valid if r["a"] == a and r["b"] == b), None)
            named[name] = hit
    out = {
        "schema": "r_t2_channel_sensitivity/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "rules": str(args.rules),
        "labels": labels,
        "sfreq": sfreq,
        "primary": {"a": a0, "b": b0, "positive_label": pos,
                    "result": primary,
                    "rank_by_ba": (valid.index(primary) + 1) if primary else None},
        "n_pairs": len(valid),
        "ba_distribution": {
            "min": float(bas.min()), "median": float(np.median(bas)),
            "p90": float(np.percentile(bas, 90)), "max": float(bas.max()),
        },
        "top10": valid[:10],
        "named_mappings": named,
        "note": "G-dev only; primary mapping is pre-registered and NOT chosen from this table.",
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# T2 R 通道轴敏感性（G-dev only）", "",
             f"- primary (a,b)=({a0},{b0}) delta=P(a)-P(b); BA={primary['ba'] if primary else None}; "
             f"rank={out['primary']['rank_by_ba']}/{out['n_pairs']}",
             f"- BA 分布：min {bas.min():.4f} / median {np.median(bas):.4f} / p90 {np.percentile(bas, 90):.4f} / max {bas.max():.4f}",
             "", "| mapping | (a,b) | BA | coverage |", "|---|---:|---:|---:|"]
    for name, r in named.items():
        if r:
            lines.append(f"| {name} | ({r['a']},{r['b']}) | {r['ba']:.4f} | {r['coverage']:.4f} |")
    (out_dir / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir}/sensitivity.json: primary BA={primary['ba'] if primary else None} "
          f"rank={out['primary']['rank_by_ba']}/{len(valid)} median={np.median(bas):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
