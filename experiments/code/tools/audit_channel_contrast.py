#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_channel_contrast.py — 通道类别对比的干扰审计（探索性）。

回答“某个通道的左右/类别对比，是真 ERD 还是数据干扰/伪迹”：
  1. 逐 session 的对比符号是否一致；
  2. 均值 / 中位数 / 5% trimmed mean 是否一致（抗离群）；
  3. 频谱形态：mu/beta 是否主导，还是高频/宽带（EMG/伪迹更偏高频）；
  4. 通道伪迹指标：kurtosis、高频/alpha 功率比、极端 trial 比例；
  5. 类别是否在 session 内平衡（排除 class-session 混淆）。

用法：
  .venv-analysis/bin/python tools/audit_channel_contrast.py \
    --manifest data/subsets/dev-bnci2014-004-s6.json \
    --labels left_hand,right_hand --channels 0,1,2 --out runs/<id>/audit
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from dataset_meta import resolve_label_space, resolve_sfreq  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402
from subset_any import load_subset_any  # noqa: E402

BANDS = [
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("mu", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("low_gamma", 30.0, 45.0),
    ("high_gamma", 45.0, 100.0),
]


def trimmed_mean(x: np.ndarray, frac: float = 0.05) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    k = int(len(x) * frac)
    core = x[k:len(x) - k] if len(x) - 2 * k > 0 else x
    return float(core.mean())


def contrast_stats(logp: np.ndarray, y: np.ndarray, pos: int, neg: int) -> dict:
    a = logp[y == pos]
    b = logp[y == neg]
    return {
        "mean": float(a.mean() - b.mean()),
        "median": float(np.median(a) - np.median(b)),
        "trimmed_mean": float(trimmed_mean(a) - trimmed_mean(b)),
        "baseline_pos_mean": float(a.mean()),
        "baseline_neg_mean": float(b.mean()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="通道类别对比的干扰审计")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--channels", default=None, help="逗号分隔索引；省略时全部")
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    labels, labels_source = resolve_label_space(Path(args.manifest), args.labels)
    sfreq, sfreq_source = resolve_sfreq(Path(args.manifest), args.sfreq)
    m, X, ystr, subjects, sessions, trial_ids, idx = load_subset_any(Path(args.manifest))
    y = np.asarray([labels.index(str(s)) for s in ystr])
    pos, neg = 1, 0  # contrast = labels[1] - labels[0]
    n_ch = X.shape[1]
    chans = [int(c) for c in args.channels.split(",")] if args.channels else list(range(n_ch))

    logp = {}
    for name, lo, hi in BANDS:
        F = bandpass_epochs(X, sfreq, (lo, hi))
        logp[name] = np.log(np.var(F, axis=-1) + 1e-12)

    sessions_arr = np.asarray([str(s) for s in sessions])
    audit = {
        "schema": "channel_contrast_audit/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "sfreq": sfreq,
        "sfreq_source": sfreq_source,
        "labels": labels,
        "contrast": f"{labels[pos]} - {labels[neg]}",
        "channels": {},
        "session_class_balance": {},
        "notes": [],
    }

    # session class balance
    for s in sorted(set(sessions_arr.tolist())):
        mask = sessions_arr == s
        audit["session_class_balance"][s] = {labels[i]: int(((y == i) & mask).sum()) for i in range(len(labels))}
    balanced = all(
        abs(v[labels[0]] - v[labels[1]]) <= max(2, 0.02 * (v[labels[0]] + v[labels[1]]))
        for v in audit["session_class_balance"].values()
    )
    audit["notes"].append("session 内类别基本平衡" if balanced else "存在 session 内类别不平衡，需警惕 class-session 混淆")

    for c in chans:
        rec = {"band_contrast": {}, "per_session_mean": {}, "artifact": {}}
        for name, _, _ in BANDS:
            rec["band_contrast"][name] = contrast_stats(logp[name][:, c], y, pos, neg)
            rec["per_session_mean"][name] = {
                s: contrast_stats(logp[name][sessions_arr == s, c], y[sessions_arr == s], pos, neg)["mean"]
                for s in sorted(set(sessions_arr.tolist()))
            }
        raw = X[:, c, :]
        mu = np.median(np.abs(raw))
        maxabs = np.abs(raw).max(axis=1)
        rec["artifact"] = {
            "std": float(raw.std()),
            "kurtosis": float(np.mean((raw - raw.mean()) ** 4) / (raw.std() ** 4 + 1e-12) - 3.0),
            "hf_minus_mu_logpower": float(
                logp["high_gamma"][:, c].mean() - logp["mu"][:, c].mean()
            ),
            "extreme_trial_fraction_gt6x_median_maxabs": float(
                (maxabs > 6 * np.median(maxabs)).mean()
            ),
            "median_abs": float(mu),
        }
        audit["channels"][str(c)] = rec

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "channel_contrast_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = ["# 通道类别对比干扰审计", "",
             f"- manifest: `{args.manifest}`",
             f"- contrast: **{audit['contrast']}**；sfreq={sfreq}",
             f"- session 类别平衡: {audit['session_class_balance']}",
             f"- 备注: {audit['notes'][0]}", "",
             "## 1. 频谱对比（均值 / 中位数 / trimmed）", "",
             "| ch | " + " | ".join(f"{n} mean/med/trim" for n, _, _ in BANDS) + " |",
             "|---|" + "---|" * len(BANDS)]
    for c in chans:
        cells = []
        for name, _, _ in BANDS:
            b = audit["channels"][str(c)]["band_contrast"][name]
            cells.append(f"{b['mean']:+.3f}/{b['median']:+.3f}/{b['trimmed_mean']:+.3f}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")

    lines += ["", "## 2. 逐 session 的 mu / beta 对比（符号一致性）", "",
              "| ch | " + " | ".join(sorted(set(sessions_arr.tolist()))) + " |", "|---|" + "---|" * len(set(sessions_arr.tolist()))]
    for c in chans:
        cells = []
        for s in sorted(set(sessions_arr.tolist())):
            mu = audit["channels"][str(c)]["per_session_mean"]["mu"][s]
            beta = audit["channels"][str(c)]["per_session_mean"]["beta"][s]
            cells.append(f"mu {mu:+.3f} / beta {beta:+.3f}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")

    lines += ["", "## 3. 伪迹指标", "",
              "| ch | std | kurtosis | hf−mu logpower | 极端 trial 比例 |", "|---|---:|---:|---:|---:|"]
    for c in chans:
        a = audit["channels"][str(c)]["artifact"]
        lines.append(f"| {c} | {a['std']:.3f} | {a['kurtosis']:.2f} | "
                     f"{a['hf_minus_mu_logpower']:+.3f} | {a['extreme_trial_fraction_gt6x_median_maxabs']:.3f} |")
    lines += ["", "> 相关不等于因果；本表只用于排查“该通道的类别对比是否可能由伪迹/高频干扰造成”。"]
    (out / "channel_contrast_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/channel_contrast_audit.json and .md")
    for c in chans:
        b = audit["channels"][str(c)]["band_contrast"]
        print(f"  ch{c}: mu mean/med/trim {b['mu']['mean']:+.3f}/{b['mu']['median']:+.3f}/{b['mu']['trimmed_mean']:+.3f}; "
              f"hf {b['high_gamma']['mean']:+.3f}; kurt {audit['channels'][str(c)]['artifact']['kurtosis']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
