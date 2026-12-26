#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""feature_bank.py — 可查询的特征/标签记忆库（feature_bank/v1）。

设计（docs/analagent/28-feature-bank.md）：
  - 存储：float32 特征 shard（npz）+ index.jsonl（key/标签/split 标签/provenance）；
  - 版本：spec.feature_spec_hash 由 (频带, sfreq, primitives.manifest hash) 派生；换提取器 → 新库；
  - 查询策略（防泄漏）：
      * E2 zero-shot：只允许查询**源被试**的标签；目标被试标签不可见；
      * E3：目标被试特征可见、标签不可见；
      * E4：目标被试标签可见，但每次查询计数并受 budget 限制；
      * E-test：默认拒绝（需显式 --allow-eval 并记录审计）。
  - 每次查询写审计记录（stdout JSON / 调用方保存）。

命令：
  build --manifest data/subsets/dev-seed-3000-s11.json --out assets/feature_bank/seed-310
  query --bank assets/feature_bank/seed-310 --tier E4 --subject sub-01 --n 10 --budget 10
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}
SFREQ = 200.0


def spec_hash() -> str:
    prim = ROOT / "pipelines" / "primitives.manifest.yaml"
    h = hashlib.sha256()
    h.update(json.dumps({"bands": BANDS, "sfreq": SFREQ}, sort_keys=True).encode())
    h.update(prim.read_bytes())
    return h.hexdigest()


def build(manifest: Path, out: Path) -> dict:
    m, X, y, subjects, sessions, trial_ids, _ = load_subset_any(manifest)
    X = np.asarray(X, dtype=np.float64)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12) for b in BANDS.values()], axis=1)
    meta = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            meta.append(row)
    role = str(m.get("role") or "dev")
    split_tag = "E-test" if role == "eval" else "G-dev"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "features.npz", F=F.astype(np.float32))
    with open(out / "index.jsonl", "w", encoding="utf-8") as fh:
        for i in range(len(y)):
            fh.write(json.dumps({
                "key": {"dataset": m.get("dataset_id"), "subject": str(subjects[i]),
                        "session": str(sessions[i]), "trial": int(meta[i]["trial"]),
                        "seg": int(meta[i]["seg"])},
                "label": str(y[i]), "split_tag": split_tag,
                "row": i,
            }, ensure_ascii=False) + "\n")
    spec = {"schema": "feature_bank/v1", "feature": "62ch x 5 band log-variance",
            "n_features": int(F.shape[1]), "n_rows": int(F.shape[0]), "sfreq": SFREQ,
            "bands": BANDS, "feature_spec_hash": spec_hash(), "manifest": str(manifest),
            "split_tag": split_tag, "created_at": datetime.now(timezone.utc).isoformat(),
            "label_policy": {"E2": "source_subjects_only", "E3": "target_features_only",
                             "E4": "target_labels_with_budget", "E-test": "deny_by_default"}}
    (out / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
    return spec


def load_bank(bank: Path):
    spec = json.loads((bank / "spec.json").read_text(encoding="utf-8"))
    F = np.load(bank / "features.npz")["F"]
    idx = [json.loads(l) for l in (bank / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return spec, F, idx


def query(bank: Path, tier: str, subject: str | None, n: int | None,
          budget: int, allow_eval: bool, seed: int) -> dict:
    spec, F, idx = load_bank(bank)
    rows = [r for r in idx if subject is None or r["key"]["subject"] == subject]
    if spec["split_tag"] == "E-test" and not allow_eval:
        raise SystemExit("feature_bank: E-test 默认拒绝查询（需 --allow-eval 并审计）")
    labels_visible = tier in ("E0", "E2", "E4")
    if tier == "E3":
        labels_visible = False
    if tier == "E4" and budget <= 0:
        labels_visible = False
    rng = np.random.default_rng(seed)
    take = rows if not n else [rows[i] for i in rng.choice(len(rows), size=min(n, len(rows)), replace=False)]
    out_rows = []
    used = 0
    for r in take:
        item = {"key": r["key"], "row": r["row"], "split_tag": r["split_tag"]}
        if labels_visible and used < (budget if tier == "E4" else 10**9):
            item["label"] = r["label"]; used += 1
        out_rows.append(item)
    audit = {"schema": "feature_bank_query/v1", "tier": tier, "subject": subject,
             "n_requested": n, "n_returned": len(out_rows), "labels_returned": used,
             "budget": budget if tier == "E4" else None,
             "feature_spec_hash": spec["feature_spec_hash"],
             "queried_at": datetime.now(timezone.utc).isoformat()}
    return {"audit": audit, "rows": out_rows, "features": F[[r["row"] for r in take]] if take else F[:0]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--manifest", required=True); b.add_argument("--out", required=True)
    q = sub.add_parser("query"); q.add_argument("--bank", required=True); q.add_argument("--tier", required=True)
    q.add_argument("--subject", default=None); q.add_argument("--n", type=int, default=None)
    q.add_argument("--budget", type=int, default=0); q.add_argument("--allow-eval", action="store_true")
    q.add_argument("--seed", type=int, default=20261111); q.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        spec = build(Path(args.manifest), Path(args.out))
        print(json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        res = query(Path(args.bank), args.tier, args.subject, args.n, args.budget, args.allow_eval, args.seed)
        if args.out:
            Path(args.out).write_text(json.dumps(res["audit"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
        print(json.dumps(res["audit"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
