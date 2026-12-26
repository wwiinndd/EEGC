#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_l_sample.py — L 的分层固定抽样（subject × class）。"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from subset_any import load_subset_any


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    _, X, y_str, subjects, sessions, trial_ids, idx = load_subset_any(Path(args.manifest))
    by = defaultdict(list)
    for i, sid in enumerate(trial_ids):
        by[(str(subjects[i]), str(y_str[i]))].append(str(sid))

    subject_order = sorted({s for s, _ in by})
    base = args.n // len(subject_order)
    rem = args.n % len(subject_order)
    targets = {s: base + (1 if i < rem else 0) for i, s in enumerate(subject_order)}
    rng = random.Random(args.seed)
    chosen = []
    counts = {}
    for s in subject_order:
        classes = sorted({c for ss, c in by if ss == s})
        per = defaultdict(int)
        target = targets[s]
        # round-robin across classes; randomize each class pool
        pools = {c: by[(s, c)][:] for c in classes}
        for c in pools:
            rng.shuffle(pools[c])
        while sum(per.values()) < target:
            progressed = False
            for c in classes:
                if sum(per.values()) >= target:
                    break
                if per[c] < len(pools[c]):
                    chosen.append(pools[c][per[c]])
                    per[c] += 1
                    progressed = True
            if not progressed:
                break
        counts[s] = dict(sorted(per.items()))

    sample = {
        "schema": "l_sample/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "n_requested": args.n,
        "n_selected": len(chosen),
        "source_manifest": str(Path(args.manifest)),
        "features": str(Path(args.features)),
        "features_sha256": __import__("hashlib").sha256(Path(args.features).read_bytes()).hexdigest(),
        "counts_by_subject_class": counts,
        "trial_ids": chosen,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(chosen)} trials; {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
