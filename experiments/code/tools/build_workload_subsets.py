#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_workload_subsets.py — Workload_pBCI 3 类（easy/med/diff）trial 级子集。

数据：P01..P08 × S1..S3 × {MATBeasy,MATBmed,MATBdiff}.set；61 导、250 Hz、2 s epoch。
标签：文件名条件（easy/med/diff）。
被试划分：按 P 排序，前 12 = G-dev，后 3 = E-test（预注册；实际 15 被试）。
"""
from __future__ import annotations
import argparse, csv, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
COND = {"MATBeasy": "easy", "MATBmed": "med", "MATBdiff": "diff"}

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/argonaut/DataDisk/Mental load/Workload_pBCI")
    ap.add_argument("--out-dir", default="data/subsets")
    ap.add_argument("--imports", default="data/imports/workload")
    args = ap.parse_args(argv)
    root = Path(args.root); subjects = sorted(p.name for p in root.glob("P*"))
    if len(subjects) < 8:
        raise SystemExit(f"可用被试不足：{len(subjects)}")
    dev, ev = subjects[: max(1, len(subjects) - 3)], subjects[-3:]
    meta = None
    for split, subs in (("dev", dev), ("eval", ev)):
        rows, Xs = [], []
        for subj in subs:
            for sess_dir in sorted((root / subj).glob("S*")):
                sess = sess_dir.name
                for f in sorted((sess_dir / "eeg").glob("*_MATB*.set")):
                    lab = None
                    for key, val in COND.items():
                        if key in f.name:
                            lab = val
                    if lab is None:
                        continue
                    d = sio.loadmat(f, struct_as_record=False, squeeze_me=True)
                    X = np.asarray(d["data"], dtype=np.float32)
                    n = X.shape[2]
                    Xs.append(np.transpose(X, (2, 0, 1)))
                    for i in range(n):
                        rows.append({"subject_id": subj, "session": sess, "trial": len(rows), "label": lab})
        imp = Path(args.imports) / split; imp.mkdir(parents=True, exist_ok=True)
        X = np.concatenate(Xs, axis=0)
        np.save(imp / "X.npy", X)
        np.save(imp / "labels.npy", np.asarray([r["label"] for r in rows]))
        with open(imp / "meta.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["", "subject", "session", "trial", "seg"])
            for i, r in enumerate(rows):
                w.writerow([i, r["subject_id"], r["session"], r["trial"], 0])
        records = []; start = 0
        for subj in subs:
            sess_list = sorted({r["session"] for r in rows if r["subject_id"] == subj})
            for sess in sess_list:
                n = sum(1 for r in rows if r["subject_id"] == subj and r["session"] == sess)
                if n == 0: continue
                records.append({"subject_id": subj, "session": sess, "row_start": start,
                                "row_end": start + n - 1, "n_trials": n,
                                "class_counts": {c: sum(1 for r in rows if r["subject_id"] == subj and r["session"] == sess and r["label"] == c) for c in ("easy", "med", "diff")}})
                start += n
        per_class = {c: sum(1 for r in rows if r["label"] == c) for c in ("easy", "med", "diff")}
        manifest = {"schema": "epoch_subset/v1", "subset_id": f"workload-{split}",
                    "created_at": datetime.now(timezone.utc).isoformat(), "dataset_id": "ds-workload-pbci",
                    "selection": {"strategy": "all 2 s epochs per subject/session/condition",
                                  "label_policy": "MATBeasy/med/diff -> easy/med/diff",
                                  "epoch": "EEGLAB 2 s epochs, 250 Hz"},
                    "source": {"x": {"path": str(imp / "X.npy")},
                               "labels": {"path": str(imp / "labels.npy")},
                               "meta": {"path": str(imp / "meta.csv")}},
                    "records": records,
                    "totals": {"n_records": len(records), "n_subjects": len(subs),
                               "n_sessions": len({(r["subject_id"], r["session"]) for r in rows}), "n_trials": len(rows), "per_class": per_class},
                    "notes": ["Workload_pBCI; 61 ch; 2 s epochs; 250 Hz; trial-level"]}
        (Path(args.out_dir) / f"workload-{split}.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"workload-{split}: n={len(rows)} per_class={per_class}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
