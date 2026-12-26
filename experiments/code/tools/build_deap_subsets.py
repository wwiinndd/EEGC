#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_deap_subsets.py — DEAP 情绪 2 类子集（valence / arousal）。
> ⚠️ 2026-11-12：`.dat` 的 valence/arousal 标签部分为 `9−x`，本工具用 `.dat` labels 的结果不可用于新实验；
> 见 `notes/deap-python-label-corruption-2026-11-12.md`。新代码请用 `.mat`/CSV labels（参考 `tools/deap_trial_feats_fixed.py`）。


- 数据：DEAP preprocessed python（32 被试 × 40 trial × 40 ch × 8064 @128 Hz）；
- 取前 32 个 EEG 导、3 s 基线后的 60 s（384:8064）；
- 1 s 非重叠段（128 点），每被试每类最多 n_per_class 段（默认 400），随机但固定 seed；
- 标签：>5 = high，<5 = low，=5 排除（valence/arousal 两个独立条件）；
- 被试划分：按 s01..s32 排序，前 24 = G-dev，后 8 = E-test（预注册）。
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CHANNELS = ["Fp1","AF3","F3","F7","FC5","FC1","C3","T7","CP5","CP1","P3","P7","PO3","O1",
            "Oz","Pz","Fp2","AF4","Fz","F4","F8","FC6","FC2","Cz","C4","T8","CP6","CP2",
            "P4","P8","PO4","O2"]
SFREQ = 128
SEG = 128  # 1 s
START = 384  # 3 s baseline
DIMS = {"valence": 0, "arousal": 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/argonaut/DataDisk/Emotion/DEAP/data_preprocessed_python")
    ap.add_argument("--out-dir", default="data/subsets")
    ap.add_argument("--imports", default="data/imports/deap")
    ap.add_argument("--n-per-class", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir); out_dir = Path(args.out_dir); imp = Path(args.imports)
    subjects = sorted(p.stem for p in data_dir.glob("s*.dat"))
    if len(subjects) != 32:
        raise SystemExit(f"期望 32 个被试，实际 {len(subjects)}")
    dev, ev = subjects[:24], subjects[24:]
    for dim, col in DIMS.items():
        for split, subs in (("dev", dev), ("eval", ev)):
            rows = []
            for subj in subs:
                with open(data_dir / f"{subj}.dat", "rb") as fh:
                    d = pickle.load(fh, encoding="latin1")
                X = np.asarray(d["data"], dtype=np.float32)[:, :32, START:START + 60 * SEG]
                lab = np.asarray(d["labels"], dtype=np.float64)[:, col]
                segs = X.reshape(len(X), 32, 60, SEG).transpose(0, 2, 1, 3)  # (trial, seg, ch, t)
                y = np.where(lab > 5, "high", np.where(lab < 5, "low", "skip"))
                pool = {"low": [(t, s) for t in range(40) for s in range(60) if y[t] == "low"],
                        "high": [(t, s) for t in range(40) for s in range(60) if y[t] == "high"]}
                rng = np.random.default_rng(int.from_bytes(
                    __import__("hashlib").sha256(f"{args.seed}|{dim}|{subj}".encode()).digest()[:8], "little"))
                for cls in ("low", "high"):
                    pick = rng.choice(len(pool[cls]), size=min(args.n_per_class, len(pool[cls])), replace=False)
                    for k in sorted(pick):
                        t, s = pool[cls][k]
                        rows.append({"subject_id": subj, "session": subj, "trial": t, "seg": s,
                                     "label": cls, "x": segs[t, s]})
            # 写 X/labels/meta
            tag = f"{dim}-{split}"
            out = imp / tag; out.mkdir(parents=True, exist_ok=True)
            X = np.stack([r["x"] for r in rows]).astype(np.float32)
            np.save(out / "X.npy", X)
            np.save(out / "labels.npy", np.asarray([r["label"] for r in rows]))
            with open(out / "meta.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); w.writerow(["", "subject", "session", "trial", "seg"])
                for i, r in enumerate(rows):
                    w.writerow([i, r["subject_id"], r["session"], r["trial"], r["seg"]])
            # records（按被试连续）
            records = []; start = 0
            for subj in subs:
                n = sum(1 for r in rows if r["subject_id"] == subj)
                if n == 0: continue
                records.append({"subject_id": subj, "session": subj, "row_start": start,
                                "row_end": start + n - 1, "n_trials": n,
                                "class_counts": {c: sum(1 for r in rows if r["subject_id"] == subj and r["label"] == c)
                                                 for c in ("low", "high")}})
                start += n
            per_class = {c: sum(1 for r in rows if r["label"] == c) for c in ("low", "high")}
            manifest = {
                "schema": "epoch_subset/v1", "subset_id": f"deap-{dim}-{split}",
                "created_at": datetime.now(timezone.utc).isoformat(), "dataset_id": "ds-deap",
                "selection": {"strategy": "per-subject-per-class random segments",
                              "n_per_class": args.n_per_class, "seed": args.seed,
                              "dimension": dim, "label_policy": ">5 high, <5 low, =5 excluded",
                              "segment": "1 s non-overlapping after 3 s baseline"},
                "source": {"x": {"path": str(out / "X.npy")},
                           "labels": {"path": str(out / "labels.npy")},
                           "meta": {"path": str(out / "meta.csv")}},
                "records": records,
                "totals": {"n_records": len(records), "n_subjects": len(subs),
                           "n_sessions": len(subs), "n_trials": len(rows), "per_class": per_class},
                "notes": ["DEAP preprocessed python; 32 EEG channels; 128 Hz; 1 s segments",
                          "valence/arousal are separate conditions; no neutral class"],
            }
            (out_dir / f"deap-{dim}-{split}.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"deap-{dim}-{split}: n={len(rows)} classes={per_class}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
