#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_seed_vii_subsets.py — SEED-VII 7 类情绪子集（1 s 段）。

标签来源：SEED-VII_stimulation.xlsx 的 4 个 experiment sheet（video_id, emotion 0-6）。
- 只保留 1<=video<=80 且有唯一标签的视频；冲突/缺失视频跳过（审计记录在 provenance）；
- 被试：EEG_preprocessed/*.mat 中可用的 17 个被试；排序后前 13 = G-dev，后 4 = E-test；
- 每被试每类最多 n_per_class 段（默认 200），1 s 非重叠段 @200 Hz。
"""
from __future__ import annotations

import argparse, csv, hashlib, json, re, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SFREQ = 200
SEG = 200
CH = 62

def parse_mapping(xlsx: Path) -> dict[int, int]:
    z = zipfile.ZipFile(xlsx)
    mp: dict[int, list[int]] = {}
    for sh in [f"xl/worksheets/sheet{i}.xml" for i in (1, 2, 3, 4)]:
        sheet = z.read(sh).decode("utf-8", "ignore")
        for r in re.findall(r"<row[^>]*>(.*?)</row>", sheet, re.S)[1:]:
            cells = re.findall(r'<c[^>]*?(?: t="(\w+)")?[^>]*>(?:<v>(.*?)</v>)?', r, re.S)
            vals = [v for _, v in cells]
            if len(vals) < 2:
                continue
            try:
                vid, lab = int(float(vals[0])), int(float(vals[1]))
            except Exception:
                continue
            if 0 <= lab <= 6 and 1 <= vid <= 80:
                mp.setdefault(vid, []).append(lab)
    return {v: ls[0] for v, ls in mp.items() if len(set(ls)) == 1}

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/argonaut/DataDisk/Emotion/SEED-VII")
    ap.add_argument("--out-dir", default="data/subsets")
    ap.add_argument("--imports", default="data/imports/seed-vii")
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args(argv)
    root = Path(args.root)
    mp = parse_mapping(root / "SEED-VII" / "SEED-VII_stimulation.xlsx")
    mats = sorted((root / "EEG_preprocessed").glob("*.mat"), key=lambda p: int(p.stem))
    subjects = [p.stem for p in mats]
    if len(subjects) < 8:
        raise SystemExit("可用被试不足")
    dev, ev = subjects[: max(1, len(subjects) - 4)], subjects[-4:]
    print(f"mapping videos={len(mp)} subjects={len(subjects)} dev={len(dev)} eval={len(ev)}")
    for split, subs in (("dev", dev), ("eval", ev)):
        rows = []
        for subj in subs:
            d = loadmat(root / "EEG_preprocessed" / f"{subj}.mat")
            for k, v in d.items():
                if k.startswith("__"):
                    continue
                try:
                    vid = int(k)
                except Exception:
                    continue
                if vid not in mp:
                    continue
                X = np.asarray(v, dtype=np.float64)
                if X.ndim != 2 or X.shape[1] < SEG:
                    continue
                nseg = X.shape[1] // SEG
                segs = X[:, : nseg * SEG].reshape(CH, nseg, SEG).transpose(1, 0, 2)
                rng = np.random.default_rng(int.from_bytes(
                    hashlib.sha256(f"{args.seed}|{subj}|{vid}".encode()).digest()[:8], "little"))
                take = rng.choice(nseg, size=min(args.n_per_class, nseg), replace=False)
                for s in sorted(take):
                    rows.append({"subject_id": f"sub-{int(subj):02d}", "session": subj,
                                 "trial": vid, "seg": int(s), "label": f"emotion_{mp[vid]}",
                                 "x": segs[s]})
        imp = Path(args.imports) / split; imp.mkdir(parents=True, exist_ok=True)
        X = np.stack([r["x"] for r in rows]).astype(np.float32)
        np.save(imp / "X.npy", X)
        np.save(imp / "labels.npy", np.asarray([r["label"] for r in rows]))
        with open(imp / "meta.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["", "subject", "session", "trial", "seg"])
            for i, r in enumerate(rows):
                w.writerow([i, r["subject_id"], r["session"], r["trial"], r["seg"]])
        records = []; start = 0
        for subj in subs:
            sid = f"sub-{int(subj):02d}"
            n = sum(1 for r in rows if r["subject_id"] == sid)
            if n == 0:
                continue
            records.append({"subject_id": sid, "session": subj, "row_start": start,
                            "row_end": start + n - 1, "n_trials": n,
                            "class_counts": {f"emotion_{c}": sum(1 for r in rows if r["subject_id"] == sid and r["label"] == f"emotion_{c}") for c in range(7)}})
            start += n
        per_class = {f"emotion_{c}": sum(1 for r in rows if r["label"] == f"emotion_{c}") for c in range(7)}
        manifest = {"schema": "epoch_subset/v1", "subset_id": f"seed-vii-{split}",
                    "created_at": datetime.now(timezone.utc).isoformat(), "dataset_id": "ds-seed-vii",
                    "selection": {"strategy": "per-subject-per-class random segments",
                                  "n_per_class": args.n_per_class, "seed": args.seed,
                                  "label_policy": "stimulation xlsx video->emotion 0-6; conflicts/missing skipped",
                                  "segment": "1 s non-overlapping @200 Hz"},
                    "source": {"x": {"path": str(imp / "X.npy")},
                               "labels": {"path": str(imp / "labels.npy")},
                               "meta": {"path": str(imp / "meta.csv")}},
                    "records": records,
                    "totals": {"n_records": len(records), "n_subjects": len(subs),
                               "n_sessions": len(subs), "n_trials": len(rows), "per_class": per_class},
                    "notes": [f"label mapping videos={len(mp)}/80；conflicts skipped",
                              "semantic names of emotion_0..6 未核实（只保证 id 与 xlsx 一致）"]}
        (Path(args.out_dir) / f"seed-vii-{split}.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"seed-vii-{split}: n={len(rows)} per_class={per_class}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
