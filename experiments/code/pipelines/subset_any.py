#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""subset_any.py — 通用 epoch 子集加载（任意标签字符串）。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def load_subset_any(manifest_path: Path):
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    src = m["source"]
    X = np.load(src["x"]["path"], mmap_mode=None)
    labels = np.load(src["labels"]["path"])
    rows = list(csv.DictReader(open(src["meta"]["path"], encoding="utf-8")))
    idx, subjects, sessions = [], [], []
    for rec in m["records"]:
        for r in range(rec["row_start"], rec["row_end"] + 1):
            idx.append(r)
            subjects.append(rec["subject_id"])
            sessions.append(rec["session"])
    if len(idx) != m["totals"]["n_trials"]:
        raise SystemExit("manifest 行数与 totals.n_trials 不一致")
    Xs = np.asarray(X[idx], dtype=np.float64)
    y_str = np.asarray([str(labels[i]) for i in idx])
    trial_ids = np.asarray([f"{s}:{r}" for s, r in zip(subjects, idx)])
    return m, Xs, y_str, np.asarray(subjects), np.asarray(sessions), trial_ids, idx
