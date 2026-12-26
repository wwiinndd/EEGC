#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""collect_frozen.py — copy already-written one-shot predictions (audit replay, verified
byte-for-byte identical aggregates) into this run's per-dataset layout.

Source arms:
  BCIC-IV-2a : runs/audit-replay-20261117/bcic_transductive/predictions/primary_coral_self_train
  Zyma       : runs/audit-replay-20261117/zyma_calib/predictions/primary_subj_center
  HMC        : runs/audit-replay-20261117/hmc/predictions/primary-eeg180

Each source `aggregate_diff.json` says verdict=identical vs the reported run, so these
ARE the frozen reported predictions (no re-fit, no re-scoring).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
from common import save_dataset  # noqa: E402

FROZEN = {
    "bcic": {
        "arm": "runs/audit-replay-20261117/bcic_transductive/predictions/primary_coral_self_train",
        "names": ["feet", "left_hand", "right_hand", "tongue"],
        "classes": [0, 1, 2, 3],
        "report_value": 0.5851,
        "protocol": "pre-registered transductive test; EA+CORAL(self-training)+LDA",
        "frozen_at": "2026-11-14T14:00:09Z",
        "source_run": "runs/exp193-bcic2a-test-transductive-v1fix-20261114",
        "group_key": "subject",
    },
    "zyma": {
        "arm": "runs/audit-replay-20261117/zyma_calib/predictions/primary_subj_center",
        "names": ["rest", "task"],
        "classes": [0, 1],
        "report_value": 0.7690,
        "protocol": "pre-registered transductive test; per-subject center + logreg(C=3)",
        "frozen_at": "2026-11-14T14:09:17Z",
        "source_run": "runs/exp197-zyma-test-calib-20261114",
        "group_key": "subject",
    },
    "hmc": {
        "arm": "runs/audit-replay-20261117/hmc/predictions/primary-eeg180",
        "names": ["W", "N1", "N2", "N3", "R"],
        "classes": [0, 1, 2, 3, 4],
        "report_value": 0.7334,
        "protocol": "pre-registered one-shot test; 4 EEG 180-D + HGB/logreg equal-weight",
        "frozen_at": "2026-11-14T11:33:06Z",
        "source_run": "runs/exp174-hmc-test-oneshot-20261114",
        "group_key": "patient",
    },
}


def main():
    for ds, cfg in FROZEN.items():
        arm = ROOT / cfg["arm"]
        rows = [json.loads(l) for l in (arm / "predictions.jsonl").read_text(
            encoding="utf-8").splitlines() if l]
        d = np.load(arm / "probabilities.npz", allow_pickle=True)
        prob = d["prob"]
        assert len(rows) == len(prob)
        class_idx = {c: i for i, c in enumerate(cfg["classes"])}
        # probabilities.npz columns already follow classes list in the manifest
        save_dataset(
            ds,
            groups=[r["subject_id"] for r in rows],
            y_true=[r["y_true"] for r in rows],
            y_pred=[r["y_pred"] for r in rows],
            prob=prob,
            class_order=cfg["classes"],
            class_names=cfg["names"],
            fold=[r["fold"] for r in rows],
            trial_id=[r["trial_id"] for r in rows],
            meta={
                "protocol": cfg["protocol"],
                "report_value": cfg["report_value"],
                "frozen": True,
                "frozen_at": cfg["frozen_at"],
                "source_run": cfg["source_run"],
                "source_predictions": cfg["arm"],
                "source_run_evidence": (
                    "runs/audit-replay-20261117/<ds>/aggregate_diff.json verdict=identical"),
                "grouping_key": cfg["group_key"],
            })
        print(ds, "copied", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
