#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 t16 的 false-pass 对照夹具（完整 registry + 4 个变体）。

用法：
    uv run python tools/selfcheck/t16_probe/make_fixtures.py --out /tmp/t16

产物：
    data/registry.yaml              # 完整、可进主分析（3 被试）
    data/m1_n_subjects_999.yaml     # 假 pass ①：n_subjects=999（全部记录一致）
    data/m2_min_trials_999.yaml     # 假 pass ②：min_trials_per_class=999（全部记录一致）
    data/m4_time_boundary.yaml      # 假 pass ④：time_boundary=2026-02（版本未升/未登记）
    label_maps/ds-ok.yaml           # L23① 用
    observed_min.json / observed_n.json
    m3_nolabel/data/registry.yaml   # 假 pass ③：label map 缺失（无对应 label_maps/）
"""
from __future__ import annotations

import argparse
import copy
import shutil
from pathlib import Path

import yaml


def record(sub: str, **over) -> dict:
    rec = {
        "dataset_id": "ds-ok", "subject_id": sub, "recording_id": "rec01",
        "date": "2025-01-01", "split": "OldData", "heldout": False,
        "channels": {"count": 3, "names": ["C3", "Cz", "C4"]}, "sampling_rate_hz": 250,
        "annotation_scheme": "dataset_native", "license": "CC-BY-4.0",
        "path": f"data/ds-ok/{sub}/rec01/eeg.edf",
        "fingerprint": {"algo": "sha256", "value": "a" * 64},
        "native_format": "edf", "adapter_ref": None, "bids": {"datatype": "eeg"},
        "import": {"importer_id": "native2bids"},
        "channel_map": {"status": "aligned", "ref": "channel_map/ds-ok.yaml",
                        "n_channels_in": 3, "n_channels_kept": 3, "dropped": []},
        "labels": {"source": "events_tsv", "label_map_ref": "label_maps/ds-ok.yaml",
                   "trial_count": 100, "window": None},
        "electrodes": None,
        "task_family": "eeg_decode", "n_classes": 2, "min_trials_per_class": 10,
        "n_subjects": 3, "modality": "eeg", "montage": "10-20",
        "signals_in_prompt_allowed": False,
    }
    rec.update(over)
    return rec


def base() -> dict:
    return {"registry_version": "r2", "time_boundary": None,
            "datasets": [record("sub-01"), record("sub-02"), record("sub-03")]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/tmp/t16"))
    out = ap.parse_args().out
    if out.exists():
        shutil.rmtree(out)
    data = out / "data"
    (out / "label_maps").mkdir(parents=True)
    data.mkdir()
    (out / "label_maps" / "ds-ok.yaml").write_text(
        "label_map_version: '1'\nclasses: [{class_id: 0, name: left}, {class_id: 1, name: right}]\n",
        encoding="utf-8",
    )
    (out / "observed_min.json").write_text('{"ds-ok": 10}', encoding="utf-8")
    (out / "observed_n.json").write_text('{"ds-ok": 3}', encoding="utf-8")

    def write(rel: Path, payload: dict) -> None:
        path = data / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    write(Path("registry.yaml"), base())

    d = copy.deepcopy(base())
    for r in d["datasets"]:
        r["n_subjects"] = 999
    write(Path("m1_n_subjects_999.yaml"), d)

    d = copy.deepcopy(base())
    for r in d["datasets"]:
        r["min_trials_per_class"] = 999
    write(Path("m2_min_trials_999.yaml"), d)

    d = copy.deepcopy(base())
    d["time_boundary"] = "2026-02"
    write(Path("m4_time_boundary.yaml"), d)

    # M3：另一棵树，不带 label_maps/
    m3 = out / "m3_nolabel" / "data"
    m3.mkdir(parents=True)
    (m3 / "registry.yaml").write_text(yaml.safe_dump(base(), sort_keys=False, allow_unicode=True),
                                      encoding="utf-8")
    print(f"fixtures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
