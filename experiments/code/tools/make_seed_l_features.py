#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_seed_l_features.py — 为 SEED 200 段样本生成臂 L 的特征表与真值旁路。

输入：`seed_sample/v1`（build_seed_sample.py 产物）+ Preprocessed_EEG + label.mat。
每个 1 s 非重叠段 = 一条 trial；特征口径照搬 pipelines/l_features.py：
每通道 5 个频带 log variance + 全带 log variance = 6 维，62 通道 = 372 维；fit-free。
标签：`label.mat` 的 15 个值按 trial 序号对应长 clip；段的标签 = 所属长 clip 的标签
（与 tools/eval_seed_sample.py 一致）。

输出：
  <out>/features.jsonl — 每行字段同 l_features 行（多一个 recording_id）；
  <out>/truth.json     — {"schema":"seed_truth/v1","labels":[...],"trial_id_to_label":{...}}。

通道名不透明化：ch01..ch62（本仓库未核实 SEED montage，不猜电极名）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))

from primitives import bandpass_epochs  # noqa: E402

DEFAULT_EEG = Path("/home/argonaut/DataDisk/Emotion/SEED dataset/Preprocessed_EEG")
DEFAULT_LABELS = Path("/home/argonaut/DataDisk/Emotion/SEED dataset/label.mat")
LABELS = ["negative", "neutral", "positive"]
LABEL_MAP = {1: "positive", 0: "neutral", -1: "negative"}
BANDS = [
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_trial_id(tid: str) -> tuple[str, str, int, int]:
    parts = tid.split(":")
    if len(parts) != 4:
        raise SystemExit(f"trial_id 结构异常：{tid!r}")
    sid, session, tpart, spart = parts
    if not tpart.startswith("t") or not spart.startswith("s"):
        raise SystemExit(f"trial_id 结构异常：{tid!r}")
    trial, seg = int(tpart[1:]), int(spart[1:])
    if not (1 <= trial <= 15):
        raise SystemExit(f"trial 序号越界：{tid!r}")
    return sid, session, trial, seg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SEED 段样本 → 臂 L 特征表 + truth.json")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--eeg-dir", default=str(DEFAULT_EEG))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    sample_doc = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    if sample_doc.get("schema") != "seed_sample/v1":
        raise SystemExit(f"sample schema 不是 seed_sample/v1：{sample_doc.get('schema')!r}")
    trial_ids = [str(t) for t in sample_doc["trial_ids"]]
    if len(trial_ids) != int(sample_doc.get("n", -1)):
        raise SystemExit(f"sample n 与 trial_ids 数量不一致：{sample_doc.get('n')} vs {len(trial_ids)}")
    if len(set(trial_ids)) != len(trial_ids):
        raise SystemExit("sample trial_ids 有重复")

    # 段长/采样率从 sample 文档的实际形状推导：1 s 非重叠段，每段样本数即采样率。
    raw_shape = sample_doc.get("raw_shape_per_segment") or []
    if len(raw_shape) != 2:
        raise SystemExit(f"raw_shape_per_segment 异常：{raw_shape}")
    n_ch_expected, seg_samples = int(raw_shape[0]), int(raw_shape[1])
    if "1 s" not in str(sample_doc.get("segment_unit", "")):
        raise SystemExit(f"segment_unit 不是 1 s 段：{sample_doc.get('segment_unit')!r}")
    if seg_samples <= 0:
        raise SystemExit(f"段样本数异常：{seg_samples}")
    sfreq = float(seg_samples)

    # label.mat：15 个长 clip 的标签；段标签 = 所属长 clip 的标签。
    labels_path = Path(args.labels)
    label_doc = loadmat_with_scipy(labels_path)
    label_vec = [int(x) for x in np.asarray(label_doc["label"]).ravel()]
    if len(label_vec) != 15 or not set(label_vec) <= set(LABEL_MAP):
        raise SystemExit(f"label.mat 不是预期的 15 个 1/0/-1：{label_vec}")
    source = sample_doc.get("source") or {}
    if source.get("labels_sha256") and sha256_file(labels_path) != source["labels_sha256"]:
        raise SystemExit("label.mat sha256 与 sample 记录不一致")

    subject_map = {str(k): str(v) for k, v in (sample_doc.get("subject_map") or {}).items()}
    if not subject_map:
        raise SystemExit("sample 缺 subject_map")
    eeg_dir = Path(args.eeg_dir)
    if not eeg_dir.is_dir():
        raise SystemExit(f"EEG 目录不存在：{eeg_dir}")
    channels = [f"ch{i:02d}" for i in range(1, n_ch_expected + 1)]
    expected_dim = len(channels) * (len(BANDS) + 1)

    cache: dict[str, dict] = {}
    rows: list[dict] = []
    trial_id_to_label: dict[str, str] = {}
    for tid in trial_ids:
        sid, session, trial, seg = parse_trial_id(tid)
        if sid not in subject_map:
            raise SystemExit(f"trial_id 的 subject 不在 subject_map：{tid!r}")
        if not session.startswith(subject_map[sid]):
            raise SystemExit(f"trial_id 的 session 与被试不符：{tid!r}")
        path = eeg_dir / f"{session}.mat"
        if session not in cache:
            if not path.is_file():
                raise SystemExit(f"缺少 EEG 文件：{path}")
            cache[session] = loadmat_with_scipy(path)
        doc = cache[session]
        keys = [k for k in doc if not k.startswith("__") and k.endswith(f"_eeg{trial}")]
        if len(keys) != 1:
            raise SystemExit(f"{path} trial {trial} 键异常：{keys}")
        arr = np.asarray(doc[keys[0]], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n_ch_expected:
            raise SystemExit(f"{tid} 形状异常：{arr.shape}")
        n_seg = int(arr.shape[1] // seg_samples)
        if seg < 0 or seg >= n_seg:
            raise SystemExit(f"{tid} 段序号越界：n_seg={n_seg}")
        seg_arr = arr[:, seg * seg_samples:(seg + 1) * seg_samples]
        if seg_arr.shape[1] != seg_samples:
            raise SystemExit(f"{tid} 段长度异常：{seg_arr.shape}")

        X = seg_arr[None, :, :]
        band_logvar = {
            band: np.log(np.var(bandpass_epochs(X, sfreq, (lo, hi))[0], axis=-1) + 1e-12)
            for band, lo, hi in BANDS
        }
        broadband_logvar = np.log(np.var(X[0], axis=-1) + 1e-12)
        names: list[str] = []
        vals: list[float] = []
        for ci, ch in enumerate(channels):
            for band, _, _ in BANDS:
                names.append(f"{ch}_{band}_logpower")
                vals.append(float(band_logvar[band][ci]))
            names.append(f"{ch}_broadband_logvar")
            vals.append(float(broadband_logvar[ci]))
        if len(vals) != expected_dim:
            raise SystemExit(f"{tid} 特征维度 {len(vals)} != {expected_dim}")

        label = LABEL_MAP[label_vec[trial - 1]]
        trial_id_to_label[tid] = label
        rows.append({
            "trial_id": tid,
            "subject_id": sid,
            "session": session,
            "recording_id": f"rec_{session}",
            "feature_names": names,
            "features": vals,
        })

    # 与 sample 记录的类别总数交叉核对（防止段→clip 映射写错）。
    class_totals = {c: sum(1 for v in trial_id_to_label.values() if v == c) for c in LABELS}
    recorded = sample_doc.get("class_totals")
    if recorded:
        recorded = {str(k): int(v) for k, v in recorded.items()}
        if recorded != class_totals:
            raise SystemExit(f"类别总数与 sample 不一致：计算 {class_totals} vs 记录 {recorded}")

    out = Path(args.out)
    features_path = out / "features.jsonl"
    truth_path = out / "truth.json"
    if not args.overwrite and (features_path.exists() or truth_path.exists()):
        raise SystemExit(f"输出已存在：{out}（加 --overwrite 覆盖）")
    out.mkdir(parents=True, exist_ok=True)
    with open(features_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    truth = {
        "schema": "seed_truth/v1",
        "labels": LABELS,
        "trial_id_to_label": trial_id_to_label,
    }
    truth_path.write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {
        "schema": "l_features/v1",
        "sample": str(Path(args.sample)),
        "sample_sha256": sha256_file(Path(args.sample)),
        "transform": "bandpass(logvar) + broadband(logvar); fit-free",
        "sfreq": sfreq,
        "sfreq_source": "segment_unit:1 s segment (samples per segment)",
        "channels": channels,
        "bands": [{"name": n, "low_hz": lo, "high_hz": hi} for n, lo, hi in BANDS],
        "feature_names": rows[0]["feature_names"] if rows else [],
        "notes": ["通道名不透明化（ch01..ch62）：本仓库未核实 SEED montage，禁止猜电极名"],
    }
    (out / "features.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {features_path} ({len(rows)} x {expected_dim})")
    print(f"wrote {truth_path} ({len(trial_id_to_label)} labels; class totals {class_totals}; sfreq={sfreq:g} Hz)")
    return 0


def loadmat_with_scipy(path: Path):
    from scipy.io import loadmat

    return loadmat(path)


if __name__ == "__main__":
    raise SystemExit(main())
