#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_seed_sample.py — SEED 抽样实验：从官方 ExtractedFeatures 抽 200 条分层样本。

数据事实（2026-11-06 实测）
  - `Preprocessed_EEG/` 45 个 .mat（15 被试 × 3 session），每个文件 15 个 trial（长 clip）；
  - 每个 trial 的形状是 (62, T)，200 Hz；本工具按 1 s 非重叠段切分（n_seg = floor(T/200)），
    把每个 1 s 段当作一条 trial；
  - `ExtractedFeatures/` 的 `jianglin_*` 三个文件 zlib 损坏（2026-11-06 实测），故本工具只用
    Preprocessed_EEG 计算段数/抽样，不依赖 ExtractedFeatures；
  - `label.mat` 的 `label` 为 15 个值：1=positive, 0=neutral, -1=negative。

抽样口径
  - 被试：按文件名前缀排序，前 11 个为 G-dev，后 4 个为 E-test；不做随机划分；
  - 200 条只从 G-dev 抽；subject × class 分层；seed=20261105；
  - 只保存 trial_id/标签/来源，不复制大数据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EEG = Path("/home/argonaut/DataDisk/Emotion/SEED dataset/Preprocessed_EEG")
DEFAULT_LABELS = Path("/home/argonaut/DataDisk/Emotion/SEED dataset/label.mat")
LABEL_MAP = {1: "positive", 0: "neutral", -1: "negative"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def subject_prefixes(eeg_dir: Path) -> dict[str, str]:
    prefixes = sorted({p.stem.split("_")[0] for p in eeg_dir.glob("*.mat")})
    if not prefixes:
        raise SystemExit(f"没有找到 .mat：{eeg_dir}")
    return {f"sub-{i:02d}": name for i, name in enumerate(prefixes, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SEED 200 分层抽样")
    ap.add_argument("--eeg-dir", default=str(DEFAULT_EEG))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--g-dev", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    eeg_dir = Path(args.eeg_dir)
    labels_doc = loadmat(args.labels)
    label_vec = [int(x) for x in np.asarray(labels_doc["label"]).ravel()]
    if len(label_vec) != 15 or not set(label_vec) <= set(LABEL_MAP):
        raise SystemExit(f"label.mat 不是预期的 15 个 1/0/-1：{label_vec}")
    labels_by_trial = [LABEL_MAP[x] for x in label_vec]

    subjects = subject_prefixes(eeg_dir)
    all_ids = sorted(subjects)
    if len(all_ids) != 15:
        raise SystemExit(f"期望 15 个被试，实际 {len(all_ids)}：{all_ids}")
    g_dev = all_ids[: args.g_dev]
    e_test = all_ids[args.g_dev:]
    if not e_test:
        raise SystemExit("E-test 被试为空")

    # 可用池：subject -> class -> [segment_id]
    pools: dict[str, dict[str, list[str]]] = {s: defaultdict(list) for s in all_ids}
    available = defaultdict(int)
    files = []
    for sid in all_ids:
        prefix = subjects[sid]
        for path in sorted(eeg_dir.glob(f"{prefix}_*.mat")):
            doc = loadmat(path)
            session = path.stem
            files.append({"path": str(path), "sha256": sha256_file(path), "subject": sid, "session": session})
            for trial in range(1, 16):
                keys = [k for k in doc if not k.startswith("__") and k.endswith(f"_eeg{trial}")]
                if len(keys) != 1:
                    raise SystemExit(f"{path} 的 trial {trial} 键异常：{keys}")
                arr = np.asarray(doc[keys[0]])
                if arr.ndim != 2 or arr.shape[0] != 62:
                    raise SystemExit(f"{keys[0]} shape 异常：{arr.shape}")
                n_seg = int(arr.shape[1] // 200)
                label = labels_by_trial[trial - 1]
                for seg in range(n_seg):
                    tid = f"{sid}:{session}:t{trial:02d}:s{seg:04d}"
                    pools[sid][label].append(tid)
                    available[(sid, label)] += 1

    # 只从 G-dev 抽；subject × class 分层
    rng = random.Random(args.seed)
    base = args.n // len(g_dev)
    rem = args.n % len(g_dev)
    targets = {s: base + (1 if i < rem else 0) for i, s in enumerate(g_dev)}
    chosen = []
    per_subject = {}
    for s in g_dev:
        classes = sorted(pools[s])
        target = targets[s]
        per = {c: 0 for c in classes}
        cursor = {c: 0 for c in classes}
        for c in classes:
            rng.shuffle(pools[s][c])
        while sum(per.values()) < target:
            progressed = False
            for c in classes:
                if sum(per.values()) >= target:
                    break
                if cursor[c] < len(pools[s][c]):
                    chosen.append(pools[s][c][cursor[c]])
                    cursor[c] += 1
                    per[c] += 1
                    progressed = True
            if not progressed:
                break
        per_subject[s] = per

    if len(chosen) != args.n:
        raise SystemExit(f"抽样数量 {len(chosen)} != {args.n}（池不足）")

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "seed_sample/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "eeg_dir": str(eeg_dir),
            "labels": str(args.labels),
            "labels_sha256": sha256_file(Path(args.labels)),
            "files": files,
        },
        "subject_map": subjects,
        "split": {"g_dev": g_dev, "e_test": e_test, "rule": "按文件名前缀排序；前 11 G-dev，后 4 E-test"},
        "labels": ["negative", "neutral", "positive"],
        "n": args.n,
        "seed": args.seed,
        "segment_unit": "1 s（Preprocessed_EEG 200 Hz，非重叠）",
        "raw_shape_per_segment": [62, 200],
        "available_by_subject_class": {
            s: {c: available[(s, c)] for c in sorted(pools[s])} for s in all_ids
        },
        "sample_counts_by_subject_class": per_subject,
        "trial_ids": chosen,
    }
    # 反查 class
    class_of = {}
    for s in all_ids:
        for c, ids in pools[s].items():
            for tid in ids:
                class_of[tid] = c
    result["class_totals"] = dict(Counter(class_of[t] for t in chosen))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(chosen)} segments; class totals {result['class_totals']}")
    print(f"  G-dev {len(g_dev)} 被试, E-test {len(e_test)} 被试")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
