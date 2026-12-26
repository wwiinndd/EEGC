#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_seed_seg_subsets.py — SEED 段级 adapter：生成 G-dev / E-test 的可加载 subset。

为什么需要
----------
SEED 的官方分发是 `Preprocessed_EEG/*.mat`（15 clip × (62, T)），不是 `X.npy` 行布局；
R/F 的 `load_subset`/`load_subset_any` 只认 `source.x.path` + `labels` + `meta`。
本工具把 **1 s 非重叠段** 物化成 npy 三件套 + `subset` manifest，并写 provenance。

口径（预注册）
--------------
- 段：每 1 s 非重叠段 = 一条 trial；200 Hz → 每段 200 样本；
- 被试：仍按 `build_seed_sample.py` 的前缀排序映射（sub-01..sub-15），前 `--gdev` 个为
  G-dev，其余为 E-test；
- 抽样：`subject × class` 分层，每被试每类 `--n-per-class` 段，seed `--seed`；
  类别来自 `label.mat` 的 15 个 clip 标签（段继承所属 clip）；
- 不复制原始 .mat；只物化被抽中的段。

产物
----
    <npy-dir>/<subset_id>/X.npy        (n, 62, 200) float32
    <npy-dir>/<subset_id>/labels.npy   (n,) <U8
    <npy-dir>/<subset_id>/meta.csv
    data/subsets/<subset_id>.json                # subset manifest（与 T1/T2 同 schema）
    data/subsets/<subset_id>.provenance.json     # 来源文件、抽样参数、通道假设、自检
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "pipelines"))
DEFAULT_EEG = Path("/home/argonaut/DataDisk/Emotion/SEED dataset/Preprocessed_EEG")
DEFAULT_LABELS = Path("/home/argonaut/DataDisk/Emotion/SEED dataset/label.mat")
LABEL_MAP = {1: "positive", 0: "neutral", -1: "negative"}
# SEED 官方 62 导 10-20 顺序（外部 curated；本仓库未独立核验，R 引用时必须标 curated_unverified）
SEED_CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ",
    "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
]
FRONTAL = ["FP1", "FP2", "AF3", "AF4", "F7", "F8"]
OCCIPITAL = ["O1", "O2", "PO7", "PO8", "CB1", "CB2"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def subject_prefixes(eeg_dir: Path) -> dict[str, str]:
    prefixes = sorted({p.stem.split("_")[0] for p in eeg_dir.glob("*.mat")})
    if len(prefixes) != 15:
        raise SystemExit(f"期望 15 个被试前缀，实际 {len(prefixes)}")
    return {f"sub-{i:02d}": name for i, name in enumerate(prefixes, 1)}


def trial_keys(doc: dict, trial: int) -> str:
    keys = [k for k in doc if not k.startswith("__") and k.endswith(f"_eeg{trial}")]
    if len(keys) != 1:
        raise SystemExit(f"trial {trial} 键异常：{keys}")
    return keys[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SEED 段级 adapter：生成 G-dev/E-test subset")
    ap.add_argument("--eeg-dir", default=str(DEFAULT_EEG))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--npy-dir", default="/home/argonaut/DataDisk/Emotion/SEED dataset/segments")
    ap.add_argument("--subsets-dir", default=str(ROOT / "data" / "subsets"))
    ap.add_argument("--n-per-class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--gdev", type=int, default=11)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    eeg_dir = Path(args.eeg_dir)
    labels_doc = loadmat(Path(args.labels))
    label_vec = [int(x) for x in np.asarray(labels_doc["label"]).ravel()]
    if len(label_vec) != 15 or not set(label_vec) <= set(LABEL_MAP):
        raise SystemExit(f"label.mat 不是 15 个 1/0/-1：{label_vec}")
    labels_by_trial = [LABEL_MAP[x] for x in label_vec]
    subjects = subject_prefixes(eeg_dir)
    all_ids = sorted(subjects)
    g_dev, e_test = all_ids[: args.gdev], all_ids[args.gdev:]
    if not e_test:
        raise SystemExit("E-test 为空")

    # 复用 EXP-032 已登记的文件 sha256 / subject_map（避免重复哈希 16 GB）
    prior = ROOT / "runs" / "exp032-seed-sample-20261106-162550" / "seed_sample.json"
    prior_doc = json.loads(prior.read_text(encoding="utf-8")) if prior.is_file() else {}
    file_meta = {Path(f["path"]).stem: f for f in (prior_doc.get("source", {}).get("files") or [])}

    # 第一遍：只读头，定位每个 (subject, session, trial) 的段数
    seg_index = defaultdict(list)  # (sid, session) -> [(trial, seg, label)]
    shapes = {}
    for sid in all_ids:
        prefix = subjects[sid]
        for path in sorted(eeg_dir.glob(f"{prefix}_*.mat")):
            wh = whosmat(str(path))
            by = {name: shape for name, shape, *_ in wh if not name.startswith("__")}
            for trial in range(1, 16):
                key = trial_keys(by, trial)
                ch, t = int(by[key][0]), int(by[key][1])
                if ch != 62:
                    raise SystemExit(f"{path.name} {key} 通道数 {ch} != 62")
                n_seg = t // 200
                shapes[(path.stem, trial)] = n_seg
                for seg in range(n_seg):
                    seg_index[(sid, path.stem)].append((trial, seg, labels_by_trial[trial - 1]))

    # 抽样：subject × class 分层
    rng = random.Random(args.seed)
    chosen = {}  # sid -> list[(session, trial, seg, label)]
    for sid in all_ids:
        pools = defaultdict(list)
        for (s_, session), items in seg_index.items():
            if s_ != sid:
                continue
            for trial, seg, label in items:
                pools[label].append((session, trial, seg, label))
        chosen[sid] = []
        for label in sorted(pools):
            pool = pools[label]
            if len(pool) < args.n_per_class:
                raise SystemExit(f"{sid} 的 {label} 只有 {len(pool)} 段 < {args.n_per_class}")
            # 逐 (sid,label) 独立 RNG：与遍历顺序、其他被试无关
            local = random.Random(f"{args.seed}|{sid}|{label}")
            pick = local.sample(sorted(pool), args.n_per_class)
            chosen[sid].extend(pick)

    npy_root = Path(args.npy_dir)
    subsets_dir = Path(args.subsets_dir)

    def build_stage(subset_id: str, sids: list[str], role: str) -> dict:
        # 排序：subject 内按 (session, trial, seg)，保证 records 连续
        rows = []
        for sid in sids:
            for session, trial, seg, label in sorted(chosen[sid]):
                rows.append((sid, session, trial, seg, label))
        n = len(rows)
        X = np.empty((n, 62, 200), dtype=np.float32)
        y = np.empty(n, dtype="<U8")
        out_dir = npy_root / subset_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # 按文件读取：一次 loadmat 取该文件被选中的所有段
        by_file = defaultdict(list)
        for i, (sid, session, trial, seg, label) in enumerate(rows):
            by_file[session].append((i, trial, seg, label))
        for session, items in by_file.items():
            path = eeg_dir / f"{session}.mat"
            doc = loadmat(path)
            for i, trial, seg, label in items:
                arr = np.asarray(doc[trial_keys(doc, trial)], dtype=np.float32)
                X[i] = arr[:, seg * 200:(seg + 1) * 200]
                y[i] = label
            del doc

        np.save(out_dir / "X.npy", X)
        np.save(out_dir / "labels.npy", y)
        with open(out_dir / "meta.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["", "subject", "session", "trial", "seg"])
            for i, (sid, session, trial, seg, label) in enumerate(rows):
                w.writerow([i, sid, session, trial, seg])

        # records：按 (subject, session) 连续分组
        records = []
        start = 0
        for i in range(1, n + 1):
            if i == n or (rows[i][0], rows[i][1]) != (rows[start][0], rows[start][1]):
                seg_rows = rows[start:i]
                cc = Counter(r[4] for r in seg_rows)
                records.append({
                    "subject_id": rows[start][0], "session": rows[start][1],
                    "row_start": start, "row_end": i - 1, "n_trials": i - start,
                    "class_counts": dict(sorted(cc.items())),
                })
                start = i
        per_class = Counter(r[4] for r in rows)
        subset_id_path = subsets_dir / f"{subset_id}.json"
        manifest = {
            "subset_id": subset_id,
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
            "dataset_id": "ds-seed",
            "selection": {
                "unit": "segment",
                "subjects": sids,
                "sessions": sorted({r[1] for r in rows}),
                "rule": f"1 s 非重叠段；subject × class 分层，每被试每类 {args.n_per_class} 段；seed={args.seed}",
                "seed": args.seed,
            },
            "source": {
                "x": {"path": str(out_dir / "X.npy"), "sha256": sha256_file(out_dir / "X.npy"),
                      "shape": list(X.shape), "dtype": "<f4"},
                "labels": {"path": str(out_dir / "labels.npy"), "sha256": sha256_file(out_dir / "labels.npy"),
                           "dtype": "<U8"},
                "meta": {"path": str(out_dir / "meta.csv"), "sha256": sha256_file(out_dir / "meta.csv")},
            },
            "records": records,
            "totals": {
                "n_records": len(records), "n_subjects": len(sids),
                "n_sessions": len({r[1] for r in rows}), "n_trials": n,
                "per_class": dict(sorted(per_class.items())),
                "bytes_float32": int(X.size * 4),
            },
            "notes": [
                "段级 adapter（1 s 非重叠段）；非官方 trial 划分，不能与文献 SEED 数字直接比较",
                "通道顺序为外部 curated（SEED 官方 62 导），本仓库未独立核验；见 provenance 自检",
            ],
        }
        subsets_dir.mkdir(parents=True, exist_ok=True)
        subset_id_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # provenance（可复算抽样；不复制 .mat）
        files = []
        for session in sorted({r[1] for r in rows}):
            path = eeg_dir / f"{session}.mat"
            meta = file_meta.get(session)
            files.append({"session": session, "path": str(path),
                          "sha256": (meta or {}).get("sha256"),
                          "size_bytes": path.stat().st_size})
        provenance = {
            "schema": "seed_seg_adapter/v1",
            "subset_id": subset_id,
            "role": role,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "source_files": files,
            "spec": {"n_per_class": args.n_per_class, "seed": args.seed, "segment_samples": 200,
                     "segment_unit": "1 s 非重叠段", "sfreq": 200, "labels": ["negative", "neutral", "positive"]},
            "channel_assumption": {
                "count": 62, "names": SEED_CHANNELS, "verified": False,
                "verification_status": "curated_unverified",
                "source": "SEED 官方 62 导 10-20 顺序（外部资料；本仓库未独立核验）",
                "warning": "R 的通道规则引用该映射时必须标 curated；不得写成 confirmed",
            },
            "self_check": {},
        }
        # 自检：枕区 alpha 应高于额区（弱证据，只用于标记映射是否明显反了）
        occ = [i for i, c in enumerate(SEED_CHANNELS) if c in OCCIPITAL]
        fro = [i for i, c in enumerate(SEED_CHANNELS) if c in FRONTAL]
        from primitives import bandpass_epochs  # noqa: PLC0415
        alpha = np.log(np.var(bandpass_epochs(X, 200.0, (8.0, 13.0)), axis=-1) + 1e-12)
        delta = np.log(np.var(bandpass_epochs(X, 200.0, (1.0, 4.0)), axis=-1) + 1e-12)
        checks = {}
        for name, arr, expect in (("alpha_occipital_minus_frontal", alpha, ">0（眼开时弱，可不显著）"),
                                  ("delta_frontal_minus_occipital", delta, ">0（额区慢波/眼动更强）")):
            per_subj = {}
            for sid in sids:
                mk = np.array([r[0] == sid for r in rows])
                if name.startswith("alpha"):
                    per_subj[sid] = float(np.mean(arr[np.ix_(mk, occ)]) - np.mean(arr[np.ix_(mk, fro)]))
                else:
                    per_subj[sid] = float(np.mean(arr[np.ix_(mk, fro)]) - np.mean(arr[np.ix_(mk, occ)]))
            checks[name] = {
                "per_subject": per_subj,
                "subjects_with_positive": sum(1 for v in per_subj.values() if v > 0),
                "n_subjects": len(sids), "expected": expect,
            }
        checks["note"] = ("仅弱证据，不是通道映射的独立确认；SEED 为眼开看电影数据，"
                          "枕区 alpha 优势可能不明显。R 引用通道名时必须标 curated_unverified。")
        provenance["self_check"]["channel_topography"] = checks
        (subsets_dir / f"{subset_id}.provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {subset_id_path} n={n} classes={dict(sorted(per_class.items()))} "
              f"alpha_post>ant={checks['alpha_occipital_minus_frontal']['subjects_with_positive']}/{len(sids)}, delta_ant>post={checks['delta_frontal_minus_occipital']['subjects_with_positive']}/{len(sids)}")
        return manifest

    if not args.overwrite:
        for sid in ["dev", "eval"]:
            p = subsets_dir / f"{sid}-seed-{3 * args.n_per_class}-s{args.gdev if sid == 'dev' else len(e_test)}.json"
            if p.exists():
                raise SystemExit(f"输出已存在：{p}（加 --overwrite）")
    build_stage(f"dev-seed-{3 * args.n_per_class}-s{len(g_dev)}", g_dev, "G-dev")
    build_stage(f"eval-seed-{3 * args.n_per_class}-s{len(e_test)}", e_test, "E-test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
