#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_subset.py — 从已登记的 epoch 数据集生成可复现子集 manifest

只支持 ds-bnci2014-004（首个冒烟数据集）。产出的是**行号 manifest**，
不复制数据；需要 materialize 时再由分析域按 manifest 取行。

用法
----
    python3 tools/make_subset.py \
      --inventory data/inventory/inventory-2026-10-20.json \
      --dataset-id ds-bnci2014-004 \
      --subjects sub-01,sub-02,sub-03 \
      --out data/subsets/smoke-bnci2014-004-s3.json

字段口径
--------
- 抽样单位 = 被试；被选被试保留其全部有标签 session 与 trial（计划见
  notes/smoke-test-plan-2026-10-23.md）。
- 源文件与行号都写进 manifest；split 必须 run 前冻结（INV-031）。
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as _dt
import hashlib
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUPPORTED = {"ds-bnci2014-004", "ds-bnci2014-002"}
LABELED_SESSIONS = ["0train", "1train", "2train"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def npy_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: 不是 .npy")
        major = fh.read(2)[0]
        hlen = struct.unpack("<H" if major == 1 else "<I", fh.read(2 if major == 1 else 4))[0]
        return ast.literal_eval(fh.read(hlen).decode("latin1"))


def read_npy_unicode(path: Path) -> list[str]:
    meta = npy_header(path)
    descr = meta["descr"]
    if not descr.startswith("<U"):
        raise ValueError(f"{path}: 期望 <U 字符串数组，实际 {descr}")
    width = int(descr[2:])
    n = meta["shape"][0]
    with open(path, "rb") as fh:
        fh.read(6)
        major = fh.read(2)[0]
        hlen = struct.unpack("<H" if major == 1 else "<I", fh.read(2 if major == 1 else 4))[0]
        fh.read(hlen)
        raw = fh.read(n * width * 4)
    return [raw[i * width * 4:(i + 1) * width * 4].decode("utf-32le").rstrip("\x00") for i in range(n)]


def load_inventory(path: Path, dataset_id: str) -> dict:
    inv = json.loads(path.read_text(encoding="utf-8"))
    for ds in inv.get("datasets", []):
        if ds.get("dataset_id") == dataset_id:
            return ds
    raise ValueError(f"inventory 中没有 {dataset_id}")


def parse_subjects(raw: str | None, first_n: int | None, available: list[str]) -> list[str]:
    if first_n is not None:
        return sorted(available, key=lambda s: int(s.split("-")[1]))[:first_n]
    if not raw:
        raise ValueError("必须给 --subjects 或 --first-n")
    wanted = [x.strip() for x in raw.split(",") if x.strip()]
    missing = [s for s in wanted if s not in available]
    if missing:
        raise ValueError(f"这些被试不在数据集中：{missing}")
    return wanted


def build(dataset: dict, subjects: list[str], sessions: list[str], subset_id: str) -> dict:
    root = Path(dataset["root"])
    x_path = root / "X.npy"
    y_path = root / "labels.npy"
    meta_path = root / "meta.csv"
    for p in (x_path, y_path, meta_path):
        if not p.is_file():
            raise ValueError(f"缺文件：{p}")

    x_meta = npy_header(x_path)
    shape = list(x_meta["shape"])
    if len(shape) != 3:
        raise ValueError(f"X.npy 期望 3 维，实际 {shape}")
    descr = x_meta["descr"]
    itemsize = int(descr[2:]) if descr.startswith("<f") else 8

    labels = read_npy_unicode(y_path)
    rows = list(csv.DictReader(open(meta_path, encoding="utf-8")))
    if len(rows) != shape[0] or len(labels) != shape[0]:
        raise ValueError(f"行数不一致 X={shape[0]} y={len(labels)} meta={len(rows)}")

    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        subject = f"sub-{int(row['subject']):02d}"
        if subject in subjects and row["session"] in sessions:
            grouped[(subject, row["session"])].append(i)

    records = []
    for subject in subjects:
        for session in sessions:
            idx = grouped.get((subject, session), [])
            if not idx:
                continue
            if idx[-1] - idx[0] + 1 != len(idx):
                raise ValueError(f"{subject}/{session} 行号不连续：{idx[0]}..{idx[-1]} n={len(idx)}")
            counts = Counter(labels[i] for i in idx)
            records.append({
                "subject_id": subject,
                "session": session,
                "row_start": idx[0],
                "row_end": idx[-1],
                "n_trials": len(idx),
                "class_counts": dict(sorted(counts.items())),
            })

    if not records:
        raise ValueError("所选被试/session 没有行")
    total = sum(r["n_trials"] for r in records)
    per_class: Counter = Counter()
    for r in records:
        per_class.update(r["class_counts"])
    return {
        "subset_id": subset_id,
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_id": dataset["dataset_id"],
        "selection": {
            "unit": "subject",
            "subjects": subjects,
            "sessions": sessions,
            "rule": "保留所选被试的全部有标签 session 的全部 trial；测试集不抽样",
            "seed": None,
        },
        "source": {
            "x": {"path": str(x_path), "sha256": sha256_file(x_path), "shape": shape, "dtype": descr},
            "labels": {"path": str(y_path), "sha256": sha256_file(y_path), "dtype": npy_header(y_path)["descr"]},
            "meta": {"path": str(meta_path), "sha256": sha256_file(meta_path)},
        },
        "records": records,
        "totals": {
            "n_records": len(records),
            "n_subjects": len({r["subject_id"] for r in records}),
            "n_sessions": len({r["session"] for r in records}),
            "n_trials": total,
            "per_class": dict(sorted(per_class.items())),
            "bytes_float64": total * shape[1] * shape[2] * 8,
            "bytes_float32": total * shape[1] * shape[2] * 4,
        },
        "notes": [
            "行号 manifest，不复制数据；加载时按 row_start..row_end 取 X.npy",
            "3 被试是 subject-level 划分的最小值；n_subjects<20 只能报 directional",
            "split 必须 run 前冻结（INV-031）；看到结果后重抽样即条件变更",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成 epoch 数据集的可复现子集 manifest")
    ap.add_argument("--inventory", default="data/inventory/inventory-2026-10-20.json")
    ap.add_argument("--dataset-id", default="ds-bnci2014-004", choices=sorted(SUPPORTED))
    ap.add_argument("--root", default=None, help="覆盖 inventory 的 dataset root（数据盘重分类后使用）")
    ap.add_argument("--subjects", default=None, help="逗号分隔，如 sub-01,sub-02,sub-03")
    ap.add_argument("--first-n", type=int, default=None, help="按被试编号取前 N 个")
    ap.add_argument("--sessions", default=",".join(LABELED_SESSIONS))
    ap.add_argument("--subset-id", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    try:
        dataset = load_inventory(Path(args.inventory), args.dataset_id)
        root = Path(args.root) if args.root else Path(dataset["root"])
        dataset = {**dataset, "root": str(root)}
        available = sorted({f"sub-{int(r['subject']):02d}" for r in csv.DictReader(open(root / "meta.csv", encoding="utf-8"))})
        subjects = parse_subjects(args.subjects, args.first_n, available)
        sessions = [x.strip() for x in args.sessions.split(",") if x.strip()]
        subset_id = args.subset_id or f"subset-{args.dataset_id}-s{len(subjects)}"
        payload = build(dataset, subjects, sessions, subset_id)
    except (OSError, ValueError) as exc:
        print(f"输入错误：{exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    t = payload["totals"]
    print(f"{payload['subset_id']}: {t['n_trials']} trials / {t['n_subjects']} subjects / {t['n_sessions']} sessions")
    print(f"per class: {t['per_class']}  float32={t['bytes_float32']/1e6:.1f} MB  float64={t['bytes_float64']/1e6:.1f} MB")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
