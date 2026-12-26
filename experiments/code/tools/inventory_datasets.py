#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inventory_datasets.py — 数据盘只读盘点（O-1）

依据
----
- docs/analagent/05-data-leakage.md §3（registry 字段）/ §10–§12（数据入口、标签、通道）
- docs/analagent/15-experiment-design.md §1.3（能力声明字段）
- docs/analagent/INVARIANTS.md INV-003 / INV-015（失败必须显式、不得静默跳过）

只做三件事，全部只读：
  1. 解析原生文件头（EDF/BDF，字段按信号块内偏移读取；实际文件是"字段块"排布，
     本工具先按标准信号块读，失败再按字段块读，二者都失败即显式失败）；
  2. 逐记录统计被试 / 采样率 / 通道 / 时长 / 标签（BNCI 的 npy+meta.csv，TUSZ 的 csv_bi）；
  3. 可选逐文件 sha256（--hash）。

输出一份 JSON 清单；**不写数据目录**。registry 由 tools/build_registry.py 依据本清单生成。

用法
----
    python3 tools/inventory_datasets.py \
        --data-root /home/argonaut/DataDisk \
        --out data/inventory/inventory.json --hash

    # 只盘一个数据集
    python3 tools/inventory_datasets.py --data-root ... --datasets bnci2014-002
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

HASH_CHUNK = 8 * 1024 * 1024
LABEL_WINDOW_S = 30.0
LABEL_GUARD_S = 30.0
LABEL_OVERLAP = 0.5


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _s(raw: bytes) -> str:
    return raw.decode("latin1").strip()


def parse_edf_header(path: Path) -> dict:
    """读取 EDF/BDF 头。返回 ns / dur / labels / sfreq / date / nrec 等。

    实测：本盘全部 EDF/BDF 的 16 字节 label 块连续存放（字段块排布），
    与"每信号 256 字节块"的标准排布不同。这里先识别再解析；两种都失败即抛错。
    """
    with open(path, "rb") as fh:
        head = fh.read(256)
        if len(head) < 256:
            raise ValueError("文件短于 256 字节")
        ns = int(_s(head[252:256]))
        header_bytes = int(_s(head[184:192]))
        dur = float(_s(head[244:252]))
        nrec_raw = _s(head[236:244])
        nrec = int(nrec_raw) if nrec_raw not in ("", "-1") else None
        if ns <= 0 or dur <= 0:
            raise ValueError(f"非法头 ns={ns} dur={dur}")
        if header_bytes < 256 + ns * 256:
            raise ValueError(f"header_bytes={header_bytes} 小于最小结构")
        fh.seek(256)
        block = fh.read(header_bytes - 256)

    def field_block(name: bytes, n: int) -> list[str]:
        return [block[i * n:(i + 1) * n].decode("latin1").strip() for i in range(ns)]

    # 字段块排布：labels 连续 ns*16，之后 ns*80 ...
    field_nsamp_off = ns * 16 + ns * 80 + ns * 8 * 5 + ns * 80
    def try_layout(kind: str) -> dict | None:
        try:
            if kind == "field":
                labels = field_block(b"", 16)
                nsamp = [int(block[field_nsamp_off + i * 8:field_nsamp_off + (i + 1) * 8].decode("latin1").strip() or 0)
                         for i in range(ns)]
            else:
                labels = [block[i * 256:i * 256 + 16].decode("latin1").strip() for i in range(ns)]
                nsamp = [int(block[i * 256 + 216:i * 256 + 224].decode("latin1").strip() or 0) for i in range(ns)]
        except (ValueError, UnicodeDecodeError):
            return None
        # 少数 DEAP 文件末尾有空的占位通道（48→49），允许 <=2 个空 label
        if sum(1 for x in labels if not x) <= 2 and all(v > 0 for v in nsamp):
            return {"labels": labels, "nsamp": nsamp}
        return None

    chosen = try_layout("field") or try_layout("signal")
    if chosen is None:
        raise ValueError("EDF header 解析失败（两种排布均不合法）")

    date_raw = _s(head[168:176])
    date = None
    try:
        dd, mm, yy = date_raw.split(".")
        year = int(yy)
        if year < 100:
            year += 2000
        date = _dt.date(year, int(mm), int(dd)).isoformat()
    except Exception:
        date = None

    sfreq = sorted({round(v / dur, 6) for v in chosen["nsamp"]})
    # EDF 允许逐通道不同采样率（TUSZ 常见 1 Hz 标注通道 + 256 Hz EEG）。
    # registry 的 sampling_rate_hz 是记录级标量 ⇒ 取最高（EEG）率，并保留逐通道列表。
    return {
        "format": "bdf" if head[:8].lstrip(b"\xff") == b"BIOSEMI" else "edf",
        "ns": ns,
        "nrec": nrec,
        "record_duration_s": dur,
        "duration_s": (nrec * dur if nrec is not None else None),
        "sampling_rate_hz": max(sfreq),
        "sampling_rates_by_channel": sfreq,
        "channels": chosen["labels"],
        "date": date,
        "header_bytes": header_bytes,
    }


def parse_npy_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError("不是 .npy")
        major, _minor = fh.read(2)
        hlen = struct.unpack("<H" if major == 1 else "<I", fh.read(2 if major == 1 else 4))[0]
        header = fh.read(hlen).decode("latin1")
    import ast
    meta = ast.literal_eval(header)
    return {"descr": meta["descr"], "shape": list(meta["shape"]), "fortran_order": meta.get("fortran_order", False)}


def read_npy_unicode(path: Path) -> list[str]:
    meta = parse_npy_header(path)
    if not meta["descr"].startswith("<U"):
        raise ValueError(f"期望 <U 字符串数组，实际 {meta['descr']}")
    width = int(meta["descr"][2:])
    n = meta["shape"][0]
    with open(path, "rb") as fh:
        fh.read(6)
        major = fh.read(2)[0]
        hlen = struct.unpack("<H" if major == 1 else "<I", fh.read(2 if major == 1 else 4))[0]
        fh.read(hlen)
        raw = fh.read(n * width * 4)
    out = []
    for i in range(n):
        chunk = raw[i * width * 4:(i + 1) * width * 4]
        out.append(chunk.decode("utf-32le").rstrip("\x00"))
    return out


def parse_csv_bi(path: Path) -> list[tuple[float, float]]:
    """TUSZ term-based 标注：只取 seiz 区间。"""
    intervals: list[tuple[float, float]] = []
    if not path.exists():
        return intervals
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split(",")
            if len(parts) < 4 or parts[0].strip() == "channel":
                continue
            if parts[3].strip() == "seiz":
                intervals.append((float(parts[1]), float(parts[2])))
    return intervals


def window_labels(duration_s: float, intervals: list[tuple[float, float]]) -> Counter:
    """§11.2 窗规则：30 s / 30 s、overlap_fraction≥0.5、guard 30 s。"""
    counts: Counter = Counter()
    if duration_s is None:
        return counts
    n = int((duration_s + 1e-9) // LABEL_WINDOW_S)
    for i in range(n):
        a = i * LABEL_WINDOW_S
        b = a + LABEL_WINDOW_S
        overlap = sum(max(0.0, min(b, e) - max(a, s)) for s, e in intervals)
        if overlap / LABEL_WINDOW_S >= LABEL_OVERLAP:
            counts["seizure"] += 1
        elif any(a < e + LABEL_GUARD_S and b > s - LABEL_GUARD_S for s, e in intervals):
            counts["excluded_guard"] += 1
        else:
            counts["background"] += 1
    counts["total_windows"] = n
    return counts


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# 各数据集盘点
# ---------------------------------------------------------------------------
def inventory_faced(root: Path, data_root: Path, do_hash: bool) -> dict:
    base = root / "Emotion" / "FACED"
    records, failures = [], []
    subjects = sorted(p for p in (base / "Data").iterdir() if p.is_dir())
    for subj_dir in subjects:
        subject = subj_dir.name
        data_bdf = subj_dir / "data.bdf"
        evt_bdf = subj_dir / "evt.bdf"
        info_json = subj_dir / "recordInformation.json"
        rec = {
            "subject_id": subject,
            "recording_id": "rec01",
            "path": str(data_bdf),
            "size_bytes": None,
            "sha256": None,
            "channels": None,
            "sampling_rate_hz": None,
            "duration_s": None,
            "date": None,
            "native_format": "bdf",
            "extra_files": [],
            "trial_count": 28,
            "labels": {"source": "annotation", "trial_count": 28, "window": None},
            "note": "",
        }
        if not data_bdf.is_file() or data_bdf.stat().st_size == 0:
            failures.append({"subject_id": subject, "path": str(data_bdf), "reason": "missing_or_empty_signal_file"})
            continue
        try:
            hdr = parse_edf_header(data_bdf)
        except Exception as exc:  # noqa: BLE001
            failures.append({"subject_id": subject, "path": str(data_bdf), "reason": f"header_parse_failed: {exc}"})
            continue
        rec.update({
            "size_bytes": data_bdf.stat().st_size,
            "channels": {"count": hdr["ns"], "names": hdr["channels"]},
            "sampling_rate_hz": hdr["sampling_rate_hz"],
            "duration_s": hdr["duration_s"],
            "date": None,
            "note": f"raw .bdf {hdr['duration_s']} s; events in {evt_bdf.name}",
        })
        if info_json.is_file():
            try:
                info = json.loads(info_json.read_text(encoding="utf-8"))
                exam = info.get("ExamTime")
                if exam:
                    rec["date"] = str(exam)[:10]
                if info.get("SampleRate") and rec["sampling_rate_hz"] != info.get("SampleRate"):
                    rec["note"] += f"; recordInformation.SampleRate={info.get('SampleRate')}"
            except Exception:  # noqa: BLE001
                pass
        if evt_bdf.is_file() and evt_bdf.stat().st_size:
            rec["extra_files"].append({"role": "events", "path": str(evt_bdf), "size_bytes": evt_bdf.stat().st_size,
                                       "sha256": sha256_file(evt_bdf) if do_hash else None})
        if do_hash:
            rec["sha256"] = sha256_file(data_bdf)
        records.append(rec)
    return {
        "dataset_id": "ds-faced",
        "display_name": "FACED (Finer-grained Affective Computing EEG Dataset)",
        "root": str(base),
        "records": records,
        "failures": failures,
        "summary": {
            "n_records": len(records),
            "n_subjects": len({r["subject_id"] for r in records}),
            "n_failures": len(failures),
        },
    }


def inventory_tusz(root: Path, data_root: Path, do_hash: bool) -> dict:
    base = root / "Epolepsy" / "TUSZ"
    edf_root = base / "edf"
    records, failures = [], []
    for split in ("train", "dev", "eval"):
        for edf in sorted(edf_root.glob(f"{split}/*/*/*/*.edf")):
            parts = edf.relative_to(edf_root).parts
            subject = parts[1]
            session = parts[2]
            montage = parts[3]
            if edf.stat().st_size == 0:
                failures.append({"subject_id": subject, "path": str(edf), "reason": "zero_byte_file"})
                continue
            try:
                hdr = parse_edf_header(edf)
            except Exception as exc:  # noqa: BLE001
                failures.append({"subject_id": subject, "path": str(edf), "reason": f"header_parse_failed: {exc}"})
                continue
            csv_bi = edf.with_suffix("")  # not used; kept explicit below
            csv_bi = Path(str(edf)[:-4] + ".csv_bi")
            intervals = parse_csv_bi(csv_bi)
            counts = window_labels(hdr["duration_s"], intervals)
            tpart = edf.stem.rsplit("_", 1)[-1]
            recording_id = "".join(ch for ch in (session + "-" + tpart + "-" + montage) if ch.isalnum())
            records.append({
                "subject_id": subject,
                "recording_id": recording_id,
                "split_side": split,
                "session": session,
                "montage": montage,
                "path": str(edf),
                "size_bytes": edf.stat().st_size,
                "sha256": sha256_file(edf) if do_hash else None,
                "channels": {"count": hdr["ns"], "names": hdr["channels"]},
                "sampling_rate_hz": hdr["sampling_rate_hz"],
                "duration_s": hdr["duration_s"],
                "date": hdr["date"],
                "native_format": "edf",
                "trial_count": counts.get("seizure", 0) + counts.get("background", 0),
                "label_counts": dict(counts),
                "n_seizure_intervals": len(intervals),
                "note": "",
            })
    # 标注文件也可能是 0 字节（拷贝中断）：显式记录，不静默当作"无标注"
    for split in ("train", "dev", "eval"):
        for ann in sorted(edf_root.glob(f"{split}/*/*/*/*.csv*")):
            if ann.stat().st_size == 0:
                failures.append({
                    "subject_id": ann.relative_to(edf_root).parts[1],
                    "path": str(ann),
                    "reason": "zero_byte_annotation",
                })
    return {
        "dataset_id": "ds-tusz",
        "display_name": "TUSZ v2.0.3 (TUH EEG Seizure Corpus)",
        "root": str(base),
        "records": records,
        "failures": failures,
        "summary": {
            "n_records": len(records),
            "n_subjects": len({r["subject_id"] for r in records}),
            "n_failures": len(failures),
            "by_split": dict(Counter(r["split_side"] for r in records)),
        },
    }


BNCI_CLASS_ORDER = {
    "BNCI2014_002": ["right_hand", "feet"],
    "BNCI2014_004": ["left_hand", "right_hand"],
}


def inventory_bnci(root: Path, data_root: Path, do_hash: bool) -> list[dict]:
    out = []
    for name in ("BNCI2014_002", "BNCI2014_004"):
        base = root / "Action" / name
        ds = {
            "dataset_id": "ds-" + name.lower().replace("_", "-"),
            "display_name": name + " (preprocessed epochs)",
            "root": str(base),
            "records": [],
            "failures": [],
            "excluded": [],
            "summary": {},
        }
        x_npy = base / "X.npy"
        y_npy = base / "labels.npy"
        meta_csv = base / "meta.csv"
        missing = [p.name for p in (x_npy, y_npy, meta_csv) if not p.is_file()]
        if missing:
            ds["failures"].append({"path": str(base), "reason": "missing_files: " + ",".join(missing)})
            out.append(ds)
            continue
        x_meta = parse_npy_header(x_npy)
        labels = read_npy_unicode(y_npy)
        rows = list(csv.DictReader(open(meta_csv, encoding="utf-8")))
        if len(rows) != len(labels) or len(labels) != x_meta["shape"][0]:
            ds["failures"].append({"path": str(base), "reason": f"行数不一致 X={x_meta['shape'][0]} y={len(labels)} meta={len(rows)}"})
            out.append(ds)
            continue
        x_hash = sha256_file(x_npy) if do_hash else None
        extra = [
            {"role": "labels", "path": str(y_npy), "size_bytes": y_npy.stat().st_size, "sha256": sha256_file(y_npy) if do_hash else None},
            {"role": "meta", "path": str(meta_csv), "size_bytes": meta_csv.stat().st_size, "sha256": sha256_file(meta_csv) if do_hash else None},
        ]
        class_counts = Counter(labels)
        if name == "BNCI2014_002":
            by_subject = defaultdict(list)
            for i, row in enumerate(rows):
                by_subject[row["subject"]].append(i)
            for subject in sorted(by_subject, key=int):
                idx = by_subject[subject]
                dist = Counter(labels[i] for i in idx)
                ds["records"].append({
                    "subject_id": f"sub-{int(subject):02d}",
                    "recording_id": "rec01",
                    "path": str(x_npy),
                    "row_range": [idx[0], idx[-1]],
                    "size_bytes": x_npy.stat().st_size,
                    "sha256": x_hash,
                    "channels": {"count": x_meta["shape"][1], "names": None},
                    "sampling_rate_hz": 512,
                    "epoch_samples": x_meta["shape"][2],
                    "date": None,
                    "native_format": "other:preprocessed_npy",
                    "trial_count": len(idx),
                    "label_counts": dict(dist),
                    "extra_files": extra,
                    "note": "preprocessed epochs; 15 ch Laplacian montage (3 centres C3/Cz/C4); rows %d-%d of X.npy" % (idx[0], idx[-1]),
                })
        else:
            by_session = defaultdict(list)
            for i, row in enumerate(rows):
                by_session[(row["subject"], row["session"])].append(i)
            for (subject, session), idx in sorted(by_session.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
                dist = Counter(labels[i] for i in idx)
                if session not in ("0train", "1train", "2train"):
                    ds["excluded"].append({
                        "subject_id": f"sub-{int(subject):02d}",
                        "session": session,
                        "n_rows": len(idx),
                        "reason": "官方说明 04E/05E 无类别标签（仅前三个 session 有标签）；"
                                  "本副本却带 labels，来源不可信，禁止作为真值",
                    })
                    continue
                ds["records"].append({
                    "subject_id": f"sub-{int(subject):02d}",
                    "recording_id": "rec0" + str(int(session[0]) + 1),
                    "path": str(x_npy),
                    "row_range": [idx[0], idx[-1]],
                    "size_bytes": x_npy.stat().st_size,
                    "sha256": x_hash,
                    "channels": {"count": x_meta["shape"][1], "names": ["C3", "Cz", "C4"][: x_meta["shape"][1]]},
                    "sampling_rate_hz": 250,
                    "epoch_samples": x_meta["shape"][2],
                    "date": None,
                    "native_format": "other:preprocessed_npy",
                    "trial_count": len(idx),
                    "label_counts": dict(dist),
                    "extra_files": extra,
                    "note": f"preprocessed epochs; session {session}; rows {idx[0]}-{idx[-1]} of X.npy",
                })
        ds["summary"] = {
            "n_records": len(ds["records"]),
            "n_subjects": len({r["subject_id"] for r in ds["records"]}),
            "n_failures": len(ds["failures"]),
            "n_excluded_rows": sum(e["n_rows"] for e in ds["excluded"]),
            "x_shape": x_meta["shape"],
            "classes": dict(class_counts),
        }
        out.append(ds)
    return out


def inventory_deap(root: Path, data_root: Path, do_hash: bool) -> dict:
    """目录名叫 SEED，但文件头与通道表证明是 DEAP。

    2026-10-20 用户决定：确认身份后按 ds-deap 登记（split=OldData）。
    本副本无被试评分（ratings）文件 ⇒ 类别数/每类 trial 仍不可核实。
    """
    base = root / "Emotion" / "DEAP" / "raw_data"
    files = sorted(base.glob("*.bdf"))
    records, failures = [], []
    for p in files:
        subject = f"sub-{int(p.stem[1:]):02d}" if p.stem[1:].isdigit() else p.stem
        try:
            hdr = parse_edf_header(p)
            records.append({
                "subject_id": subject,
                "recording_id": "rec01",
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p) if do_hash else None,
                "channels": {"count": hdr["ns"], "names": hdr["channels"]},
                "sampling_rate_hz": hdr["sampling_rate_hz"],
                "duration_s": hdr["duration_s"],
                "date": hdr["date"],
                "native_format": "bdf",
                "trial_count": None,
                "note": "BDF 含 32 EEG + 外周/触发（EXG/GSR/Erg/Resp/Plet/Temp/Status）；ratings 在 metadata_csv/participant_ratings.csv",
            })
        except Exception as exc:  # noqa: BLE001
            failures.append({"subject_id": subject, "path": str(p), "reason": f"header_parse_failed: {exc}"})
    return {
        "dataset_id": "ds-deap",
        "display_name": "DEAP (Emotion/DEAP)",
        "root": str(base),
        "records": records,
        "failures": failures,
        "summary": {
            "n_records": len(records),
            "n_subjects": len({r["subject_id"] for r in records}),
            "n_failures": len(failures),
            "n_channels_seen": sorted({r["channels"]["count"] for r in records}),
            "sampling_rates": sorted({r["sampling_rate_hz"] for r in records}),
            "identity_evidence": [
                "32 个 .bdf，编号 s01–s32，采集于 2010-07/08",
                "48/49 通道，含 EXG1–EXG8 / GSR1–GSR2 / Erg1–Erg2 / Resp / Plet / Temp / Status",
                "512 Hz —— 与 DEAP (32 subjects, 48 ch, 512 Hz, UNIGE 2010) 一致；与 SEED (15 subjects, 62 ch, 200/1000 Hz) 不一致",
            ],
        },
        "identity_confirmed": True,
        "identity_note": "2026-11-02 数据盘重新分类后位于 Emotion/DEAP；用户 2026-10-20 确认按 ds-deap 登记；ratings 已到位。",
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="只读盘点数据盘（O-1）")
    ap.add_argument("--data-root", required=True, help="数据盘根目录（含 Action/Alertness/Artifact/Emotion/Epolepsy/Mental load 等类别目录）")
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--hash", action="store_true", help="逐文件 sha256（慢，默认关闭）")
    ap.add_argument("--datasets", default="", help="逗号分隔：faced,tusz,bnci,deap；默认全部")
    args = ap.parse_args(argv)

    root = Path(args.data_root).resolve()
    if not root.is_dir():
        print(f"数据根目录不存在：{root}", file=sys.stderr)
        return 2
    wanted = {x.strip() for x in args.datasets.split(",") if x.strip()}

    datasets: list[dict] = []
    if not wanted or "faced" in wanted:
        datasets.append(inventory_faced(root, root, args.hash))
    if not wanted or "tusz" in wanted:
        datasets.append(inventory_tusz(root, root, args.hash))
    if not wanted or "bnci" in wanted:
        datasets.extend(inventory_bnci(root, root, args.hash))
    unregistered = []
    if (not wanted or "deap" in wanted) and (root / "Emotion" / "DEAP" / "raw_data").is_dir():
        datasets.append(inventory_deap(root, root, args.hash))

    payload = {
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_root": str(root),
        "hashed": bool(args.hash),
        "tool": "tools/inventory_datasets.py",
        "label_window": {"length_s": LABEL_WINDOW_S, "step_s": LABEL_WINDOW_S,
                         "label_rule": "overlap_fraction", "threshold": LABEL_OVERLAP,
                         "guard_s": LABEL_GUARD_S},
        "datasets": datasets,
        "unregistered": unregistered,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 紧凑 JSON（一条记录一行）：这是机器读的事实文件，不追求人读排版
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    for ds in datasets:
        s = ds.get("summary", {})
        print(f"{ds['dataset_id']:18s} records={s.get('n_records')} subjects={s.get('n_subjects')} "
              f"failures={s.get('n_failures')}")
    for ds in unregistered:
        print(f"{ds['dataset_id']:18s} UNREGISTERED files={ds['summary']['n_files']} — {ds['reason_not_registered']}")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
