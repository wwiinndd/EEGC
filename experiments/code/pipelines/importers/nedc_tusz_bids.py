#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nedc_tusz_bids.py — TUSZ 单记录 → BIDS 投影（T-076 试点，2026-10-21）

范围（只做入口，不做整库）
--------------------------
把一个 TUSZ v2.0.3 EDF 记录投影成 BIDS raw：
  sub-<patient>/ses-<session>/eeg/
    <stem>_eeg.edf            # 原文件的字节副本（BIDS raw 是投影，不是重采样）
    <stem>_channels.tsv
    <stem>_events.tsv         # 来自 .csv_bi 的 seizure 区间
    <stem>_eeg.json
  dataset_description.json / participants.tsv
并产出一份 import manifest（bids / import / channel_map），供
tools/build_registry.py 合并进 registry。

不做：不重采样、不滤波、不生成 trial 窗、不改标签。BIDS 只是把原生记录
规范化并补齐审计面（05 §10.3）。EDF 字节与源文件相同，因此
bids.raw_path 的 hash 应等于 registry 的 fingerprint.value。

用法
----
    python3 pipelines/importers/nedc_tusz_bids.py \
      --tusz-root /media/.../data/TUSZ \
      --edf /media/.../data/TUSZ/edf/train/aaaaaaac/s001_2002/02_tcp_le/aaaaaaac_s001_t000.edf \
      --bids-root data/bids \
      --manifest-dir data/imports

幂等：同一源字节 + 同一 importer 源码 ⇒ 同一输出字节。目标已存在且 hash
不同 ⇒ 显式失败（禁止覆盖）。先写临时目录，再原子替换。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

BIDS_VERSION = "1.9.0"
TASK_LABEL = "tusz"
TARGET_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]
CANONICAL = {c.lower(): c for c in TARGET_CHANNELS}
ALIASES = {"t7": "t3", "t8": "t4", "p7": "t5", "p8": "t6"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _s(raw: bytes) -> str:
    return raw.decode("latin1").strip()


def parse_edf_header(path: Path) -> dict:
    """字段块排布的 EDF/BDF 头（与 tools/inventory_datasets.py 同口径）。"""
    with open(path, "rb") as fh:
        head = fh.read(256)
        ns = int(_s(head[252:256]))
        header_bytes = int(_s(head[184:192]))
        record_duration = float(_s(head[244:252]))
        nrec_raw = _s(head[236:244])
        nrec = int(nrec_raw) if nrec_raw not in ("", "-1") else None
        fh.seek(256)
        block = fh.read(header_bytes - 256)
    if ns <= 0 or record_duration <= 0 or len(block) < ns * 256:
        raise ValueError(f"非法 EDF 头：ns={ns} dur={record_duration}")

    def chunks(size: int, offset: int) -> list[str]:
        return [block[offset + i * size:offset + (i + 1) * size].decode("latin1").strip() for i in range(ns)]

    labels = chunks(16, 0)
    phys_dim = chunks(8, ns * 16 + ns * 80)
    nsamp = [int(x or 0) for x in chunks(8, ns * 16 + ns * 80 + ns * 8 * 5 + ns * 80)]
    if not all(nsamp):
        labels = [block[i * 256:i * 256 + 16].decode("latin1").strip() for i in range(ns)]
        phys_dim = [block[i * 256 + 96:i * 256 + 104].decode("latin1").strip() for i in range(ns)]
        nsamp = [int(block[i * 256 + 216:i * 256 + 224].decode("latin1").strip() or 0) for i in range(ns)]
    return {
        "ns": ns,
        "header_bytes": header_bytes,
        "record_duration_s": record_duration,
        "duration_s": (nrec * record_duration if nrec is not None else None),
        "channels": labels,
        "physical_dimension": phys_dim,
        "sampling_rate_hz": max(n / record_duration for n in nsamp),
    }


def normalize_channel(raw: str) -> tuple[str, str, str | None]:
    """返回 (BIDS 名, 类型, alias_of)。规则对应 05 §12.2 的有序归一化。"""
    original = raw.strip()
    text = original.upper()
    ctype = "EEG"
    if text.startswith("EEG "):
        text = text[4:]
    if text.startswith(("IBI", "BURSTS", "SUPPR", "PHOTIC")):
        return original, "MISC", None
    if text.startswith(("EKG", "ECG")):
        ctype = "ECG"
    elif text.startswith("EMG"):
        ctype = "EMG"
    elif text.startswith(("EOG", "EXG")):
        ctype = "EOG"
    for suffix in ("-REF", "-LE", "-AR", "-AV"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    text = text.strip()
    key = text.lower().replace(" ", "")
    alias = ALIASES.get(key)
    if alias:
        return CANONICAL[alias], ctype, text
    return CANONICAL.get(key, text.title() if text.isalpha() else text), ctype, None


def read_csv_bi(path: Path) -> list[dict]:
    events = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split(",")
            if len(parts) < 5 or parts[0].strip() == "channel":
                continue
            if parts[3].strip() != "seiz":
                continue
            events.append({
                "onset": float(parts[1]),
                "duration": float(parts[2]) - float(parts[1]),
                "trial_type": "seizure",
                "channels": parts[0].strip(),
                "confidence": parts[4].strip(),
            })
    return events


def build_channel_map(names: list[str], target: list[str]) -> dict:
    kept, dropped, aliases = [], [], {}
    present = set()
    for raw in names:
        canonical, ctype, alias = normalize_channel(raw)
        if canonical in target and ctype in ("EEG", "ECG", "EMG", "EOG"):
            if canonical not in present:
                present.add(canonical)
                kept.append({"name": raw, "canonical": canonical, "type": ctype})
                if alias:
                    aliases[canonical] = alias
            else:
                dropped.append({"name": raw, "reason": "duplicate"})
        else:
            reason = "not_in_target_set" if canonical not in target else "qc_rejected"
            dropped.append({"name": raw, "reason": reason})
    missing = [c for c in target if c not in present]
    return {
        "status": "aligned" if not missing else "degraded",
        "ref": "channel_map/ds-tusz.yaml",
        "n_channels_in": len(names),
        "n_channels_kept": len(kept),
        "dropped": dropped,
        "target_channels": target,
        "missing_target_channels": missing,
        "kept": kept,
        "aliases": aliases,
    }


def _display_root(path: Path) -> str:
    """registry 里的 bids.root 用仓库相对路径（与 05 §3.3 示例一致）。"""
    try:
        return str(path.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    lines = ["\t".join(header)]
    for row in rows:
        lines.append("\t".join(str(x) for x in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(src_edf: Path, bids_root: Path, manifest_dir: Path, tusz_root: Path) -> dict:
    rel = src_edf.relative_to(tusz_root / "edf").parts
    split, patient, session, montage, filename = rel
    header = parse_edf_header(src_edf)
    csv_bi = Path(str(src_edf)[:-4] + ".csv_bi")
    if not csv_bi.is_file():
        raise ValueError(f"缺标注文件：{csv_bi}")

    session_label = "".join(ch for ch in session if ch.isalnum())
    subject = "".join(ch for ch in patient if ch.isalnum())
    stem = f"sub-{subject}_ses-{session_label}_task-{TASK_LABEL}"
    eeg_dir = bids_root / f"sub-{subject}" / f"ses-{session_label}" / "eeg"

    cmap = build_channel_map(header["channels"], TARGET_CHANNELS)
    events = read_csv_bi(csv_bi)
    source_hash = sha256_file(src_edf)

    tmp = eeg_dir.parent / f".tmp-{stem}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    target_edf = tmp / f"{stem}_eeg.edf"
    shutil.copyfile(src_edf, target_edf)
    if sha256_file(target_edf) != source_hash:
        shutil.rmtree(tmp)
        raise ValueError("拷贝后 hash 不一致")

    rows = []
    for i, ch in enumerate(header["channels"]):
        canonical, ctype, _ = normalize_channel(ch)
        dim = header["physical_dimension"][i]
        unit = "uV" if dim.lower() in ("uv", "µv", "microvolt") else (dim or "n/a")
        rows.append([ch, ctype, unit, f"{header['sampling_rate_hz']:g}", ""])
    write_tsv(tmp / f"{stem}_channels.tsv",
              ["name", "type", "units", "sampling_frequency", "description"], rows)
    write_tsv(tmp / f"{stem}_events.tsv",
              ["onset", "duration", "trial_type", "channels", "confidence"],
              [[f"{e['onset']:.6f}", f"{e['duration']:.6f}", e["trial_type"], e["channels"], e["confidence"]]
               for e in events])
    sidecar = {
        "TaskName": TASK_LABEL,
        "TaskDescription": "TUH EEG Seizure Corpus v2.0.3 (term-based annotation)",
        "SamplingFrequency": header["sampling_rate_hz"],
        "PowerLineFrequency": "n/a",
        "EEGReference": "linked ears" if montage.endswith("_le") else "average",
        "SoftwareFilters": "n/a",
        "Manufacturer": "n/a",
        "RecordingType": "continuous",
        "SourceDataset": "TUSZ v2.0.3",
        "SourceFile": str(src_edf),
        "SourceSha256": source_hash,
        "SourceMontage": montage,
        "AnnotationSource": str(csv_bi),
        "AnnotationType": "csv_bi (term-based)",
    }
    (tmp / f"{stem}_eeg.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    if eeg_dir.exists():
        existing = sorted(p.name for p in eeg_dir.glob(f"{stem}_*"))
        incoming = sorted(p.name for p in tmp.glob(f"{stem}_*"))
        if existing != incoming:
            shutil.rmtree(tmp)
            raise ValueError(f"目标已存在且文件集不同：{eeg_dir}")
        for name in incoming:
            if sha256_file(eeg_dir / name) != sha256_file(tmp / name):
                shutil.rmtree(tmp)
                raise ValueError(f"目标已存在且字节不同（禁止覆盖）：{eeg_dir / name}")
        shutil.rmtree(tmp)
    else:
        eeg_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, eeg_dir)

    desc = bids_root / "dataset_description.json"
    if not desc.exists():
        desc_payload = {
            "Name": "TUSZ v2.0.3 (TUH EEG Seizure Corpus) — BIDS projection (pilot)",
            "BIDSVersion": BIDS_VERSION,
            "DatasetType": "raw",
            "License": "LicenseRef-NEDC-TUH-EEG-v6.0",
            "Authors": ["NEDC / Temple University"],
            "GeneratedBy": [{"Name": "nedc_tusz_bids.py", "Version": "0.1.0"}],
        }
        desc.write_text(json.dumps(desc_payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    participants = bids_root / "participants.tsv"
    if not participants.exists():
        write_tsv(participants, ["participant_id", "species", "institution"], [[f"sub-{subject}", "human", "TUH"]])

    outputs = sorted(eeg_dir.glob(f"{stem}_*"), key=lambda p: p.name)
    output_hashes = [{"path": str(p.relative_to(bids_root)), "sha256": sha256_file(p)} for p in outputs]
    importer_src = Path(__file__).resolve()
    recording_id = "".join(ch for ch in (session + "-" + src_edf.stem.rsplit("_", 1)[-1] + "-" + montage) if ch.isalnum())
    manifest = {
        "dataset_id": "ds-tusz",
        "subject_id": subject,
        "recording_id": recording_id,
        "source": {"path": str(src_edf), "sha256": source_hash, "bytes": src_edf.stat().st_size},
        "bids": {
            "root": _display_root(bids_root),
            "datatype": "eeg",
            "raw_path": f"sub-{subject}/ses-{session_label}/eeg/{stem}_eeg.edf",
            "channels_path": f"sub-{subject}/ses-{session_label}/eeg/{stem}_channels.tsv",
            "events_path": f"sub-{subject}/ses-{session_label}/eeg/{stem}_events.tsv",
            "sidecar_path": f"sub-{subject}/ses-{session_label}/eeg/{stem}_eeg.json",
            "electrodes_path": None,
            "coordsystem_path": None,
            "session_entity": f"ses-{session_label}",
        },
        "import": {
            "importer_id": "nedc_tusz_bids",
            "importer_commit": os.environ.get("IMPORTER_COMMIT") or "UNCOMMITTED",
            "converted_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "idempotency_key": hashlib.sha256(json.dumps(
                {"source": source_hash, "importer": sha256_file(importer_src), "outputs": output_hashes},
                sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        },
        "channel_map": cmap,
        "channels": {"count": header["ns"], "names": header["channels"]},
        "provenance": {"importer_source_sha256": sha256_file(importer_src), "outputs": output_hashes},
    }
    manifest_dir.mkdir(parents=True, exist_ok=True)
    key = f"{manifest['dataset_id']}__{manifest['subject_id']}__{recording_id}.json"
    (manifest_dir / key).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TUSZ 单记录 → BIDS（T-076 试点）")
    ap.add_argument("--tusz-root", required=True)
    ap.add_argument("--edf", required=True)
    ap.add_argument("--bids-root", default="data/bids")
    ap.add_argument("--manifest-dir", default="data/imports")
    args = ap.parse_args(argv)
    src = Path(args.edf).resolve()
    root = Path(args.tusz_root).resolve()
    try:
        manifest = build(src, Path(args.bids_root).resolve(), Path(args.manifest_dir).resolve(), root)
    except (OSError, ValueError) as exc:
        print(f"导入失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: manifest[k] for k in ("dataset_id", "subject_id", "recording_id")}, ensure_ascii=False))
    print(f"channel_map: {manifest['channel_map']['status']} "
          f"kept={manifest['channel_map']['n_channels_kept']}/{manifest['channel_map']['n_channels_in']} "
          f"missing={manifest['channel_map']['missing_target_channels']}")
    print(f"events: {manifest['bids']['events_path']}")
    print(f"idempotency_key: {manifest['import']['idempotency_key']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
