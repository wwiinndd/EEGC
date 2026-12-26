#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_registry.py — 由 O-1 清单生成 data/registry.yaml

输入：tools/inventory_datasets.py --hash 产出的 JSON（含逐记录 sha256 / 头信息 / 标签统计）
输出：data/registry.yaml（05 §3 的字段形状；一条记录一段）

本工具只做「清单 → 契约形状」的机械转换。**登记决策**（许可、族/K、是否可进主分析、
哪些记录排除）集中在下方的 CURATED 表里，逐项写明依据；改登记决策就改这里，再重跑。

纪律：
  - 没有 sha256 的清单直接拒绝（fingerprint.value 必须是 64 位 hex，05 §3.2 / §8）。
  - 不猜：拿不到的值写 null，并在 note 里写【未查证】；禁止用 0/"" 冒充。
  - 排除项不静默丢弃：写进 <out>.exclusions.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REGISTRY_HEADER = """# data/registry.yaml — 真实数据登记（唯一事实源）
#
# 生成：{generated_at}
# 输入：{inventory}
# 工具：tools/build_registry.py（登记决策见该文件 CURATED 表）
# 契约：docs/analagent/05-data-leakage.md §3（字段语义以 05 为准）
#
# 纪律（必须原样保留）：
#   1) null = 未核实占位，不是合法值；禁止用 0 / "" / false 冒充（05 §3.2.2 第 2 条）。
#   2) 同一 dataset_id 的七个能力字段必须逐字相同（L22③）。
#   3) split 为初次登记的显式赋值：全部 OldData、heldout=false。被试级 holdout 的
#      NewData 切片尚未设计，属实验设计变更（05 §3.4 第 2 条），批准前不得改。
#   4) bids / import / channel_map 尚未生成 ⇒ 本文件只能通过「结构」检查；
#      UNVERIFIED ≠ 可用，不得据 PASS 宣称可进主分析（05 §5.3 / 15a P3）。
#   5) license=UNVERIFIED 或任一能力字段为 null 的数据集，禁止进入任何 data_scope（05 §3.4）。
"""

# ---------------------------------------------------------------------------
# 登记决策（逐数据集；数值/依据必须能回到清单或一手材料）
# ---------------------------------------------------------------------------
CURATED: dict[str, dict] = {
    "ds-faced": {
        "annotation_scheme": "dataset_native",
        "license": "UNVERIFIED",  # Synapse 条款未查证（05 §3.6.2）；未核实必须写 UNVERIFIED
        "task_family": "eeg_decode",
        "n_classes": 9,
        "min_trials_per_class": 3,  # 28 trial = 8 类×3 + neutral 4（数据集论文，05 §3.6.1）
        "modality": "eeg",
        "montage": "10-20",
        "signals_in_prompt_allowed": False,
        "native_format": "bdf",
        "adapter_ref": None,
        "labels_source": "annotation",  # evt.bdf 的 BDF+ annotations
        "labels_trial_count": 28,
        "labels_window": None,
        "note_extra": "原始 .bdf（1000 Hz 或 250 Hz，逐人不同，见 sampling_rate_hz）；事件在 evt.bdf（BDF+ annotations）；FACED license【未查证】（05 §3.6.2），核实前不得进 data_scope",
    },
    "ds-bnci2014-002": {
        "annotation_scheme": "dataset_native",
        "license": "CC-BY-ND-4.0",  # MOABB/BNCI 官方页（见 notes/O-1 报告的证据表）
        "task_family": "eeg_decode",
        "n_classes": 2,
        "modality": "eeg",
        "montage": "10-20",
        "signals_in_prompt_allowed": False,
        "native_format": "other:preprocessed_npy",
        "adapter_ref": "PENDING-npy-epochs-adapter",  # 适配器尚未实现（05 §10.2 / L11）
        "labels_source": "adapter",
        "labels_window": None,
        "note_extra": "本机只有预处理 epoch（X.npy / labels.npy / meta.csv），无原始 .gdf；15 ch Laplacian（C3/Cz/C4 各 +4），512 Hz，5.0 s；labels 来自 labels.npy（right_hand/feet）",
    },
    "ds-bnci2014-004": {
        "annotation_scheme": "dataset_native",
        "license": "CC-BY-ND-4.0",  # 官方页明确（05 §3.6.2）
        "task_family": "eeg_decode",
        "n_classes": 2,
        "modality": "eeg",
        "montage": "10-20",
        "signals_in_prompt_allowed": False,
        "native_format": "other:preprocessed_npy",
        "adapter_ref": "PENDING-npy-epochs-adapter",
        "labels_source": "adapter",
        "labels_window": None,
        "note_extra": "本机只有预处理 epoch（X.npy / labels.npy / meta.csv），无原始 .gdf；3 ch（C3/Cz/C4），250 Hz；只登记官方有标签的 01T/02T/03T；04E/05E 见 exclusions（官方无标签）",
    },
    "ds-deap": {
        "annotation_scheme": "dataset_card",  # 自评 ratings（随数据集发布）；本副本未包含 ratings 文件
        "license": "LicenseRef-DEAP-EPFL-1.0",  # EPFL 版权声明：仅研究、非商用（2026-10-20 打开）
        "task_family": "eeg_decode",
        "n_classes": None,  # ratings 缺失 ⇒ valence/arousal 二值化口径未定
        "min_trials_per_class": None,
        "modality": "eeg",
        "montage": "10-20",
        "signals_in_prompt_allowed": False,
        "native_format": "bdf",
        "adapter_ref": None,
        "labels_source": "adapter",  # 需先解码 Status/trigger 通道并对齐 ratings
        "labels_trial_count": None,
        "labels_window": None,
        "note_extra": "目录名为 SEED，但实测为 DEAP（32 被试 / 48 导 / 512 Hz / UNIGE 2010，用户 2026-10-20 确认按 ds-deap 登记）；"
                      "BDF 含 32 EEG + 外周/触发（EXG/GSR/Erg/Resp/Plet/Temp/Status）；"
                      "本副本无 ratings 文件 ⇒ n_classes / min_trials_per_class 未核实（capability_unverified）",
    },
    "ds-tusz": {
        "annotation_scheme": "expert_scoring",
        "license": "LicenseRef-NEDC-TUH-EEG-v6.0",
        "task_family": "eeg_decode",
        "n_classes": 2,
        "min_trials_per_class": None,  # 实测逐被试最小 = 0（675 人里 413 人无发作窗）→ 不能声明 ≥2
        "modality": "eeg",
        "montage": "10-20",
        "signals_in_prompt_allowed": False,
        "native_format": "edf",
        "adapter_ref": None,
        "labels_source": "annotation",
        "labels_window": {
            "length_s": 30.0,
            "step_s": 30.0,
            "tmin": 0,
            "tmax": 30,
            "label_rule": "overlap_fraction",
            "guard_s": 30.0,
        },
        "note_extra": "TUSZ v2.0.3；逐 EDF 一条记录；窗 30 s/30 s、overlap≥0.5、guard 30 s；min_trials_per_class 实测逐患者最小=0 ⇒ null（capability_unverified，只能冒烟）；EDF 头日期多为去标识化占位（01-JAN），非真实采集日",
    },
}

# 本版撤回（不登记）：数据集身份已确认，但底层副本将被替换/重新下载。
# 重新下载后：把 dataset 放回清单 → 从本表删掉 → 重跑即可。
WITHDRAWN: dict[str, str] = {
    "ds-deap": "2026-10-20 用户决定：当前 SEED/ 副本（实为 DEAP）弃用，DEAP 将重新下载；新数据到位前不登记",
}


def q(value) -> str:
    """JSON 兼容的 YAML 标量（字符串双引号转义；bool/null/数字原样）。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value), ensure_ascii=False)


def flow(value) -> str:
    """单行 flow 风格（YAML 是 JSON 的超集，字符串已按 JSON 转义）。"""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {flow(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(flow(v) for v in value) + "]"
    return q(value)


def block_record(record: dict, indent: str = "  ") -> list[str]:
    """小数据集：块风格（人可读）。"""
    lines = [indent + "-"]
    pad = indent + "  "
    for key, value in record.items():
        if isinstance(value, (dict, list)):
            lines.append(pad + f"{key}: " + flow(value))
        else:
            lines.append(pad + f"{key}: {q(value)}")
    return lines


def record_for(ds_id: str, rec: dict, curated: dict, n_subjects: int, imports: dict | None = None) -> dict:
    raw_sr = rec.get("sampling_rate_hz")
    sr = max(raw_sr) if isinstance(raw_sr, list) else raw_sr
    common = {
        "dataset_id": ds_id,
        "subject_id": rec["subject_id"],
        "recording_id": rec["recording_id"],
        "date": rec.get("date"),
        "split": "OldData",
        "heldout": False,
        "channels": rec.get("channels"),
        "sampling_rate_hz": sr,
        "annotation_scheme": curated["annotation_scheme"],
        "license": curated["license"],
        "path": rec["path"],
        "fingerprint": {"algo": "sha256", "value": rec["sha256"]},
        "native_format": curated["native_format"],
        "adapter_ref": curated["adapter_ref"],
        "bids": None,
        "import": None,
        "channel_map": None,
        "labels": {
            "source": curated["labels_source"],
            "label_map_ref": f"label_maps/{ds_id}.yaml",
            "trial_count": rec.get("trial_count", curated.get("labels_trial_count")),
            "window": curated.get("labels_window"),
        },
        "electrodes": None,
        "task_family": curated["task_family"],
        "n_classes": curated["n_classes"],
        "min_trials_per_class": curated.get("min_trials_per_class"),
        "n_subjects": n_subjects,
        "modality": curated["modality"],
        "montage": curated["montage"],
        "signals_in_prompt_allowed": curated["signals_in_prompt_allowed"],
    }
    note = curated["note_extra"]
    if isinstance(raw_sr, list) and len(set(raw_sr)) > 1:
        note += "；逐通道采样率=" + json.dumps(raw_sr, ensure_ascii=False)
    if rec.get("note"):
        note = note + "；" + rec["note"]
    if rec.get("label_counts"):
        note += "；label_counts=" + json.dumps(rec["label_counts"], ensure_ascii=False)
    common["note"] = note
    key = (ds_id, rec["subject_id"], rec["recording_id"])
    if imports and key in imports:
        manifest = imports[key]
        common["bids"] = manifest.get("bids")
        common["import"] = manifest.get("import")
        common["channel_map"] = manifest.get("channel_map")
        if manifest.get("channels"):
            common["channels"] = manifest["channels"]
        common["note"] = note + "；BIDS 已导入（试点）；channel_map=" + str(
            (manifest.get("channel_map") or {}).get("status"))
    return common


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="由 O-1 清单生成 data/registry.yaml")
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="r5")
    ap.add_argument("--imports-dir", default="data/imports", help="BIDS 导出 manifest 目录（可选）")
    args = ap.parse_args(argv)

    inv = json.loads(Path(args.inventory).read_text(encoding="utf-8"))
    if not inv.get("hashed"):
        print("清单未做 sha256（--hash）；fingerprint 会全为 null。拒绝生成。", file=sys.stderr)
        return 2

    by_id = {ds["dataset_id"]: ds for ds in inv["datasets"]}
    order = ["ds-faced", "ds-bnci2014-002", "ds-bnci2014-004", "ds-deap", "ds-tusz"]
    missing = [ds for ds in order if ds not in by_id or ds not in CURATED]
    if missing:
        print(f"清单缺少数据集或有数据集无登记决策：{missing}", file=sys.stderr)
        return 2

    imports: dict[tuple[str, str, str], dict] = {}
    imports_dir = Path(args.imports_dir)
    if imports_dir.is_dir():
        for p in sorted(imports_dir.glob("*.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                print(f"跳过不可读 manifest：{p}", file=sys.stderr)
                continue
            imports[(m["dataset_id"], m["subject_id"], m["recording_id"])] = m

    out_lines = [REGISTRY_HEADER.format(generated_at=inv["generated_at"], inventory=args.inventory)]
    out_lines.append(f'registry_version: "{args.version}"')
    out_lines.append("time_boundary: null")
    out_lines.append("datasets:")

    exclusions: list[dict] = []
    counts: Counter = Counter()

    for ds_id in order:
        if ds_id in WITHDRAWN:
            out_lines.append(f"  # ── {ds_id} — 本版未登记：{WITHDRAWN[ds_id]}")
            continue
        ds = by_id[ds_id]
        curated = CURATED[ds_id]
        records = ds["records"]
        if not records:
            print(f"{ds_id}: 清单无记录", file=sys.stderr)
            return 2
        n_subjects = len({r["subject_id"] for r in records})
        if "min_trials_per_class" not in curated:
            curated["min_trials_per_class"] = min(min(r["label_counts"].values()) for r in records)
        out_lines.append(f"  # ── {ds_id} — {ds['display_name']}：{len(records)} 条记录 / {n_subjects} 被试")
        for rec in records:
            if not rec.get("sha256"):
                print(f"{ds_id}: {rec.get('path')} 缺 sha256", file=sys.stderr)
                return 2
            payload = record_for(ds_id, rec, curated, n_subjects, imports)
            if ds_id == "ds-tusz":
                out_lines.append("  - " + flow(payload))
            else:
                out_lines.extend(block_record(payload))
            counts[ds_id] += 1
        for exc in ds.get("excluded", []):
            exclusions.append({"dataset_id": ds_id, **exc})
        for fail in ds.get("failures", []):
            exclusions.append({"dataset_id": ds_id, **fail})

    Path(args.out).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    excl_path = Path(str(args.out) + ".exclusions.json")
    excl_path.write_text(json.dumps(exclusions, ensure_ascii=False, indent=1), encoding="utf-8")
    for ds_id in order:
        print(f"{ds_id:18s} records={counts[ds_id]}")
    print(f"imports merged: {len(imports)}")
    print(f"→ {args.out}（exclusions → {excl_path}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
