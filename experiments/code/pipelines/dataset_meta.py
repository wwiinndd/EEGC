#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dataset_meta.py — 数据集级口径（采样率 / 标签空间 / 通道假设）的单一入口。

来源：`data/dataset_task_map.yaml`（小文件，避免每次解析 13 MB 的 registry）。
规则：
  - 采样率、标签顺序必须显式可查；缺字段就报错，**不回退到 250 Hz**；
  - 命令行 `--sfreq` / `--labels` 可以覆盖，但 override 来源会记录在产物里；
  - T2 的 15 导没有原始通道名，`channels.assumed_indices` 只是显式假设，不是事实。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "data" / "dataset_task_map.yaml"


@lru_cache(maxsize=4)
def _datasets(map_path: str) -> dict[str, dict]:
    doc = yaml.safe_load(Path(map_path).read_text(encoding="utf-8"))
    if doc.get("schema") != "dataset_task_map/v1":
        raise SystemExit(f"dataset_task_map schema 错误：{map_path}")
    return {d["id"]: d for d in doc.get("datasets", []) if d.get("id")}


def manifest_dataset_id(manifest_path: Path | str) -> str:
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    did = m.get("dataset_id")
    if not did:
        raise SystemExit(f"manifest 缺 dataset_id：{manifest_path}")
    return str(did)


def dataset_entry(manifest_path: Path | str, map_path: Path | str = DEFAULT_MAP) -> dict:
    did = manifest_dataset_id(manifest_path)
    entry = _datasets(str(map_path)).get(did)
    if entry is None:
        raise SystemExit(f"dataset_task_map 中没有数据集 {did}")
    return entry


def resolve_sfreq(
    manifest_path: Path | str,
    override: float | None = None,
    map_path: Path | str = DEFAULT_MAP,
) -> tuple[float, str]:
    """返回 (采样率, 来源)。缺采样率且无 override 时报错，不猜默认值。"""
    if override is not None:
        if float(override) <= 0:
            raise SystemExit(f"--sfreq 必须为正数，实际 {override}")
        return float(override), "cli"
    entry = dataset_entry(manifest_path, map_path)
    sr = entry.get("sampling_rate_hz")
    if sr is None:
        raise SystemExit(
            f"{entry['id']} 在 dataset_task_map 中没有 sampling_rate_hz；"
            "请补该字段或显式传 --sfreq"
        )
    return float(sr), f"dataset_task_map:{entry['id']}"


def resolve_label_space(
    manifest_path: Path | str,
    override: str | list[str] | None = None,
    map_path: Path | str = DEFAULT_MAP,
) -> tuple[list[str], str]:
    """返回 (标签顺序, 来源)。顺序即整数编码顺序（labels[0] -> 0）。"""
    if override:
        labels = [x.strip() for x in override.split(",") if x.strip()] if isinstance(override, str) else list(override)
        if not labels:
            raise SystemExit("--labels 为空")
        return labels, "cli"
    entry = dataset_entry(manifest_path, map_path)
    labels = entry.get("label_space")
    if not labels:
        raise SystemExit(
            f"{entry['id']} 在 dataset_task_map 中没有 label_space；"
            "请补该字段或显式传 --labels"
        )
    return [str(x) for x in labels], f"dataset_task_map:{entry['id']}"


def resolve_channel_layout(
    manifest_path: Path | str,
    map_path: Path | str = DEFAULT_MAP,
) -> dict:
    entry = dataset_entry(manifest_path, map_path)
    return dict(entry.get("channels") or {})


def parse_delta_channels(raw: str | None, n_channels: int) -> tuple[int, int]:
    """解析 delta = P(第一个) - P(第二个) 的两个通道索引。

    3 通道 T1 的默认轴是 (2, 0)（C4 - C3）；其他通道数必须显式给，
    防止 T2 的 15 导误用 3 通道默认轴。
    """
    if raw:
        parts = [x.strip() for x in raw.split(",") if x.strip()]
        if len(parts) != 2:
            raise SystemExit(f"--delta-channels 需要两个索引，实际 {raw!r}")
        a, b = (int(x) for x in parts)
    else:
        if n_channels != 3:
            raise SystemExit(
                f"{n_channels} 通道数据必须显式给 --delta-channels（例如 T2: 5,7）；"
                "v0 的默认轴只对 3 通道 T1 成立"
            )
        a, b = 2, 0
    for idx in (a, b):
        if not 0 <= idx < n_channels:
            raise SystemExit(f"通道索引 {idx} 超出范围 [0,{n_channels - 1}]")
    if a == b:
        raise SystemExit("--delta-channels 的两个索引不能相同")
    return a, b
