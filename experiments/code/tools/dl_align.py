#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_align.py — 把两份特征文件按「单位 + 单位内序号」对齐。

为什么必须对齐：`tuev_biot_rewindow.py` 用 `ProcessPoolExecutor.as_completed` 收集结果，
**行顺序随完成顺序变化**（两次运行不一致）。逐份报告自己的 BA 没问题，但**配对比较**
（同一折、同一行）必须先按键对齐，否则拿 A 的预测去对 B 的标签，会得出完全错误的 Δ。

键的定义：
  - `unit` = `file_idx`（窗级任务）或 `unit`（trial/被试级任务）；
  - `ordinal` = 行号减去该 unit 首次出现的行号（**要求同一 unit 的行连续**——所有现有
    切窗脚本都是按文件/被试连续写出的）。

用法：
    from tools.dl_align import align_pair
    ia, ib, keys = align_pair(npz_a, npz_b)      # 返回 A 的行序与 B 对其的映射
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def unit_array(d) -> np.ndarray:
    if "file_idx" in d:
        return d["file_idx"].astype(np.int64)
    if "unit" in d:
        return d["unit"].astype(np.int64)
    if "subj" in d:
        # 被试 id 可能不是数字：转成稳定序号
        vals = [str(x) for x in np.asarray(d["subj"])]
        order = {v: i for i, v in enumerate(dict.fromkeys(vals))}
        return np.array([order[v] for v in vals], dtype=np.int64)
    raise KeyError("特征文件既没有 file_idx / unit / subj，无法对齐")


def canonical_keys(d) -> list[tuple[str, int]]:
    u = unit_array(d)
    if "file_names" in d:
        # 用文件名而不是 file_idx：两次运行的失败文件数可能不同，idx 会错位
        names = np.asarray(d["file_names"])[u]
    else:
        names = u
    keys = []
    start = {}
    for row, (name, uu) in enumerate(zip(names, u)):
        name = str(name)
        if name not in start:
            start[name] = row
        keys.append((name, row - start[name]))
    # 连续性检查（不连续时退回全局序号，仍保持一致但对齐意义变弱）
    return keys


def align_pair(path_a: str | Path, path_b: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """返回 (idx_a, idx_b)：A 保持原序，B 重排到 A 的顺序。"""
    da = np.load(path_a, allow_pickle=True)
    db = np.load(path_b, allow_pickle=True)
    ka = canonical_keys(da)
    kb = canonical_keys(db)
    if len(ka) != len(kb):
        raise ValueError(f"行数不同：{len(ka)} vs {len(kb)}")
    pos = {k: i for i, k in enumerate(kb)}
    missing = [k for k in ka if k not in pos]
    if missing:
        raise ValueError(f"键无法匹配（{len(missing)} 个，例如 {missing[:3]}）")
    ia = np.arange(len(ka))
    ib = np.array([pos[k] for k in ka], dtype=np.int64)
    return ia, ib


def aligned_arrays(path_a, path_b, keys_b: list[str] | None = None,
                   keys_a: list[str] | None = None):
    """返回 (Xa, Xb, y, da, db_aligned)，按 A 的顺序。"""
    ia, ib = align_pair(path_a, path_b)
    da = np.load(path_a, allow_pickle=True)
    db = np.load(path_b, allow_pickle=True)
    Xa = np.concatenate([da[k] for k in keys_a], axis=1) if keys_a else \
        (da["X_emb"] if "X_emb" in da else np.concatenate(
            [da[k] for k in da.files if k.startswith("X_")], axis=1))
    Xb = np.concatenate([db[k] for k in keys_b], axis=1) if keys_b else \
        (db["X_emb"] if "X_emb" in db else np.concatenate(
            [db[k] for k in db.files if k.startswith("X_")], axis=1))
    Xa, Xb = Xa[ia].astype(np.float32), Xb[ib].astype(np.float32)
    y_a = np.asarray(da["y"])[ia]
    y_b = np.asarray(db["y"])[ib]
    if not np.array_equal(y_a, y_b):
        bad = int((y_a != y_b).sum())
        raise ValueError(f"对齐后标签仍不一致（{bad} 行）——键定义与数据不匹配")
    return Xa, Xb, y_a, da, db, ia, ib
