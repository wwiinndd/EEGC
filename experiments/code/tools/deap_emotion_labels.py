#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deap_emotion_labels.py — EXP-060 冻结的标签策略与聚合（纯标准库）。

口径冻结在 `experiments/EXP-060-deap-valence-loso/items/frozen_method.json`；
本模块是它的可执行定义，改动必须同时改 hash 与预注册（见 34 §6）。

两种标签：
  gt5            rating > 5 → 1，rating < 5 → 0，rating == 5 → 排除（None）
  subject_median 以该被试 40 个 rating 的中位数为阈值：> → 1，< → 0，== → 排除

注意（预注册 §4.2）：subject_median 用到了目标被试自己的评分分布来定义标签，
因此该臂**不是严格 zero-shot**，只能作次要端点。
"""

from __future__ import annotations

import statistics
from typing import Iterable


def labels_from_gt5(ratings: Iterable[float]) -> list[int | None]:
    out: list[int | None] = []
    for r in ratings:
        if r > 5.0:
            out.append(1)
        elif r < 5.0:
            out.append(0)
        else:
            out.append(None)
    return out


def labels_from_subject_median(ratings: Iterable[float]) -> list[int | None]:
    values = list(ratings)
    med = statistics.median(values)
    out: list[int | None] = []
    for r in values:
        if r > med:
            out.append(1)
        elif r < med:
            out.append(0)
        else:
            out.append(None)
    return out


LABELERS = {
    "gt5": labels_from_gt5,
    "subject_median": labels_from_subject_median,
}


def balanced_accuracy(y_true: list[int], y_pred: list[int], classes: tuple[int, ...] = (0, 1)) -> float | None:
    """宏平均逐类 recall；任一类的 support 为 0 时返回 None（不静默改类集合）。"""
    recalls = []
    for c in classes:
        support = sum(1 for y in y_true if y == c)
        if support == 0:
            return None
        correct = sum(1 for y, p in zip(y_true, y_pred) if y == c and p == c)
        recalls.append(correct / support)
    return sum(recalls) / len(recalls)


def pooled_ba(rows: list[dict]) -> float | None:
    """rows: {y_true, y_pred, decided}；ITT：未判定记错（与 27 §3 一致）。"""
    if not rows:
        return None
    y_true = [int(r["y_true"]) for r in rows]
    y_pred = [int(r["y_pred"]) if r.get("decided") else -1 for r in rows]
    return balanced_accuracy(y_true, y_pred)


def class_recall(rows: list[dict], cls: int) -> float | None:
    support = sum(1 for r in rows if int(r["y_true"]) == cls)
    if support == 0:
        return None
    correct = sum(1 for r in rows if int(r["y_true"]) == cls and r.get("decided") and int(r["y_pred"]) == cls)
    return correct / support


def cohen_kappa(rows: list[dict], classes: tuple[int, ...] = (0, 1)) -> float | None:
    n = len(rows)
    if n == 0:
        return None
    obs = sum(1 for r in rows if r.get("decided") and int(r["y_true"]) == int(r["y_pred"])) / n
    pe = 0.0
    for c in classes:
        py = sum(1 for r in rows if int(r["y_true"]) == c) / n
        pp = sum(1 for r in rows if r.get("decided") and int(r["y_pred"]) == c) / n
        pe += py * pp
    if pe == 1.0:
        return None
    return (obs - pe) / (1.0 - pe)
