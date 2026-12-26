#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""candidate_space.py — 任务级候选空间（task-scoped F space）的加载、校验与哈希。

依据：`docs/analagent/26-task-design.md` §4。

两种空间
--------
1. **cartesian（全局空间）**：`spaces/global.yaml`，`enumerate: cartesian`，由
   bands × feature_families × classifiers 枚举出全部 plan；哈希沿用 2026-11-04 的口径
   `sha256_json({bands, feature_families, classifiers, n_plans})`，所以 `e1fc0090…` 不变，
   T1/T2 的既有 run 仍可校验。
2. **explicit（任务空间）**：`spaces/<space_id>.yaml`，逐条列 plans；哈希含 plans 列表，
   因此“同 bands/families 但不同 plan 集合”不会撞哈希。

校验（违反即报错）
------------------
- schema 必须是 `candidate_space/v1`；`space_id` 非空、文件名与之一致（建议）；
- 每个 plan 的 band 必须在空间 bands 里；family/classifier 在空间声明里；
- `band=raw` 只允许配 `bandpower5`（该族自己按 5 个频带做带通）；
- 非 raw 的 band 必须配 `bandpower` / `covariance` / `csp`；
- explicit 空间的 plan id 必须等于 `p{idx:02d}`（与选择/执行器的 plan_id 对齐）。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPACES_DIR = ROOT / "spaces"
GLOBAL_PATH = SPACES_DIR / "global.yaml"

# 与 primitives 的全局枚举一致的默认空间（仅为向后兼容；真实值从 global.yaml 读）
CARTESIAN_FAMILIES = ("bandpower", "covariance", "csp")
EXPLICIT_FAMILIES = ("bandpower", "bandpower5", "covariance", "csp")
CLASSIFIERS = ("lda", "logreg")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())


def _bands_dict(raw: dict) -> dict:
    out = {}
    for name, range_hz in (raw or {}).items():
        if range_hz is None:
            out[name] = None
        else:
            if not (isinstance(range_hz, (list, tuple)) and len(range_hz) == 2):
                raise ValueError(f"band {name!r} 必须是 [lo, hi] 或 null")
            lo, hi = float(range_hz[0]), float(range_hz[1])
            if not lo < hi:
                raise ValueError(f"band {name!r} 的 lo<hi 不成立：{range_hz}")
            out[name] = [lo, hi]
    return out


def load_space(path: str | Path) -> dict:
    path = Path(path)
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if doc.get("schema") != "candidate_space/v1":
        raise ValueError(f"{path}: schema 必须是 candidate_space/v1")
    space_id = str(doc.get("space_id") or "").strip()
    if not space_id:
        raise ValueError(f"{path}: 缺 space_id")
    bands = _bands_dict(doc.get("bands") or {})
    if not bands:
        raise ValueError(f"{path}: bands 为空")
    families = list(doc.get("feature_families") or [])
    classifiers = list(doc.get("classifiers") or [])
    if not families or not classifiers:
        raise ValueError(f"{path}: feature_families / classifiers 不能为空")
    mode = doc.get("enumerate") or ("cartesian" if not doc.get("plans") else "explicit")

    if mode == "cartesian":
        families = list(CARTESIAN_FAMILIES) if set(families) == set(CARTESIAN_FAMILIES) else families
        if doc.get("plans"):
            plans = [{"id": f"p{i:02d}", **p} for i, p in enumerate(doc["plans"])]
        else:
            combos = [(b, f, c) for b in bands for f in families for c in classifiers]
            plans = [{"id": f"p{i:02d}", "band": b, "family": fam, "classifier": c}
                     for i, (b, fam, c) in enumerate(combos)]
        # 全局口径的哈希：只含 bands/families/classifiers/n_plans（与 2026-11-04 一致）
        space_hash = sha256_json({
            "bands": bands,
            "feature_families": list(families),
            "classifiers": list(classifiers),
            "n_plans": len(plans),
        })
    else:
        plans_raw = doc.get("plans") or []
        if not plans_raw:
            raise ValueError(f"{path}: explicit 空间必须列 plans")
        plans = []
        for i, p in enumerate(plans_raw):
            if not isinstance(p, dict):
                raise ValueError(f"{path}: plans[{i}] 必须是对象")
            band, family, clf = p.get("band"), p.get("family"), p.get("classifier")
            if band not in bands:
                raise ValueError(f"{path}: plans[{i}].band {band!r} 不在 bands 里")
            if family not in families:
                raise ValueError(f"{path}: plans[{i}].family {family!r} 不在 feature_families 里")
            if clf not in classifiers:
                raise ValueError(f"{path}: plans[{i}].classifier {clf!r} 不在 classifiers 里")
            if family not in EXPLICIT_FAMILIES:
                raise ValueError(f"{path}: 未知 family {family!r}")
            if family == "bandpower5" and band != "raw":
                raise ValueError(f"{path}: bandpower5 必须配 band=raw（它自己按 5 频带做带通），实际 {band!r}")
            if family != "bandpower5" and band == "raw":
                raise ValueError(f"{path}: band=raw 只允许配 bandpower5，实际 {family!r}")
            pid = p.get("id", f"p{i:02d}")
            if pid != f"p{i:02d}":
                raise ValueError(f"{path}: plans[{i}].id 必须是 {f'p{i:02d}'}，实际 {pid!r}")
            plans.append({"id": pid, "band": band, "family": family, "classifier": clf})
        space_hash = sha256_json({
            "space_id": space_id,
            "bands": bands,
            "feature_families": list(families),
            "classifiers": list(classifiers),
            "plans": plans,
            "n_plans": len(plans),
        })

    return {
        "schema": "candidate_space/v1",
        "space_id": space_id,
        "mode": mode,
        "bands": bands,
        "feature_families": list(families),
        "classifiers": list(classifiers),
        "plans": plans,
        "n_plans": len(plans),
        "hash": space_hash,
        "path": str(path),
        "task_id": doc.get("task_id"),
        "derived_from": doc.get("derived_from"),
        "hypotheses": list(doc.get("hypotheses") or []),
    }


def global_space() -> dict:
    if not GLOBAL_PATH.is_file():
        raise FileNotFoundError(f"缺全局空间文件：{GLOBAL_PATH}")
    return load_space(GLOBAL_PATH)


def plans_tuples(space: dict) -> list[tuple[str, str, str]]:
    return [(p["band"], p["family"], p["classifier"]) for p in space["plans"]]


def report_dict(space: dict) -> dict:
    """写进 selection_report / decode_plan 的 candidate_space 段。"""
    return {
        "space_id": space["space_id"],
        "bands": space["bands"],
        "feature_families": space["feature_families"],
        "classifiers": space["classifiers"],
        "n_plans": space["n_plans"],
        "hash": space["hash"],
    }
