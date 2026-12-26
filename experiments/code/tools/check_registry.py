#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_registry.py — registry 能力声明 / 可行性门 / signals 互斥 / time_boundary

依据
----
- `docs/analagent/05-data-leakage.md` §3.1 / §3.2 / §3.2.1 / §3.2.2 / §3.4.5 / §5（`L22`–`L27`）
- `docs/analagent/00-scope.md` §3.3（任务族 + `n_classes`；旧三值映射）
- `docs/analagent/15a-protocol-spec.md` §5.2 `P3`（`raw_signals_in_prompt`）
- `docs/analagent/12a-metrics-impl-spec.md` §6.4（`feasible_main_analysis=false`）
- `docs/analagent/02-core-contract.md` §6.1 / §6.2（goal ↔ report ↔ registry 的跨文件校验）

检查什么（与 05 的检查编号一一对应）
------------------------------------
| 本工具 | 权威检查 | 内容 |
|---|---|---|
| 结构/字段/同质 | `L22` | 七个能力字段齐备、类型/取值合法；同一 `dataset_id` 的记录逐字相同 |
| `n_classes` | `L23`① | `n_classes == label_map.classes[]` 长度（能解析到 label_map 时） |
| 可行性门 | `L24`①② | `min_trials_per_class ≥ 2`；`n_shot ≤ m−1`；声明值 ≤ 实测值（`--observed-min-trials`） |
| 被试数 | `L25`① | `n_subjects` 为非负整数 ≥3（**去重计数**由 `make leakcheck` 用全量记录核，本工具只查声明形状） |
| signals 互斥 | `L26`② / `P3` | `signals_in_prompt_allowed: true` 的数据集**禁止**进三臂主比较（`raw_signals_in_prompt`） |
| `time_boundary` | `L27`① | 键必须存在；`null`（deferred）或 `YYYY-MM`（enforced） |
| goal 镜像 | `L22`⑥ / `L23`② | `goal.task_type == dataset.task_family`、`goal.n_classes == dataset.n_classes` |

三种模式（严格度递增）
----------------------
1. **默认（结构）**：字段在不在 / 类型对不对 / 同不同质。`null` = 未核实报 **UNVERIFIED**
   （不是 PASS）；示例 registry 的结论是 `UNVERIFIED`，**不得**读作"已核对"。
2. `--main-analysis`：所选数据集必须**可进主分析**——能力齐备、`license` 已核实、
   `path` / `fingerprint` / `bids` / `import` / `channel_map` / `channels` / `sampling_rate_hz` / `date`
   齐备、`min_trials_per_class ≥ 2`、非 `smoke`；且 **(b) 类断言必须给出实测证据**
   （`--observed-min-trials` / `--observed-n-subjects`），缺证据 ⇒ 判 `UNVERIFIED` 并 **exit 1**
   （`feasible_main_analysis=false`，同 12a §6.4）。**禁止**把"没核对"当"通过"。
3. `--three-arm`（**隐含** `--main-analysis`）：额外要求 `signals_in_prompt_allowed == false`
   （15a `P3`；05 `L26`），失败码 `raw_signals_in_prompt`。

三态结论（`05 §5.3` 的分类见 `--classification`）
--------------------------------------------------
| 结论 | 条件 | 退出码 |
|---|---|---|
| `PASS` | 无 error，且无 unverified | `0` |
| `UNVERIFIED` | 无 error，但存在 unverified（(b) 类缺实测证据 / (c) 类是申报值） | **`1`**（所有模式——未核实 ≠ 通过） |
| `FAIL` | 存在 error | `1` |
输入/用法错误固定 `2`。

**关键纪律（captain，2026-10-17）**：**宁可报"未核实/不可判定"，也不得报"通过"**。
一个假 pass 比一个报错危险得多——报错会让人去查，假 pass 会让人放心。

用法
----
    uv run python tools/check_registry.py data/registry.yaml
    uv run python tools/check_registry.py data/registry.yaml --main-analysis
    uv run python tools/check_registry.py data/registry.yaml --three-arm --n-shot 3 \
        --goal goals/eeg-goal-0001.yaml
    uv run python tools/check_registry.py data/registry.yaml --datasets ds-seed,ds-faced \
        --observed-min-trials /tmp/observed.json
    uv run python tools/check_registry.py --self-test        # 内嵌用例，不需要外部文件

实测证据输入（不在契约内，只作本工具输入）
------------------------------------------
    # L24①：逐 (被试[,记录],类) 的可用 trial 最小值
    --observed-min-trials '{"ds-seed": 15, "ds-faced": 3}'
    # 或 {"ds-seed": {"min_trials_per_class": 15}}

    # L25①：实际被试数（数据侧统计；registry 只有模板记录时必需）
    --observed-n-subjects '{"ds-seed": 15, "ds-faced": 123}'

    # L27④：上一版 registry（用于判定 time_boundary 变化是否升版）
    --previous-registry /tmp/registry.before.yaml
    # L27④：README §4 登记表（默认 docs/analagent/README.md）
    --readme docs/analagent/README.md

`--classification` 打印 `L22`–`L27` 每个子断言的**可实现性分类**（a=registry 可判 /
b=需实测证据 / c=申报值 / a-run=需 run 产物），并与 `05 §5.3` 的表逐行对应。

设计纪律
--------
- **不猜值**：`null` 永远不等于 0 / false / ""（05 §3.2.2 第 2 条）。
- **不静默降级**：每个失败都有稳定 code；`--json` 输出同一组 finding（INV-015 精神）。
- **不改契约**：本工具只消费 registry / goal 文件，不写任何产物。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_README = Path(__file__).resolve().parents[1] / "docs" / "analagent" / "README.md"

# ---------------------------------------------------------------------------
# 常量（与 05 §3.2.1 / §3.1 逐字对应）
# ---------------------------------------------------------------------------
TASK_FAMILIES = ("eeg_decode", "ieeg_decode", "smoke")
SPLITS = ("OldData", "NewData")
LABEL_SOURCES = ("events_tsv", "annotation", "adapter")

CAPABILITY_FIELDS = (
    "task_family",
    "n_classes",
    "min_trials_per_class",
    "n_subjects",
    "modality",
    "montage",
    "signals_in_prompt_allowed",
)

MAIN_ANALYSIS_REQUIRED = (
    "date",
    "channels",
    "sampling_rate_hz",
    "path",
    "fingerprint",
    "bids",
    "import",
    "channel_map",
)

MODALITY_RE = re.compile(r"^(?:eeg|ieeg|other:[A-Za-z0-9_.+-]+)$")
MONTAGE_RE = re.compile(r"^(?:10-20|10-10|clinical_grid|synthetic|other:[A-Za-z0-9_.+-]+)$")
RECORDING_RE = re.compile(r"^[0-9a-zA-Z+]+$")          # BIDS label 口径（05 §3.2）
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_BOUNDARY_RE = re.compile(r"^\d{4}-\d{2}$")
LICENSE_UNVERIFIED = "UNVERIFIED"

ERROR = "error"
WARNING = "warning"

# 三态结论：这些 code 表示「未核实/不可判定」，**不是**通过（05 §5.3；t16）
UNVERIFIED_CODES = {
    "date_unverified",
    "path_unverified",
    "fingerprint_unverified",
    "import_unverified",
    "channel_map_unverified",
    "channels_unverified",
    "sampling_rate_unverified",
    "bids_unverified",
    "label_map_unverified",
    "license_unverified",
    "native_format_unverified",
    "capability_unverified",
    "observed_missing",
    "observation_missing",
    "subject_count_unverified",
    "time_boundary_change_unverified",
    "time_boundary_registration_unverified",
    "time_boundary_value_unverified",
}

# L22–L27 每个子断言的「可实现性分类」（机器可读；`--classification` 打印；
# 与 05 §5.3 的表逐行对应；自测保证 6 条检查的每个子断言都出现且类别合法）
# 类别：a = 仅凭 registry/随仓附文件可机械判定；a-run = 可判定但需 run 产物（report/meta/splits）；
#       b = 需数据实测（缺实测证据 ⇒ 未核实，不得进主分析）；c = 本质上只是申报（必须显式可见）
CLASSIFICATION: list[tuple[str, str, str, str, str]] = [
    # (id, 断言, 类别, 由谁判, check_registry 的处理)
    ("L22①", "七个能力字段全部出现且非 null", "a", "check_registry", "structure=UNVERIFIED；main=ERROR"),
    ("L22②", "七字段类型/取值合法（族/K≥2/m≥2/n≥3/模态/montage/signals bool）", "a", "check_registry", "ERROR"),
    ("L22③", "同 dataset_id 的全部记录七字段逐字相同", "a", "check_registry", "ERROR"),
    ("L22④", "族↔模态↔bids.datatype 声明自洽", "a", "check_registry", "ERROR（BIDS 实体存在性另见 L12=b）"),
    ("L22⑤", "montage 非空白 + channel_map.ref 非空", "a", "check_registry", "ERROR（map 文件存在性=b）"),
    ("L22⑥", "data_scope 内每个数据集的 task_family == goal.task_type", "a", "check_registry", "ERROR（需 --goal）"),
    ("L23①", "n_classes == label_maps/<ds>.yaml 的 classes[] 长度", "a", "check_registry", "附文件在库时 ERROR；缺文件=UNVERIFIED（main=ERROR）"),
    ("L23②", "goal.n_classes == registry.n_classes == data_scope 内全部数据集", "a", "check_registry", "ERROR（registry↔goal）；report 侧=a-run"),
    ("L23③", "meta.evaluation.chance_level == 1/K（容差 1e-12）", "a-run", "make verify", "不在本工具；report/meta 侧"),
    ("L23④", "K≥3 ⇒ report.metrics[] 含 balanced_accuracy + macro_f1", "a-run", "make verify", "不在本工具；report 侧"),
    ("L23⑤", "K≥3 ⇒ classes_in_macro == K", "a-run", "make verify", "不在本工具；analysis 侧"),
    ("L24①", "声明 min_trials_per_class ≤ 实测逐(被试,类)最小值", "b", "check_registry", "需 --observed-min-trials；缺=UNVERIFIED（main=ERROR）"),
    ("L24②", "n_shot ≤ min_trials_per_class − 1", "a", "check_registry", "ERROR（需 --n-shot）"),
    ("L24③", "每个测试被试的每一类 ≥1 个可用 trial", "b", "make report", "不在本工具；需实测类计数"),
    ("L24④", "K × n_shot 的示范供给计入 token_budget 且 ≤ 单次上限", "a-run", "make verify", "不在本工具；run 侧"),
    ("L25①", "n_subjects == registry 去重 subject_id 数（完整注册）或实测被试数", "a/b", "check_registry", "去重=ERROR；模板+无 --observed-n-subjects=UNVERIFIED（main=ERROR）"),
    ("L25②", "n_folds ≤ n_subjects，每个外层折测试被试≥1，holdout 两侧≥1", "a-run", "make report", "不在本工具；splits 侧"),
    ("L25③", "report.metrics[].n_subjects（主指标行）== data_scope 被试并集", "a-run", "make report", "不在本工具；report 侧"),
    ("L25④", "n_subjects < 20 ⇒ claims 禁止显著性/无差异断言，claim_level=directional", "a-run", "make report", "不在本工具；report 侧"),
    ("L26①", "signals_in_prompt_allowed 必须显式 bool", "a", "check_registry", "ERROR"),
    ("L26②", "signals=true ⇒ 该 run 禁三臂主比较（condition 含 raw_signal / decision_rule_source=none）", "a-run", "make verify", "不在本工具；run 侧"),
    ("L26③", "signals=true ⇒ raw_signal token 供给记进 externalized_refs[]", "c", "make verify", "申报值；**必须**以 waiver 形式可见，不得当作已核"),
    ("L26④", "违反 L26①–③ ⇒ raw_signals_in_prompt，run 失败", "a/a-run", "合并", "本工具覆盖 ①；②③ 在 run 侧"),
    ("L27①", "time_boundary 键存在，且为 null 或 YYYY-MM", "a", "check_registry", "ERROR"),
    ("L27②", "null ⇒ 日期侧判定停用；split 必须显式给出（禁由 date 推）", "a/c", "check_registry", "split 显式=ERROR；「实现里无 date 推导」=c（代码审查）"),
    ("L27③", "非 null ⇒ §2.3 的 note 规则生效（date 与 split 时间侧矛盾必须 note）", "a", "check_registry", "ERROR `date_split_contradiction`（矛盾且 note 空）"),
    ("L27④", "null↔值变化 ⇒ 升 registry_version + README §4 登记", "a/b", "check_registry", "需 --previous-registry + --readme；缺前版=UNVERIFIED；未登记=ERROR"),
    ("L27⑤", "run 的 data_fingerprint.registry_version 与所用 time_boundary 版本一致", "a-run", "make verify", "不在本工具；run 侧"),
]


class InputError(Exception):
    """输入 / 用法错误（→ 退出码 2）。"""


@dataclass(frozen=True)
class Finding:
    level: str
    code: str
    message: str
    check: str = ""          # L22 / L23 / L24 / L26 / L27 / P3 ...
    dataset_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"level": self.level, "code": self.code, "message": self.message}
        if self.check:
            out["check"] = self.check
        if self.dataset_id:
            out["dataset_id"] = self.dataset_id
        return out


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _short(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# 校验核心（纯函数，便于 self-test 与单测）
# ---------------------------------------------------------------------------
def validate(
    registry: Any,
    *,
    mode: str = "structural",
    selected: set[str] | None = None,
    n_shot: int | None = None,
    observed: dict[str, int] | None = None,
    observed_subjects: dict[str, int] | None = None,
    previous: dict[str, Any] | None = None,
    readme_text: str | None = None,
    goal: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> list[Finding]:
    """校验一个已解析的 registry；返回 findings（不改输入）。"""
    findings: list[Finding] = []

    def add(level: str, code: str, message: str, check: str = "", dataset_id: str = "") -> None:
        findings.append(Finding(level, code, message, check, dataset_id))

    if not isinstance(registry, dict):
        raise InputError("registry 顶层必须是 mapping（YAML object）")
    if previous is not None and not isinstance(previous, dict):
        raise InputError("--previous-registry 顶层必须是 mapping")

    # ---- 顶层字段（05 §3.1；L27） -----------------------------------------
    version = registry.get("registry_version")
    if not isinstance(version, str) or not version.strip():
        add(ERROR, "registry_version_invalid", f"registry_version 必须是非空字符串，实际 {_short(version)}", "§3.1")
    if "time_boundary" not in registry:
        add(ERROR, "time_boundary_missing", "顶层键 time_boundary 必须存在（null = 暂缓；YYYY-MM = 启用）", "L27①")
    else:
        tb = registry.get("time_boundary")
        if tb is not None and (not isinstance(tb, str) or not TIME_BOUNDARY_RE.match(tb)):
            add(ERROR, "time_boundary_invalid",
                f"time_boundary 必须是 null 或 YYYY-MM，实际 {_short(tb)}", "L27①")

    # ---- L27④：null ↔ 值变化必须升 registry_version 并 README §4 登记 ------
    tb_value = registry.get("time_boundary") if "time_boundary" in registry else None
    if tb_value is not None:
        if previous is None:
            add(WARNING, "time_boundary_change_unverified",
                "time_boundary 已启用，但未给 --previous-registry：无法核对是否升版（L27④）", "L27④")
        else:
            prev_tb = previous.get("time_boundary")
            prev_version = previous.get("registry_version")
            if prev_tb != tb_value and prev_version == version:
                add(ERROR, "time_boundary_version_not_bumped",
                    f"time_boundary 由 {prev_tb!r} 改为 {tb_value!r}，但 registry_version 仍为 {version!r}"
                    "（L27④：变化必须升版；旧/新 run 禁止混算）", "L27④")
        if readme_text is None:
            add(WARNING, "time_boundary_registration_unverified",
                "time_boundary 已启用，但未给 --readme：无法核对 README §4 登记（L27④）", "L27④")
        elif isinstance(version, str):
            registered = [
                line for line in readme_text.splitlines()
                if version in line and ("time_boundary" in line or "registry_version" in line)
            ]
            if not registered:
                add(ERROR, "time_boundary_version_not_registered",
                    f"time_boundary={tb_value!r} 已启用，但 README §4 没有同时含 {version!r} 与 "
                    "'time_boundary' 的登记行（L27④ / V-V）", "L27④")
        else:
            add(WARNING, "time_boundary_registration_unverified",
                "registry_version 不是字符串，无法核对 README §4 登记", "L27④")

    datasets = registry.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise InputError("datasets 必须是至少 1 条的数组（05 §3.1）")

    records: list[dict[str, Any]] = []
    for index, record in enumerate(datasets):
        if not isinstance(record, dict):
            raise InputError(f"datasets[{index}] 必须是 mapping")
        records.append(record)

    # ---- 记录选择 ----------------------------------------------------------
    all_ids = {r.get("dataset_id") for r in records if isinstance(r.get("dataset_id"), str)}
    if selected is not None:
        unknown = sorted(selected - all_ids)
        if unknown:
            raise InputError(f"--datasets 里存在 registry 没有的 dataset_id: {unknown}")
    else:
        selected = {x for x in all_ids if isinstance(x, str)}

    # 注意：dataset_id 缺失/非字符串的记录必须仍然参与校验（否则会被 filter 静默漏掉）
    scoped = [
        r for r in records
        if r.get("dataset_id") in selected or not isinstance(r.get("dataset_id"), str)
    ]

    # ---- 逐记录结构 --------------------------------------------------------
    seen_records: set[tuple[str, str, str]] = set()
    subject_side: dict[tuple[str, str], tuple[Any, Any]] = {}
    for record in scoped:
        ds = record.get("dataset_id", "")
        for key in ("dataset_id", "subject_id", "recording_id", "split", "heldout"):
            if key not in record:
                add(ERROR, "record_required_missing", f"{ds or '<no-id>'}: 缺必填记录字段 {key}", "§3.2", ds)
        subject = record.get("subject_id")
        recording = record.get("recording_id")
        if isinstance(recording, str) and not RECORDING_RE.match(recording):
            add(ERROR, "recording_id_invalid",
                f"{ds}: recording_id {recording!r} 不符合 BIDS label 口径 [0-9a-zA-Z+]+", "§3.2", ds)
        if not isinstance(subject, str) or not subject:
            add(ERROR, "subject_id_invalid", f"{ds}: subject_id 必须是非空字符串", "§3.2", ds)
        if isinstance(ds, str) and isinstance(subject, str) and isinstance(recording, str):
            key = (ds, subject, recording)
            if key in seen_records:
                add(ERROR, "duplicate_record", f"{ds}: 重复记录 {subject}/{recording}", "§3.2", ds)
            seen_records.add(key)

        # date：null 只作"未核实"占位（示例文件允许）；真值必须是 YYYY-MM-DD
        if "date" in record:
            date = record.get("date")
            if date is None:
                add(WARNING, "date_unverified", f"{ds}: date=null（未核实占位；真实注册必须填）", "§3.2", ds)
            elif not isinstance(date, str) or not DATE_RE.match(date):
                add(ERROR, "date_invalid", f"{ds}: date 必须是 YYYY-MM-DD，实际 {_short(date)}", "§3.2", ds)

        split = record.get("split")
        if split not in SPLITS:
            add(ERROR, "split_invalid", f"{ds}: split 必须是 {SPLITS}，实际 {_short(split)}", "§1 / §2.2", ds)
        heldout = record.get("heldout")
        if not isinstance(heldout, bool):
            add(ERROR, "heldout_invalid", f"{ds}: heldout 必须是 bool，实际 {_short(heldout)}", "§3.2", ds)
        elif heldout and split != "NewData":
            add(ERROR, "heldout_requires_newdata", f"{ds}: heldout=true 只允许 split=NewData", "§6.4", ds)

        # L27③：time_boundary 启用时，date 与 split 的时间侧矛盾必须带非空 note
        if tb_value is not None and isinstance(record.get("date"), str) and isinstance(split, str):
            expected_side = "OldData" if record["date"][:7] < tb_value else "NewData"
            note = record.get("note")
            if split != expected_side and not (isinstance(note, str) and note.strip()):
                add(ERROR, "date_split_contradiction",
                    f"{ds}: date={record['date']} 与 time_boundary={tb_value} 推出的时间侧是 "
                    f"{expected_side}，但 split={split} 且 note 为空（§2.3 第 3 条 / L27③）",
                    "L27③", ds)

        side = (split, heldout)
        subj_key = (str(ds), str(subject))
        if subj_key in subject_side and subject_side[subj_key] != side:
            add(ERROR, "subject_split_inconsistent",
                f"{ds}: 同一 subject_id {subject!r} 的 split/heldout 不一致"
                f"（{subject_side[subj_key]} vs {side}）", "§2.2 / L0", ds)
        subject_side.setdefault(subj_key, side)

        # 七个能力字段：必须在（值可 null）
        for field in CAPABILITY_FIELDS:
            if field not in record:
                add(ERROR, "capability_field_missing",
                    f"{ds}: 缺能力字段 {field}（七字段必须显式出现；null 表示未核实）", "L22①", ds)

        _check_capability_types(record, ds, add)
        _check_record_materials(record, ds, mode, add)

    # ---- dataset 级：同质性 + 族/模态/BIDS + 门 ----------------------------
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for record in scoped:
        by_dataset.setdefault(str(record.get("dataset_id", "")), []).append(record)

    for ds, group in sorted(by_dataset.items()):
        _check_homogeneity(ds, group, add)
        first = group[0]
        _check_family_modality(ds, first, mode, add)
        _check_license(ds, first, mode, add)
        _check_label_map(ds, first, base_dir, mode, add)
        _check_gates(ds, group, mode, n_shot, observed, observed_subjects, add)

    # ---- goal 镜像（02 §6.1；05 L22⑥ / L23②） -----------------------------
    if goal is not None:
        _check_goal(goal, by_dataset, add)

    return findings


# ---------------------------------------------------------------------------
# 子检查
# ---------------------------------------------------------------------------
def _check_capability_types(record: dict[str, Any], ds: str, add) -> None:
    family = record.get("task_family")
    if family is not None and family not in TASK_FAMILIES:
        add(ERROR, "capability_type",
            f"{ds}: task_family 必须是 {TASK_FAMILIES} 之一，实际 {_short(family)}", "L22②", ds)

    k = record.get("n_classes")
    if k is not None and (not _is_int(k) or k < 2):
        add(ERROR, "capability_type", f"{ds}: n_classes 必须是 int ≥2，实际 {_short(k)}", "L22② / L23①", ds)

    m = record.get("min_trials_per_class")
    if m is not None and (not _is_int(m) or m < 2):
        add(ERROR, "capability_type",
            f"{ds}: min_trials_per_class 必须是 int ≥2，实际 {_short(m)}", "L22② / L24①", ds)

    n = record.get("n_subjects")
    if n is not None and (not _is_int(n) or n < 3):
        add(ERROR, "capability_type", f"{ds}: n_subjects 必须是 int ≥3，实际 {_short(n)}", "L22② / L25①", ds)

    modality = record.get("modality")
    if modality is not None and (not isinstance(modality, str) or not MODALITY_RE.match(modality)):
        add(ERROR, "capability_type",
            f"{ds}: modality 必须是 eeg / ieeg / other:<name>，实际 {_short(modality)}", "L22②", ds)

    montage = record.get("montage")
    if montage is not None and (not isinstance(montage, str) or not MONTAGE_RE.match(montage)):
        add(ERROR, "montage_invalid",
            f"{ds}: montage 必须是 10-20 / 10-10 / clinical_grid / synthetic / other:<name>，"
            f"实际 {_short(montage)}", "L22②⑤", ds)

    signals = record.get("signals_in_prompt_allowed")
    if signals is not None and not isinstance(signals, bool):
        add(ERROR, "capability_type",
            f"{ds}: signals_in_prompt_allowed 必须是 bool（false 是已核实声明，不是「未知」）", "L22② / L26", ds)


def _check_record_materials(record: dict[str, Any], ds: str, mode: str, add) -> None:
    """非能力字段：结构性错误一律报；null 在默认模式只 warning。"""
    # labels：必填对象（05 §3.2）
    labels = record.get("labels")
    if not isinstance(labels, dict):
        add(ERROR, "labels_missing", f"{ds}: labels 必须是对象（source / label_map_ref / trial_count / window）", "§3.2", ds)
    else:
        source = labels.get("source")
        if source not in LABEL_SOURCES:
            add(ERROR, "label_source_invalid",
                f"{ds}: labels.source 必须是 {LABEL_SOURCES}，实际 {_short(source)}", "§11.1", ds)
        if not isinstance(labels.get("label_map_ref"), str) or not labels.get("label_map_ref"):
            add(ERROR, "label_map_ref_missing", f"{ds}: labels.label_map_ref 必须是非空字符串", "§11.1", ds)

    # fingerprint 形状
    fp = record.get("fingerprint")
    if isinstance(fp, dict):
        algo = fp.get("algo")
        value = fp.get("value")
        if algo != "sha256":
            add(ERROR, "fingerprint_invalid", f"{ds}: fingerprint.algo 只允许 sha256，实际 {_short(algo)}", "§8", ds)
        elif not isinstance(value, str) or not re.match(r"^[0-9a-f]{64}$", value):
            add(ERROR, "fingerprint_invalid", f"{ds}: fingerprint.value 必须是 64 位小写 hex", "§8", ds)
    elif fp is not None:
        add(ERROR, "fingerprint_invalid", f"{ds}: fingerprint 必须是对象或 null", "§8", ds)

    # channels / sampling：非 null 时查形状
    channels = record.get("channels")
    if channels is not None:
        if not isinstance(channels, dict) or not _is_int(channels.get("count")) or channels["count"] < 1:
            add(ERROR, "channels_invalid", f"{ds}: channels.count 必须是 int ≥1", "§12.1", ds)
    sr = record.get("sampling_rate_hz")
    if sr is not None and (not isinstance(sr, (int, float)) or isinstance(sr, bool) or sr <= 0):
        add(ERROR, "sampling_rate_invalid", f"{ds}: sampling_rate_hz 必须是正数", "§3.2", ds)

    # native_format / adapter_ref（L11）
    fmt = record.get("native_format")
    adapter = record.get("adapter_ref")
    if fmt is None:
        add(WARNING, "native_format_unverified", f"{ds}: native_format=null（导入前必须填）", "L11", ds)
    elif isinstance(fmt, str) and fmt.startswith("other:") and not (isinstance(adapter, str) and adapter):
        add(ERROR, "adapter_missing", f"{ds}: native_format={fmt} 必须给非空 adapter_ref", "L11", ds)

    # 非能力 null：默认 warning；主分析模式由 _check_gates 汇总为 error
    # 注意：`bids` 的 null 由 _check_family_modality 报（L22④），此处不重复。
    for key in ("path", "fingerprint", "import", "channel_map"):
        if key in record and record.get(key) is None:
            add(WARNING, f"{key}_unverified", f"{ds}: {key}=null（未核实占位）", "§3.2", ds)
    if record.get("channels") is None:
        add(WARNING, "channels_unverified", f"{ds}: channels=null（逐文件从文件头读）", "§12.1", ds)
    if record.get("sampling_rate_hz") is None:
        add(WARNING, "sampling_rate_unverified", f"{ds}: sampling_rate_hz=null（逐文件从文件头读）", "§3.2", ds)
    channel_map = record.get("channel_map")
    if isinstance(channel_map, dict) and not channel_map.get("ref"):
        add(ERROR, "channel_map_ref_missing", f"{ds}: channel_map.ref 必须非空（L22⑤）", "L22⑤", ds)


def _check_homogeneity(ds: str, group: list[dict[str, Any]], add) -> None:
    """同一 dataset_id 的全部记录：能力字段逐字相同（05 L22③）。"""
    for field in CAPABILITY_FIELDS:
        values: list[Any] = []
        for record in group:
            if field in record:
                values.append(record[field])
        # 去重（同时区分 True/1 之类，用 repr）
        normalised = {repr(v) for v in values}
        if len(normalised) > 1:
            shown = sorted(normalised)
            add(ERROR, "capability_homogeneity",
                f"{ds}: 能力字段 {field} 在 {len(group)} 条记录间不一致：{shown}", "L22③", ds)


def _check_family_modality(ds: str, record: dict[str, Any], mode: str, add) -> None:
    family = record.get("task_family")
    modality = record.get("modality")
    bids = record.get("bids")

    if family is None or modality is None:
        return  # 未核实；由 _check_gates 汇总
    if family == "eeg_decode" and modality != "eeg":
        add(ERROR, "family_modality_mismatch",
            f"{ds}: eeg_decode ⇒ modality=eeg，实际 {modality!r}", "L22④", ds)
    if family == "ieeg_decode" and modality != "ieeg":
        add(ERROR, "family_modality_mismatch",
            f"{ds}: ieeg_decode ⇒ modality=ieeg，实际 {modality!r}", "L22④", ds)
    if family in ("eeg_decode", "ieeg_decode"):
        if bids is None:
            add(WARNING, "bids_unverified", f"{ds}: bids=null（BIDS 投影未生成）", "L22④", ds)
        elif isinstance(bids, dict):
            datatype = bids.get("datatype")
            expected = "eeg" if family == "eeg_decode" else "ieeg"
            if datatype != expected:
                add(ERROR, "family_datatype_mismatch",
                    f"{ds}: {family} ⇒ bids.datatype={expected}，实际 {datatype!r}", "L22④ / L12", ds)


def _check_license(ds: str, record: dict[str, Any], mode: str, add) -> None:
    license_id = record.get("license")
    if not isinstance(license_id, str) or not license_id.strip():
        add(ERROR, "license_missing", f"{ds}: license 必须非空（05 §4.2 / L9）", "§4.2", ds)
    elif license_id == LICENSE_UNVERIFIED:
        add(WARNING, "license_unverified", f"{ds}: license=UNVERIFIED（未经核实，禁止进 data_scope）", "§3.4①", ds)


def _check_label_map(ds: str, record: dict[str, Any], base_dir: Path | None, mode: str, add) -> None:
    """L23①：n_classes == label_map.classes[] 长度（能解析到文件时）。"""
    labels = record.get("labels")
    k = record.get("n_classes")
    if not isinstance(labels, dict) or not _is_int(k):
        return
    ref = labels.get("label_map_ref")
    if not isinstance(ref, str) or not ref:
        return

    candidates: list[Path] = []
    ref_path = Path(ref)
    if ref_path.is_absolute():
        candidates.append(ref_path)
    else:
        candidates.append(ref_path)
        if base_dir is not None:
            candidates.append(base_dir / ref_path)
            candidates.append(base_dir.parent / ref_path)
            candidates.append(base_dir.parent / ref_path.name)
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        level = ERROR if mode in ("main", "three_arm") else WARNING
        add(level, "label_map_unverified",
            f"{ds}: label_map_ref={ref!r} 在本机不存在（无法核对 classes 长度；"
            "L23① 不可判 ⇒ 未核实，不得进主分析）", "L23①", ds)
        return
    try:
        payload = _load_yaml(found)
    except InputError as exc:
        add(ERROR, "label_map_unreadable", f"{ds}: label_map 解析失败: {exc}", "L23①", ds)
        return
    classes = payload.get("classes") if isinstance(payload, dict) else None
    if not isinstance(classes, list):
        add(ERROR, "label_map_invalid", f"{ds}: label_map 缺 classes[] 数组", "L23①", ds)
    elif len(classes) != k:
        add(ERROR, "n_classes_labelmap_mismatch",
            f"{ds}: n_classes={k} 但 label_map.classes 长度={len(classes)}", "L23①", ds)


def _check_gates(
    ds: str,
    group: list[dict[str, Any]],
    mode: str,
    n_shot: int | None,
    observed: dict[str, int] | None,
    observed_subjects: dict[str, int] | None,
    add,
) -> None:
    """L24–L26 的门 + 主分析资格（t16：缺实测证据 = 未核实，不得放行）。"""
    record = group[0]
    main_required = mode in ("main", "three_arm")
    missing: list[str] = []

    # 能力字段未核实
    for field in CAPABILITY_FIELDS:
        if field in record and record.get(field) is None:
            level = ERROR if main_required else WARNING
            add(level, "capability_unverified",
                f"{ds}: 能力字段 {field}=null（未核实占位；禁止进 data_scope / 主分析）", "L22①", ds)
            if main_required:
                missing.append(field)

    family = record.get("task_family")

    # ---- L25①：n_subjects 必须可核（registry 去重 或 实测） ----------------
    declared_n = record.get("n_subjects")
    subjects = {r.get("subject_id") for r in group if isinstance(r.get("subject_id"), str)}
    n_dedup = len(subjects)
    if _is_int(declared_n):
        observed_n = observed_subjects.get(ds) if observed_subjects else None
        if observed_n is not None:
            if declared_n != observed_n:
                add(ERROR, "subject_count_mismatch",
                    f"{ds}: n_subjects={declared_n} ≠ --observed-n-subjects 实测 {observed_n}",
                    "L25①", ds)
        elif n_dedup >= 2:
            if declared_n != n_dedup:
                add(ERROR, "subject_count_mismatch",
                    f"{ds}: n_subjects={declared_n} ≠ registry 去重 subject_id 数 {n_dedup}"
                    "（完整注册必须逐被试登记；模板注册请给 --observed-n-subjects）", "L25①", ds)
        else:
            # 模板（每 dataset 1 条记录）或单被试：registry 无法核对
            level = ERROR if main_required else WARNING
            add(level, "subject_count_unverified",
                f"{ds}: registry 每数据集只有 1 条记录，n_subjects={declared_n} 无法核对；"
                "请给 --observed-n-subjects（L25① 未核实，不得进主分析）", "L25①", ds)
            if main_required:
                missing.append("n_subjects(未核对)")

    # ---- L24①：声明值 ≤ 实测逐(被试,类)最小值 -----------------------------
    m = record.get("min_trials_per_class")
    if _is_int(m):
        if not observed or ds not in observed:
            level = ERROR if main_required else WARNING
            add(level, "observed_missing",
                f"{ds}: 未给 --observed-min-trials（或未含该数据集），无法核对"
                f" 声明 min_trials_per_class={m} ≤ 实测最小值（L24① 未核实，不得进主分析）",
                "L24①", ds)
            if main_required:
                missing.append("min_trials_per_class(未核对)")
        elif m > observed[ds]:
            add(ERROR, "capability_overclaim",
                f"{ds}: 声明 min_trials_per_class={m} > 实测被试级每类最小值={observed[ds]}",
                "L24①", ds)

    # 主分析资格（12a §6.4；05 L22–L24）
    if main_required:
        if family == "smoke":
            add(ERROR, "smoke_not_main", f"{ds}: smoke 族只能冒烟，不得进主分析", "L22④", ds)
            return
        for key in MAIN_ANALYSIS_REQUIRED:
            if record.get(key) is None:
                missing.append(key)
        license_id = record.get("license")
        if license_id == LICENSE_UNVERIFIED:
            missing.append("license(UNVERIFIED)")
        if _is_int(m) and m < 2:
            missing.append("min_trials_per_class(<2)")
        if missing:
            unique = sorted({str(x) for x in missing})
            add(ERROR, "feasible_main_analysis",
                f"{ds}: 不可进主分析（缺 {', '.join(unique)}）", "L22–L25 / 12a§6.4", ds)

    # 三臂主比较：signals 必须显式 false（15a P3；05 L26）
    if mode == "three_arm":
        signals = record.get("signals_in_prompt_allowed")
        if signals is True:
            add(ERROR, "raw_signals_in_prompt",
                f"{ds}: signals_in_prompt_allowed=true ⇒ 禁止进三臂主比较（只允许 L-raw 条件）",
                "L26② / P3", ds)
        elif signals is None:
            add(ERROR, "raw_signals_in_prompt",
                f"{ds}: signals_in_prompt_allowed=null ⇒ 无法确认可进三臂主比较",
                "L26② / P3", ds)

    # few-shot 门（05 L24②；15a A4.5）
    if n_shot is not None and _is_int(m) and n_shot >= m:
        add(ERROR, "fewshot_infeasible",
            f"{ds}: n_shot={n_shot} 但 min_trials_per_class={m}（要求 n_shot ≤ m−1={m - 1}）",
            "L24② / A4.5", ds)


def _check_goal(goal: Any, by_dataset: dict[str, list[dict[str, Any]]], add) -> None:
    if not isinstance(goal, dict):
        raise InputError("--goal 文件顶层必须是 mapping")
    goal_family = goal.get("task_type")
    goal_k = goal.get("n_classes")
    if goal_family is None or goal_k is None:
        add(ERROR, "goal_field_missing", "goal 缺 task_type 或 n_classes（02 §2：二者均必填）", "L22⑥ / L23②")
        return
    for ds, group in sorted(by_dataset.items()):
        record = group[0]
        family = record.get("task_family")
        k = record.get("n_classes")
        if family is not None and family != goal_family:
            add(ERROR, "goal_family_mismatch",
                f"{ds}: goal.task_type={goal_family!r} ≠ registry.task_family={family!r}",
                "L22⑥", ds)
        if k is not None and k != goal_k:
            add(ERROR, "goal_n_classes_mismatch",
                f"{ds}: goal.n_classes={goal_k} ≠ registry.n_classes={k}", "L23②", ds)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def _load_yaml(path: Path) -> Any:
    try:
        import yaml  # pyyaml 在根项目 dependencies 中
    except ImportError as exc:  # pragma: no cover - 环境问题
        raise InputError(f"pyyaml 未安装：{exc}") from exc

    class _Loader(yaml.SafeLoader):
        """SafeLoader + 保留日期为字符串。

        PyYAML 默认把 `2025-01-01` 解析成 `datetime.date`，而 registry 的
        `date` 契约是字符串 `YYYY-MM-DD`（05 §3.2）。这里统一按字符串读，
        避免"同一份 YAML 用不同 loader 得到不同校验结果"。
        """

    _Loader.add_constructor(
        "tag:yaml.org,2002:timestamp",
        lambda loader, node: loader.construct_scalar(node),
    )
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except Exception as exc:  # noqa: BLE001 - 输入问题统一转 InputError
        raise InputError(f"{path}: YAML 解析失败: {exc}") from exc


def _load_json_arg(arg: str, flag: str) -> Any:
    """既接受文件路径，也接受内联 JSON（`--observed-min-trials '{"ds": 15}'`）。"""
    text = arg.strip()
    try:
        if text.startswith("{"):
            return json.loads(text)
        return json.loads(Path(arg).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"{flag}: JSON 解析失败: {exc}") from exc


def _load_observed(path: Path) -> dict[str, int]:
    payload = _load_json_arg(str(path), "--observed-min-trials")
    if not isinstance(payload, dict):
        raise InputError("--observed-min-trials 顶层必须是对象 {dataset_id: int}")
    out: dict[str, int] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            value = value.get("min_trials_per_class")
        if not _is_int(value) or value < 1:
            raise InputError(f"--observed-min-trials[{key!r}] 必须是正整数，实际 {_short(value)}")
        out[str(key)] = int(value)
    return out


def _load_observed_subjects(path: Path) -> dict[str, int]:
    """L25① 的实测被试数输入：{"ds-seed": 15} 或 {"ds-seed": {"n_subjects": 15}}。"""
    payload = _load_json_arg(str(path), "--observed-n-subjects")
    if not isinstance(payload, dict):
        raise InputError("--observed-n-subjects 顶层必须是对象 {dataset_id: int}")
    out: dict[str, int] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            value = value.get("n_subjects")
        if not _is_int(value) or value < 1:
            raise InputError(f"--observed-n-subjects[{key!r}] 必须是正整数，实际 {_short(value)}")
        out[str(key)] = int(value)
    return out


def _load_goal(path: Path) -> dict[str, Any]:
    payload = _load_yaml(path)
    if not isinstance(payload, dict):
        raise InputError("--goal 文件顶层必须是 mapping")
    return payload


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def render(findings: list[Finding], *, registry_path: str, n_records: int, n_datasets: int) -> tuple[str, str]:
    """返回 (文本, verdict)。verdict ∈ {pass, unverified, fail}（t16：未核实 ≠ 通过）。"""
    errors = [f for f in findings if f.level == ERROR]
    warnings = [f for f in findings if f.level == WARNING]
    unverified = [f for f in warnings if f.code in UNVERIFIED_CODES]
    lines: list[str] = []
    lines.append(f"registry: {registry_path}")
    lines.append(f"datasets: {n_datasets} | records: {n_records}")
    for finding in errors:
        prefix = f"[ERROR] {finding.code}"
        if finding.check:
            prefix += f" · {finding.check}"
        lines.append(f"{prefix} · {finding.message}")
    for finding in warnings:
        prefix = "[UNVERIFIED]" if finding.code in UNVERIFIED_CODES else "[WARN ]"
        if finding.check:
            prefix += f" · {finding.check}"
        lines.append(f"{prefix} · {finding.message}")
    verdict = "fail" if errors else ("unverified" if unverified else "pass")
    lines.append(
        f"SUMMARY: errors={len(errors)} warnings={len(warnings)} unverified={len(unverified)}"
        f" -> {verdict.upper()}"
    )
    return "\n".join(lines), verdict


def render_classification() -> str:
    """L22–L27 的可实现性分类表（Markdown；与 05 §5.3 逐行对应）。"""
    lines = [
        "| id | 断言 | 类别 | 由谁判 | 本工具的处理 |",
        "|---|---|---|---|---|",
    ]
    for sid, assertion, category, owner, handling in CLASSIFICATION:
        lines.append(f"| `{sid}` | {assertion} | **{category}** | {owner} | {handling} |")
    lines.append("")
    lines.append("类别：**a** = 仅凭 registry/随仓附文件可机械判定；**a-run** = 可判定但需 run 产物"
                 "（report/meta/splits）；**b** = 需数据实测（缺实测证据 ⇒ 未核实，不得进主分析）；"
                 "**c** = 本质上只是申报（必须显式可见，不得当作已核）。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 自测（内嵌用例；不依赖外部文件）
# ---------------------------------------------------------------------------
def _rec(ds: str = "ds-ok", **overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "dataset_id": ds,
        "subject_id": "sub-01",
        "recording_id": "rec01",
        "date": "2025-01-01",
        "split": "OldData",
        "heldout": False,
        "channels": {"count": 3, "names": ["C3", "Cz", "C4"]},
        "sampling_rate_hz": 250,
        "annotation_scheme": "dataset_native",
        "license": "CC-BY-4.0",
        "path": "data/ds-ok/sub-01/rec01/eeg.edf",
        "fingerprint": {"algo": "sha256", "value": "a" * 64},
        "native_format": "edf",
        "adapter_ref": None,
        "bids": {"datatype": "eeg"},
        "import": {"importer_id": "native2bids"},
        "channel_map": {
            "status": "aligned",
            "ref": "channel_map/ds-ok.yaml",
            "n_channels_in": 3,
            "n_channels_kept": 3,
            "dropped": [],
        },
        "labels": {
            "source": "events_tsv",
            "label_map_ref": "label_maps/ds-ok.yaml",
            "trial_count": 100,
            "window": None,
        },
        "electrodes": None,
        "task_family": "eeg_decode",
        "n_classes": 2,
        "min_trials_per_class": 10,
        "n_subjects": 12,
        "modality": "eeg",
        "montage": "10-20",
        "signals_in_prompt_allowed": False,
    }
    record.update(overrides)
    return record


def _reg(*records: dict[str, Any], version: str = "r2", time_boundary: Any = None, include_tb: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {"registry_version": version, "datasets": list(records)}
    if include_tb:
        payload["time_boundary"] = time_boundary
    return payload


def _codes(findings: list[Finding]) -> set[str]:
    return {f.code for f in findings}


def _errors(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.level == ERROR]


def self_test() -> int:
    cases: list[tuple[str, bool]] = []

    def case(name: str, fn) -> None:
        try:
            passed = bool(fn())
        except Exception as exc:  # noqa: BLE001 - 自测要报出异常而不仅是 False
            print(f"[FAIL] {name}: 异常 {type(exc).__name__}: {exc}")
            cases.append((name, False))
            return
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        cases.append((name, passed))

    # 1. 合格 registry：默认模式无 error
    case("合格 registry 默认模式 PASS", lambda: not _errors(validate(_reg(_rec()))))

    # 2. signals=true + --three-arm ⇒ raw_signals_in_prompt
    def _t2():
        found = validate(_reg(_rec(signals_in_prompt_allowed=True)), mode="three_arm")
        return "raw_signals_in_prompt" in _codes(found)
    case("signals=true 三臂门 ⇒ raw_signals_in_prompt", _t2)

    # 3. n_shot 超门 ⇒ fewshot_infeasible
    def _t3():
        found = validate(_reg(_rec(min_trials_per_class=3)), n_shot=5)
        return "fewshot_infeasible" in _codes(found)
    case("n_shot=5 > m−1=2 ⇒ fewshot_infeasible", _t3)

    # 4. 高报 ⇒ capability_overclaim
    def _t4():
        found = validate(_reg(_rec(min_trials_per_class=20)), observed={"ds-ok": 3})
        return "capability_overclaim" in _codes(found)
    case("声明 20 > 实测 3 ⇒ capability_overclaim", _t4)

    # 5. 未核实 + 主分析 ⇒ feasible_main_analysis / capability_unverified
    def _t5():
        found = validate(_reg(_rec(n_subjects=None, license=LICENSE_UNVERIFIED)), mode="main")
        codes = _codes(found)
        return "capability_unverified" in codes and "feasible_main_analysis" in codes
    case("null 能力字段 + --main-analysis ⇒ 失败", _t5)

    # 6. time_boundary 缺失 ⇒ 失败；null 合法
    def _t6():
        missing = validate(_reg(_rec(), include_tb=False))
        ok_null = validate(_reg(_rec(), time_boundary=None))
        ok_value = validate(_reg(_rec(), time_boundary="2026-02"))
        return (
            "time_boundary_missing" in _codes(missing)
            and not _errors(ok_null)
            and not _errors(ok_value)
        )
    case("time_boundary 缺失失败 / null 与 YYYY-MM 合法", _t6)

    # 7. 旧 enum（eeg_decode_binary）⇒ 类型失败
    def _t7():
        return "capability_type" in _codes(validate(_reg(_rec(task_family="eeg_decode_binary"))))
    case("task_family 用旧值 eeg_decode_binary ⇒ 失败", _t7)

    # 8. dataset 级同质性漂移 ⇒ capability_homogeneity
    def _t8():
        found = validate(_reg(_rec(), _rec(subject_id="sub-02", n_classes=9)))
        return "capability_homogeneity" in _codes(found)
    case("同 dataset 两记录 n_classes 漂移 ⇒ capability_homogeneity", _t8)

    # 9. label_map classes 长度不符 ⇒ n_classes_labelmap_mismatch（需要临时文件）
    def _t9():
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "label_maps").mkdir()
            (root / "label_maps" / "ds-ok.yaml").write_text(
                "label_map_version: '1'\nclasses: [{class_id: 0}, {class_id: 1}, {class_id: 2}]\n",
                encoding="utf-8",
            )
            found = validate(_reg(_rec(n_classes=2)), base_dir=root / "data")
            return "n_classes_labelmap_mismatch" in _codes(found)
    case("label_map 3 类 vs n_classes=2 ⇒ 失败", _t9)

    # 10. goal 镜像不一致 ⇒ goal_family_mismatch / goal_n_classes_mismatch
    def _t10():
        goal = {"task_type": "ieeg_decode", "n_classes": 3}
        codes = _codes(validate(_reg(_rec()), goal=goal))
        return "goal_family_mismatch" in codes and "goal_n_classes_mismatch" in codes
    case("goal 与 dataset 不一致 ⇒ 两个 mismatch", _t10)

    # 11. 坏输入 ⇒ InputError（CLI 会映射为 exit 2）
    def _t11():
        try:
            validate({"registry_version": "r2", "time_boundary": None, "datasets": []})
        except InputError:
            return True
        return False
    case("空 datasets ⇒ InputError", _t11)

    def _t12():
        try:
            validate(_reg(_rec()), selected={"ds-unknown"})
        except InputError:
            return True
        return False
    case("未知 --datasets ⇒ InputError", _t12)

    # 13. SPDX 自定义 license 与 UNVERIFIED 的区分
    def _t13():
        custom = validate(_reg(_rec(license="LicenseRef-SJTU-SEED-1.0")))
        unverified = validate(_reg(_rec(license=LICENSE_UNVERIFIED)))
        return (
            not _errors(custom)
            and "license_unverified" in _codes(unverified)
            and not _errors(unverified)
        )
    case("LicenseRef 合法 / UNVERIFIED 仅 warning", _t13)

    # 14. other:<format> 必须给 adapter_ref
    def _t14():
        bad = validate(_reg(_rec(native_format="other:gdf", adapter_ref=None)))
        good = validate(_reg(_rec(native_format="other:gdf", adapter_ref="gdf_adapter")))
        return "adapter_missing" in _codes(bad) and not _errors(good)
    case("other:<name> 缺 adapter_ref ⇒ 失败", _t14)

    # 15. 能力字段整键缺失 ⇒ capability_field_missing
    def _t15():
        record = _rec()
        record.pop("task_family")
        return "capability_field_missing" in _codes(validate(_reg(record)))
    case("缺 task_family 键 ⇒ capability_field_missing", _t15)

    # 16. ieeg_decode 的 bids.datatype 必须是 ieeg
    def _t16():
        bad = validate(_reg(_rec(task_family="ieeg_decode", modality="ieeg",
                                 bids={"datatype": "eeg"})))
        return "family_datatype_mismatch" in _codes(bad)
    case("ieeg_decode + bids.datatype=eeg ⇒ family_datatype_mismatch", _t16)

    # 17. dataset_id 缺失的记录不得被静默跳过
    def _t17():
        broken = _rec()
        broken.pop("dataset_id")
        found = validate(_reg(_rec(), broken))
        return "record_required_missing" in _codes(found)
    case("缺 dataset_id 的记录仍被校验 ⇒ record_required_missing", _t17)

    # 18. L24①：缺实测证据 ⇒ 未核实（main 下 ERROR）
    def _t18():
        no_obs = validate(_reg(_rec()), mode="main", observed_subjects={"ds-ok": 12})
        bad = validate(_reg(_rec(observed=None)), mode="main",
                       observed={"ds-ok": 3}, observed_subjects={"ds-ok": 12})
        return ("observed_missing" in _codes(no_obs)
                and any(f.code == "observed_missing" and f.level == ERROR for f in no_obs)
                and "capability_overclaim" in _codes(bad))
    case("L24① 缺 --observed-min-trials ⇒ 未核实/ERROR；高报 ⇒ capability_overclaim", _t18)

    # 19. L25①：模板记录 / 去重 / 实测三种路径
    def _t19():
        template = validate(_reg(_rec(n_subjects=999)), mode="main",
                            observed={"ds-ok": 10})
        dedup = validate(_reg(_rec(n_subjects=2), _rec(subject_id="sub-02"),
                              _rec(subject_id="sub-03")), observed={"ds-ok": 10})
        observed = validate(_reg(_rec(n_subjects=999)), observed={"ds-ok": 10},
                            observed_subjects={"ds-ok": 15})
        return ("subject_count_unverified" in _codes(template)
                and "subject_count_mismatch" in _codes(dedup)
                and "subject_count_mismatch" in _codes(observed))
    case("L25① 模板=未核实 / 去重≠声明 / 实测≠声明 ⇒ 失败", _t19)

    # 20. L23①：label_map 文件缺失 + main ⇒ ERROR
    def _t20():
        found = validate(_reg(_rec()), mode="main", observed={"ds-ok": 10},
                         observed_subjects={"ds-ok": 12})
        return any(f.code == "label_map_unverified" and f.level == ERROR for f in found)
    case("L23① label_map 文件缺失 + --main-analysis ⇒ ERROR", _t20)

    # 21. L27④：变化必须升版 + README 登记
    def _t21():
        bad_readme = validate(_reg(_rec(), version="r2", time_boundary="2026-02"),
                              readme_text="no registration here",
                              previous={"registry_version": "r2", "time_boundary": None})
        good = validate(_reg(_rec(), version="r2", time_boundary="2026-02"),
                        readme_text="| 2026-10-17 | registry_version r2 + time_boundary 2026-02 |",
                        previous={"registry_version": "r1", "time_boundary": None})
        same_version = validate(_reg(_rec(), version="r2", time_boundary="2026-02"),
                                readme_text="| r2 time_boundary |",
                                previous={"registry_version": "r2", "time_boundary": None})
        codes = _codes(bad_readme)
        return ("time_boundary_version_not_registered" in codes
                and not _errors(good)
                and "time_boundary_version_not_bumped" in _codes(same_version))
    case("L27④ 未登记 ⇒ ERROR / 升版+登记 ⇒ 通过 / 同版本改值 ⇒ ERROR", _t21)

    # 22. 三态 render：pass / unverified / fail
    def _t22():
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "label_maps").mkdir()
            (root / "label_maps" / "ds-ok.yaml").write_text(
                "label_map_version: '1'\nclasses: [{class_id: 0}, {class_id: 1}]\n",
                encoding="utf-8",
            )
            base = root / "data"
            clean = render(validate(_reg(_rec()), observed={"ds-ok": 10},
                                    observed_subjects={"ds-ok": 12}, base_dir=base),
                           registry_path="x", n_records=1, n_datasets=1)[1]
            unv = validate(_reg(_rec(date=None)), observed={"ds-ok": 10},
                           observed_subjects={"ds-ok": 12}, base_dir=base)
            unv_verdict = render(unv, registry_path="x", n_records=1, n_datasets=1)[1]
            bad = render(validate(_reg(_rec(task_family="eeg_decode_binary"))),
                         registry_path="x", n_records=1, n_datasets=1)[1]
            return (clean, unv_verdict, bad) == ("pass", "unverified", "fail")
    case("三态结论：PASS / UNVERIFIED / FAIL 不得混同", _t22)

    # 23. 分类表覆盖 L22–L27 的每个子断言，且类别合法
    def _t23():
        ids = [row[0] for row in CLASSIFICATION]
        expected = ["L22①", "L22②", "L22③", "L22④", "L22⑤", "L22⑥",
                    "L23①", "L23②", "L23③", "L23④", "L23⑤",
                    "L24①", "L24②", "L24③", "L24④",
                    "L25①", "L25②", "L25③", "L25④",
                    "L26①", "L26②", "L26③", "L26④",
                    "L27①", "L27②", "L27③", "L27④", "L27⑤"]
        legal = {"a", "a-run", "a/b", "a/a-run", "a/c", "b", "c"}
        return ids == expected and all(row[2] in legal for row in CLASSIFICATION)
    case("L22–L27 分类表覆盖全部 28 个子断言且类别合法", _t23)

    # 24. L27③：time_boundary 启用时 date 与 split 矛盾必须带 note
    def _t24():
        bad = validate(_reg(_rec(split="NewData", heldout=False, date="2025-01-01"),
                            time_boundary="2026-02"), observed={"ds-ok": 10},
                        observed_subjects={"ds-ok": 12}, readme_text="r2 time_boundary")
        ok = validate(_reg(_rec(split="NewData", heldout=False, date="2025-01-01",
                                note="subject-level split overrides date"),
                            time_boundary="2026-02"), observed={"ds-ok": 10},
                        observed_subjects={"ds-ok": 12}, readme_text="r2 time_boundary",
                        previous={"registry_version": "r1", "time_boundary": None})
        return ("date_split_contradiction" in _codes(bad)
                and "date_split_contradiction" not in _codes(ok))
    case("L27③ 矛盾无 note ⇒ date_split_contradiction；有 note ⇒ 不报", _t24)

    total = len(cases)
    passed = sum(1 for _, ok in cases if ok)
    print(f"SELF-TEST: {passed}/{total} PASS")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_registry.py",
        description="registry 能力声明 / 可行性门 / signals 互斥 / time_boundary 检查（05 L22–L27）",
    )
    parser.add_argument("registry", nargs="?", help="data/registry.yaml（--self-test 时可省略）")
    parser.add_argument("--main-analysis", action="store_true",
                        help="要求所选数据集可进主分析（能力齐备 / 许可已核实 / 指纹等齐备）")
    parser.add_argument("--three-arm", action="store_true",
                        help="三臂主比较门（隐含 --main-analysis；要求 signals_in_prompt_allowed=false）")
    parser.add_argument("--datasets", default=None,
                        help="只检查这些 dataset_id（逗号分隔；默认全部）")
    parser.add_argument("--n-shot", type=int, default=None,
                        help="few-shot 示范数 S；断言 min_trials_per_class ≥ S+1")
    parser.add_argument("--observed-min-trials", default=None, metavar="JSON",
                        help='实测被试级每类最小值 {dataset_id: int}，用于 L24① 反查')
    parser.add_argument("--observed-n-subjects", default=None, metavar="JSON",
                        help='实测被试数 {dataset_id: int}，用于 L25①（registry 为模板记录时必需）')
    parser.add_argument("--previous-registry", default=None, metavar="YAML",
                        help="上一版 registry；用于 L27④ 判定 time_boundary 变化是否升版")
    parser.add_argument("--readme", default=None, metavar="PATH",
                        help="README 路径（默认 docs/analagent/README.md；L27④ 登记核对）")
    parser.add_argument("--classification", action="store_true",
                        help="打印 L22–L27 每个子断言的可实现性分类（a/b/c/a-run）")
    parser.add_argument("--goal", default=None, metavar="YAML",
                        help="goal 文件；核对 goal.task_type / goal.n_classes 与所选数据集一致")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--self-test", action="store_true", help="运行内嵌用例（不需要 registry 文件）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        return self_test()

    if args.classification:
        print(render_classification())
        return 0

    if not args.registry:
        print("INPUT ERROR: 缺 registry 路径（或使用 --self-test）", file=sys.stderr)
        return 2
    if args.n_shot is not None and args.n_shot < 0:
        print(f"INPUT ERROR: --n-shot 必须 ≥0，实际 {args.n_shot}", file=sys.stderr)
        return 2

    registry_path = Path(args.registry)
    mode = "three_arm" if args.three_arm else "main" if args.main_analysis else "structural"

    try:
        raw = _load_yaml(registry_path)
        if not isinstance(raw, dict):
            raise InputError("registry 顶层必须是 mapping")
        selected: set[str] | None = None
        if args.datasets:
            selected = {x.strip() for x in args.datasets.split(",") if x.strip()}
            if not selected:
                raise InputError("--datasets 不能为空")
        observed = _load_observed(Path(args.observed_min_trials)) if args.observed_min_trials else None
        observed_subjects = (
            _load_observed_subjects(Path(args.observed_n_subjects)) if args.observed_n_subjects else None
        )
        previous = _load_yaml(Path(args.previous_registry)) if args.previous_registry else None
        readme_path = Path(args.readme) if args.readme else ROOT_README
        readme_text = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else None
        goal = _load_goal(Path(args.goal)) if args.goal else None
        findings = validate(
            raw,
            mode=mode,
            selected=selected,
            n_shot=args.n_shot,
            observed=observed,
            observed_subjects=observed_subjects,
            previous=previous,
            readme_text=readme_text,
            goal=goal,
            base_dir=registry_path.parent,
        )
    except InputError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    scoped_records = [
        r for r in raw.get("datasets", [])
        if isinstance(r, dict)
        and (selected is None
             or r.get("dataset_id") in selected
             or not isinstance(r.get("dataset_id"), str))
    ]
    n_datasets = len({r.get("dataset_id") for r in scoped_records if isinstance(r.get("dataset_id"), str)})
    text, verdict = render(findings, registry_path=str(registry_path),
                           n_records=len(scoped_records), n_datasets=n_datasets)

    if args.json:
        errors = [f.as_dict() for f in findings if f.level == ERROR]
        warnings = [f.as_dict() for f in findings if f.level == WARNING]
        unverified = [f.as_dict() for f in findings if f.level == WARNING and f.code in UNVERIFIED_CODES]
        print(json.dumps({
            "ok": verdict == "pass",
            "verdict": verdict,
            "mode": mode,
            "registry": str(registry_path),
            "datasets": n_datasets,
            "records": len(scoped_records),
            "errors": errors,
            "warnings": warnings,
            "unverified": unverified,
        }, ensure_ascii=False, indent=2))
    else:
        print(text)
    # 关键纪律：UNVERIFIED 也**不得**返回 0（未核实 ≠ 通过；t16）
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
