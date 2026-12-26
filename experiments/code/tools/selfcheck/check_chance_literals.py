#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_chance_literals.py — 任务族化后的 chance/K 字面量复跑检查（t13）

背景
----
`task_type` 已由闭合三值改为 **任务族 + `n_classes`**（`00-scope.md` §3.3 / `02` §2）。
本脚本做两件事，供 `make verify` 或人工复跑：

1. **旧三值残留**：`eeg_decode_binary` / `ieeg_decode_binary` / `synthetic_smoke`
   只允许出现在「映射 / 旧值 / 历史」上下文；出现在规范性断言里即 **FAIL**。
2. **chance 字面量**：所有 `chance` / `chance_level` / `随机水平` / `1/K` / `0.5` / `50%`
   逐条标注其**正确性依据**（见下表 `RULE`）。

判据（**不得一律替换 0.5**）
---------------------------
| 指标 | chance | 依据 |
|---|---|---|
| `balanced_accuracy` | **`1/K`**（K=2 时恰 0.5） | `02` §3.4 / `12` §4 / `08` §9.2（F-12 已修） |
| `macro_f1` | **`1/K`** | 各类 F1 等权平均 |
| `auc` / `auc_macro` | **`0.5`（恒）** | ROC 下面积的定义，与 K 无关 |
| `cohen_kappa` / `kappa_peer` | **`0`（恒）** | 定义即"剔除偶然一致后的基线"；`kappa_peer` 的 `p_e=1/K` 是**设计值**（进公式，不进 chance） |
| `auprc` | **`π`（患病率）** | 不是 0.5 也不是 1/K |
| `accuracy` / `majority_baseline` | **先验依赖** | 不是 1/K（`majority_baseline = max_k n_k / N`） |
| `confidence_auroc` | **`0.5`（恒）** | 二值判别"对/错"的 AUROC；不是类 chance |
| McNemar 精确检验 | **`0.5`（恒）** | 配对符号翻转的零假设，与 K 无关 |
| AUC tie 半分 / `0.5·1(s_i=s_j)` | **`0.5`（恒）** | 并列记半分的定义 |
| `B0` 翻符号 / 随机化注入 | `0.5` / `1/K` | 翻符号是 0.5（硬币）；marker 注入的偶然率是 `1/K` |

用法
----
    uv run python tools/selfcheck/check_chance_literals.py            # 只读检查
    uv run python tools/selfcheck/check_chance_literals.py --list     # 打印全部命中与判据
    uv run python tools/selfcheck/check_chance_literals.py --strict   # REPORT 也算失败（owner 修完后用）

退出码：0 = 可编辑文件无 NEEDS_CHANGE；1 = 有；2 = 输入错误。

**文件归属边界（t13）**：可编辑 = `03` / `08-eval` / `08a` / `12-metrics`；
其余文件（`12a` / `15` / `15a` / `INVARIANTS` / `README` / `00` / `02` / `05` / …）
只 **REPORT**，不改——见 `02` §8ter 的 F-15…F-21 与本任务 finding 清单。
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs" / "analagent"

# t13 可编辑文件；其余只报告（captain 裁决：15 归 captain、12a 归 metrics-implementer、15a 归 protocol-designer）
EDITABLE = {
    "03-trace.md",
    "08-eval.md",
    "08a-arms.md",
    "12-metrics.md",
}

# 只报告的文件（出现命中时标 REPORT，不改）
REPORT_ONLY = {
    "00-scope.md",
    "01-task-board.md",
    "02-core-contract.md",
    "05-data-leakage.md",
    "12a-metrics-impl-spec.md",
    "15-experiment-design.md",
    "15a-protocol-spec.md",
    "INVARIANTS.md",
    "README.md",
}

# 文献/历史类文件：其中的 0.5 是文献数字或历史记录，不参与 chance 判据
SKIP = {"04-orchestration.md", "06-armory.md", "07-sandbox.md", "09-research-program.md",
        "10-citation-ledger.md", "11-retrieval.md", "13-cutoff-probe.md", "14-doc-hygiene.md"}

OLD_ENUM = ("eeg_decode_binary", "ieeg_decode_binary", "synthetic_smoke")

# 历史/映射上下文关键词：出现旧三值但属"映射/历史"时不算违规
MAPPING_CTX = ("映射", "旧值", "旧口径", "历史", "反向", "迁移", "→", "取代")
# 反例/负向自检：出现旧值或 chance 0.5 是为了说明"必须失败"，不是规范断言
NEGATIVE_CTX = ("必须失败", "反例", "负例", "负向", "应被拒绝", "不得通过")
# chance 关键词（只在这些行上判 0.5/50%）
CHANCE_CTX = ("chance", "随机水平", "随机基线", "偶然", "多数类", "majority_baseline",
              "balanced_accuracy", "macro_f1", "auc", "auroc", "confidence", "kappa", "auprc",
              "置信", "翻转", "翻符号", "1/K", "1/k", "McNemar", "binom", "二项检验", "同分", "tie")
# K 无关常量的依据关键词（line 必须同时命中 chance 判定）
K_INDEPENDENT = ("auc", "AUROC", "auc_macro", "cohen_kappa", "kappa", "McNemar", "binom",
                 "同分", "tie", "取半", "0.5·1", "confidence_auroc", "翻符号", "随机化",
                 "患病率", "prevalence", "π", "置信度", "二项检验", "McNemar", "auroc", "翻符号")


@dataclass
class Hit:
    file: str
    line: int
    status: str        # OK / OK-HISTORICAL / OK-MAPPING / REPORT / NEEDS_CHANGE
    rule: str
    text: str

    def fmt(self) -> str:
        return f"[{self.status:12s}] {self.file}:{self.line}  ({self.rule})\n    {self.text}"


def _heading(line: str) -> str:
    s = line.strip()
    return s if s.startswith("#") else ""


def _is_history_section(heading: str) -> bool:
    return "变更记录" in heading


def classify(filename: str, line_no: int, text: str, heading: str) -> Hit | None:
    editable = filename in EDITABLE
    report_only = filename in REPORT_ONLY
    report_status = "REPORT" if report_only else "NEEDS_CHANGE"

    # ---------- A. 旧三值 ----------
    if any(v in text for v in OLD_ENUM):
        if _is_history_section(heading) or text.lstrip().startswith("| 2026-"):
            return Hit(filename, line_no, "OK-HISTORICAL", "旧三值仅出现在历史记录", text)
        if any(text.lstrip().startswith(f"| `{v}` |") for v in OLD_ENUM):
            return Hit(filename, line_no, "OK-MAPPING", "旧三值位于「旧值 → 新值」映射表的首列", text)
        if any(k in text.replace("*", "").replace("`", "") for k in MAPPING_CTX):
            return Hit(filename, line_no, "OK-MAPPING", "旧三值处于显式映射/迁移说明", text)
        if any(k in text.replace("*", "").replace("`", "") for k in NEGATIVE_CTX):
            return Hit(filename, line_no, "OK-NEGATIVE", "旧三值作为反例出现（应被拒绝）", text)
        if editable:
            return Hit(filename, line_no, "NEEDS_CHANGE", "旧三值出现在可编辑文件的规范性上下文", text)
        if report_only:
            return Hit(filename, line_no, "REPORT", "旧三值出现在他人/范围外文件（只报告）", text)
        return None

    # ---------- A2. "闭合三值/闭合枚举" 的陈旧表述 ----------
    norm = text.replace("*", "").replace("`", "")
    if any(k in norm for k in ("闭合三值", "三值闭合", "闭合枚举", "闭合 enum", "三值 enum")):
        if "任务族" in norm:
            return Hit(filename, line_no, "OK", "「任务族三值闭合」是**新**口径的正确表述", text)
        # 描述"由旧值改为新值"、映射表、历史行、登记/收口记录 —— 不算陈旧断言
        if (_is_history_section(heading) or text.lstrip().startswith("| 2026-")
                or any(k in norm for k in ("改为", "→", "修订", "变更", "迁移", "旧值", "旧三值",
                                           "旧", "原闭合", "收紧", "收口", "取代"))):
            return Hit(filename, line_no, "OK-HISTORICAL", "描述历史变更/映射，不是当前口径断言", text)
        status = "NEEDS_CHANGE" if editable else "REPORT"
        return Hit(filename, line_no, status, "仍按旧的闭合三值描述 task_type（现为任务族 + n_classes）", text)

    # ---------- B. chance 字面量 ----------
    lower = text
    has_chance_ctx = any(k.lower() in lower.lower() for k in CHANCE_CTX)
    # 精确匹配 0.5：排除 0.52 / 0.58 / 0.5488 等"以 0.5 开头"的数字
    has_literal = bool(re.search(r"0\.5(?!\d)|50%|1/K|1/k", text))
    if not (has_chance_ctx and has_literal):
        return None

    if _is_history_section(heading) or text.lstrip().startswith("| 2026-"):
        return Hit(filename, line_no, "OK-HISTORICAL", "历史记录中的旧字面量", text)
    if any(k in text.replace("*", "").replace("`", "") for k in NEGATIVE_CTX):
        return Hit(filename, line_no, "OK-NEGATIVE", "反例/负向自检中的字面量（说明必须失败）", text)
    if any(k in text for k in ("R-21", "OIRD", "R-36")) or (("R-" in text) and ("文献" in text or "论文" in text)):
        return Hit(filename, line_no, "OK-LITERATURE", "引用文献的外部数字，不是本项目的 chance 常量", text)
    if any(k in text for k in ("偶然一致", "偶然率")) and ("50%" in text):
        return Hit(filename, line_no, "OK-CONDITIONAL-K2",
                   "同伴答案空间 = blocking_binary/v1（2 值），50% 是 K=2 特例（15a §4.2）", text)
    if any(k in text for k in ("写死", "已知跨文档冲突", "仍待办")) and not editable:
        return Hit(filename, line_no, "REPORT", "已知陈旧状态/待办说明（owner 修）", text)
    if "1/K" in text or "1/k" in text:
        return Hit(filename, line_no, "OK", "K 依赖：chance = 1/K（K=2 时恰 0.5）", text)
    if any(k in text for k in K_INDEPENDENT):
        return Hit(filename, line_no, "OK", "K 无关常量：该指标 chance 不随 K 变（见判据表）", text)
    if filename == "12a-metrics-impl-spec.md" and (re.search(r"\bF\d+\b", text) or '"expect"' in text):
        return Hit(filename, line_no, "OK-TESTVECTOR", "12a 的测试向量期望值，不是 chance 常量", text)
    if filename == "02-core-contract.md" and '"chance_level": 0.5' in text:
        return Hit(filename, line_no, "OK-EXAMPLE", "02 §6.4 示例：goal/report 的 n_classes=2，故 chance=0.5 正确", text)
    if any(k in norm for k in ("K=2 时", "K = 2 时", "仅当 K=2", "K=2 即", "二分类（K=2", "K=2 恰")):
        return Hit(filename, line_no, "OK", "显式限定为 K=2 的特例", text)
    return Hit(filename, line_no, report_status,
               "chance 字面量缺少 K 依据（应写 1/K 或标注 K 无关依据）" if editable
               else "chance 字面量出现在他人/范围外文件（只报告）", text)


def scan(files: list[str] | None = None) -> list[Hit]:
    hits: list[Hit] = []
    names = files or sorted(p.name for p in DOCS.glob("*.md"))
    for name in names:
        if name in SKIP:
            continue
        path = DOCS / name
        if not path.is_file():
            continue
        heading = ""
        for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            h = _heading(raw)
            if h:
                heading = h
            hit = classify(name, i, raw.rstrip(), heading)
            if hit:
                hits.append(hit)
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="任务族化后的 chance/K 字面量检查（t13）")
    parser.add_argument("--list", action="store_true", help="打印全部命中（默认只打印问题）")
    parser.add_argument("--strict", action="store_true", help="REPORT 也视为失败")
    parser.add_argument("--files", nargs="*", default=None, help="只扫描这些文件名")
    args = parser.parse_args(argv)

    if not DOCS.is_dir():
        print(f"INPUT ERROR: 找不到 {DOCS}", file=sys.stderr)
        return 2

    hits = scan(args.files)
    problems = [h for h in hits if h.status == "NEEDS_CHANGE"]
    reports = [h for h in hits if h.status == "REPORT"]

    print(f"扫描：{DOCS}（可编辑 {sorted(EDITABLE)}；只报告 {sorted(REPORT_ONLY)}）")
    print(f"命中 {len(hits)} 行：OK {sum(1 for h in hits if h.status.startswith('OK'))} / "
          f"REPORT {len(reports)} / NEEDS_CHANGE {len(problems)}\n")

    shown = hits if args.list else problems + reports
    for h in shown:
        print(h.fmt())

    if problems:
        print(f"\nFAIL：{len(problems)} 处需改（可编辑文件）")
        return 1
    if reports:
        print(f"\nPASS（可编辑文件无 NEEDS_CHANGE）；但仍有 {len(reports)} 处 REPORT 待 owner 修"
              + ("（--strict 下算失败）" if args.strict else ""))
        return 1 if args.strict else 0
    print("\nPASS：旧三值/chance 字面量全部有正确依据")
    return 0


if __name__ == "__main__":
    sys.exit(main())
