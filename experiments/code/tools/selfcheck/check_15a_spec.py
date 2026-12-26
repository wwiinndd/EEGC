#!/usr/bin/env python3
"""自检：docs/analagent/15a-protocol-spec.md 的结构与关键内容是否齐全。

用途：提交 t2 前的一次机械核对（不是规范的一部分）。退出码 0 = 全过。
"""
import re
import sys

PATH = "docs/analagent/15a-protocol-spec.md"
text = open(PATH, encoding="utf8").read()
lines = text.split("\n")
failures = []


def need(cond, msg):
    if not cond:
        failures.append(msg)


# 1) 章节齐全
for h in ["## 0.", "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.",
          "## 7.", "## 8.", "## 9.", "## 10.", "## 11."]:
    need(any(l.startswith(h) for l in lines), f"缺章节 {h}")

# 2) 信息流表：18 行 + 行程/计入 token 两列
rows = re.findall(r"^\| \*\*I-(\d{2})\*\*", text, re.M)
need(len(rows) == 18, f"信息流表行数 {len(rows)} != 18")
need("`F→P`" in text and "`F→O`" in text and "`P`" in text, "行程取值未定义")
need("计入 token" in text, "缺「计入 token」列")

# 3) 同伴答案：离散可比 + 50% 扣除 + 均匀注入
for key in ["定义 4.1", "定义 4.2", "定义 4.3", "性质 4.1", "定义 4.4", "定义 4.5", "定义 4.6"]:
    need(key in text, f"缺 {key}")
need("a_i^(so) ∈ {a_j}" in text or "∈ {a_j}" in text, "缺 R-29 的 ∈ 前提")
need("n_flip/2" in text or "n_flip/K" in text, "缺 50% 的计数式扣除")
need("Uniform" in text, "缺均匀注入（50% 的来源）")

# 4) 三道闸 + A3′ 四条 + P1–P4 + A4/A5/A6
for key in ["A1", "A2.1", "A2.2", "A2.3", "A3.a", "A3′.1", "A3′.2", "A3′.3", "A3′.4",
            "P1", "P2", "P3", "P4", "A4.1", "A4.7", "A5", "A6"]:
    need(key in text, f"缺断言 {key}")
need("tolerance_above_cap" in text, "缺容差上界的失败码")
need("min(32" in text and "min(64" in text, "缺容差硬上界")

# 5) few-shot 不对称与比较作用域
for key in ["fewshot_RF", "fewshot_L_sensitivity", "three_arm_main"]:
    need(key in text, f"缺 comparison_scope 取值 {key}")
need("arm_L_not_zero_shot" in text, "缺臂 L 零样本断言")

# 6) 检查脚本规格
for key in ["check_token_gates.py", "--run-dir", "--json", "退出码", "测试矩阵"]:
    need(key in text, f"缺检查脚本要素 {key}")

# 7) schema 规格五件
for key in ["knowledge_supply/v2", "supply_ledger/v1", "predictions_summary/v1",
            "review_view/v1", "peer_answer/v1", "demo_pack/v1"]:
    need(key in text, f"缺 schema {key}")

# 8) Markdown 表格列数一致
bad, block = [], []
for i, l in enumerate(lines, 1):
    if l.startswith("|"):
        block.append((i, l))
    else:
        if block:
            counts = {len(x.split("|")) for _, x in block}
            if len(counts) > 1:
                bad.append((block[0][0], block[-1][0], sorted(counts)))
            block = []
need(not bad, f"表格列数不一致: {bad}")

# 9) 两条路径引用必须真实存在
import os
for dep in ["docs/analagent/15-experiment-design.md", "docs/analagent/08a-arms.md",
            "docs/analagent/08-eval.md", "docs/analagent/03-trace.md"]:
    need(os.path.exists(dep), f"上游文件不存在 {dep}")

# 10) t17 表述类：§5.6 四档 / §5.7.3 三类分列 / A1.content 强度口径 / 行号纪律
tiers = ["完全拦住", "部分拦住", "已声明不挡", "不适用"]
sec56 = text[text.find("### 5.6 "):text.find("### 5.7 ")]
for tier in tiers:
    need(tier in sec56, f"§5.6 缺档位 {tier}")
bad_strength = []
for line in sec56.splitlines():
    if not line.startswith("|"):
        continue
    cells = [c.strip() for c in line.strip("|").split("|")]
    if len(cells) < 4 or cells[0].startswith("绕过手法") or set(cells[0]) <= set("- "):
        continue
    conclusion = cells[-1].lstrip("* ").strip()
    if not any(conclusion.startswith(tier) for tier in tiers):
        bad_strength.append(conclusion[:40])
need(not bad_strength, f"§5.6 存在未用四档标注的行: {bad_strength[:3]}")

sec573 = text[text.find("#### 5.7.3 "):text.find("#### 5.7.4 ")]
for label in ["真配对", "原理性 waiver", "暂缺 gap"]:
    need(label in sec573, f"§5.7.3 缺分类 {label}")

need("`A1.content` = 单臂偏离检测" in text, "缺 A1.content 的全局强度口径（§5.3 第 4 条）")
need("强度 = 单臂偏离检测" in text, "§12-R12 未写 A1.content 强度")

body_without_changelog = text[:text.find("## 11. 变更记录")]
import re as _re
hard = _re.findall(r"15a:\d+|第\s*\d+\s*行", body_without_changelog)
need(not hard, f"正文仍含硬编码行号引用: {hard[:3]}")

if failures:
    print("FAIL")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print(f"PASS  {PATH}: {text.count(chr(10))} 行（wc -l 口径） / {len(text)} 字符；"
      f"信息流 {len(rows)} 行；表格一致；关键断言与 schema 均在位")
