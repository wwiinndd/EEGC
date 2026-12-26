# 全文内容核查 + 引用核验报告（2026-11-26）

> 执行者：独立 session（lead），工作目录 `/home/argonaut/WeeklyRepo`，`.venv/bin/python`。
> 任务书：[`notes/task-fulltext-audit-2026-11-26.md`](task-fulltext-audit-2026-11-26.md)。
> 机器可读结果：[`runs/exp-fulltext-audit-20261126/audit.json`](../runs/exp-fulltext-audit-20261126/audit.json)。
> **写操作仅限** `runs/exp-fulltext-audit-20261126/` 与本文件；`paper/`、`refs/`、`bib`、台账一个字节未改
> （输入快照 hash 见 §1）。`make` 会按既有规则重生成 `zh/sections/*.tex`，已实测 md2tex 幂等、内容不变。

---

## 0. 结论摘要

- **构建**：`make -C paper/paper1 all` 退出码 0。中文 **25 页**、英文 **14 页**；两版均 **0 个 LaTeX error、0 个 undefined、0 个 `??`**。
  英文有 4 个同名 `\label{sec:qual}`（其中 3 个重复定义；未引用，故不产生 `??`）；中文有 **7 个缺字**（κ、⁴、⁶、⁹），是本次唯一的渲染级 P1。
- **引用门禁**：`.venv/bin/python tools/check_refs.py` **PASS，0 error、0 WARN**；`refs/inbox/` **空**（0 文件）。
- **引用核验**：`refs/INDEX.md` 62 条、bib 57 条；正文/表格共 **111 条 `\cite` 命令、51 个不同 key**，全部命中 bib。
  51 条被引条目 **硬失败 0**（bib 存在、r-id 与 INDEX 一致、`file` 存在、PDF 题名/一作匹配、台账有行且含文件名、引用位置可解释）；
  **元数据 WARN 3 条**：R-64（台账 venue 写成 TNSRE）、R-55（bib 2019 vs 台账 2017）、R-85（bib 2021 vs 文件名 2026）。
- **内容**：**P0 = 0；P1 = 7；P2 = 15**。
  P1 集中在：中文 PDF 缺字（数值/符号被吞）、表 8 的 TUEV 协议数字与表 6/表 9 不一致、`recall 范围最宽` 判断错误、
  数据集引用缺失（R-69/R-71/R-72 有 bib 但从未被引）、R-64 台账 venue、BCIC「零样本」与转导口径冲突、中文作者占位。
- **英文不完整**：属既定状态（正文只有 §3 是完整正文；§4 只有表输入，其余为空壳；附录另有少量脚手架文字），**按要求不判错**，现状见 §8。

### 总览数字

| 指标 | 数值 |
|---|---:|
| `refs/INDEX.md` 条目 / 本地 PDF | 62 / 62 |
| bib 条目 / 被引不同 key | 57 / 51 |
| `\cite` 命令（中文 / 英文 / 合计） | 77 / 34 / 111 |
| 引用硬失败 / 元数据 WARN | 0 / 3 |
| 内容问题 P0 / P1 / P2 | 0 / 7 / 15 |
| 中文 PDF 页数 / 英文 PDF 页数 | 25 / 14 |
| LaTeX error / undefined / `??` | 0 / 0 / 0 |
| check_refs | PASS（0 WARN） |
| `refs/inbox/` 文件数 | 0 |

---

## 1. 输入快照与合规

| 输入 | sha256 |
|---|---|
| `paper/paper1/zh/draft.md` | `b85baf3b1cbbc73fa81eb74c1b4dff0eb55ebcdff6abce373761a7d5aa10a4a8` |
| `paper/paper1/bib/refs.bib` | `549689a6fa60de251b20232fab2e948f5f9c49781d2bb2e4a579ce11caf5fb95` |
| `refs/INDEX.md` | `e403e6b5b34ff83f5518086c9bff5db525d66e2d173bab1a301dfb1ed999be9f` |
| `docs/analagent/10-citation-ledger.md` | `75157359b553b9a1684aef0d046693a49da315a8768fff5fa5ebdd2d834e8e95` |

- 审计中与收尾时两次计算四个 hash 一致，未观察到并行修改。
- 仓库在本 session 开始前已是 dirty 状态（`git status` 有 900+ 条既有改动）。本 session **没有修改** `paper/`、`refs/`、bib、台账；
  新增文件只有 `runs/exp-fulltext-audit-20261126/`（含 `audit.json`、`pdftext/`）与 `notes/fulltext-audit-2026-11-26.md`。
- 为满足验收跑了 `make -C paper/paper1 clean && make -C paper/paper1 all`：`build/` 已被 `paper/.gitignore` 忽略；
  `make zh` 会调用 `scripts/md2tex.py` 从 `draft.md` 重生成 `zh/sections/*.tex`。已单独验证 md2tex **幂等**
  （重跑前后 7 个 section 文件 sha256 完全一致），因此没有产生内容变化。

## 2. 构建与门禁

### 2.1 构建结果

| 项 | 中文 | 英文 |
|---|---:|---:|
| 命令 | `make -C paper/paper1 all` | 同左 |
| 退出码 | 0 | 0 |
| PDF | `paper/paper1/build/zh/main.pdf` | `paper/paper1/build/en/main.pdf` |
| 页数 | **25** | **14** |
| `^!` error | 0 | 0 |
| undefined | 0 | 0 |
| `??`（PDF 文本） | 0 | 0 |
| Overfull | 2 | 3 |
| Underfull | 1 | 1 |
| Missing character | **7** | 0 |
| multiply-defined label | 0 | `sec:qual` ×4 |

- 中文缺字明细：κ(U+03BA) ×1、⁴(U+2074) ×2、⁶(U+2076) ×3、⁹(U+2079) ×1。
  PDF 实际文本出现 `九项任务的 � 在.447`、`2.2×10�–1.4×10�`，属 P1（A-01）。
- Overfull：中文 2 处（§2.1 段落 1.8 pt、§4.3 段落 27.2 pt），英文 3 处（表 8 单元格 2.7/4.3 pt、一处 vbox 99.7 pt）。
  均为版面类，按任务书可留到排版阶段，不计入 P0/P1/P2。
- 英文 multiply-defined：`en/sections/04-experimental-setup.tex` 有 4 个同名 `\subsection{Qualitative Analysis}` 和 4 个 `\label{sec:qual}`；当前无人引用，故无 `??`，记 P2（B-01）。

### 2.2 `check_refs.py`

```text
bib entries: 57（1 篇论文）；被引用的 tex: 14
...
PASS: 所有被引文献都有本地原文 + ledger 登记 + bib 字段。
```

- 退出码 0，**0 error、0 WARN**；`refs/inbox/` 为空，门禁不再红。
- 另：`check_refs.py` 只检查被引条目；6 条 bib 条目从未被引（见 §9），其中 3 条是数据集文献，构成 P1（A-04）。

## 3. 引用总览与判定口径

- **硬失败（FAIL）**：bib 缺失 / r-id 与 INDEX 冲突 / `file` 不存在或文件名不含 r-id / PDF 题名或一作不符 / 台账无行或无文件名。
- **WARN**：题名/一作/年份之外可解释的元数据不一致（venue、early-access 年、快照年）。
- 结果：**PASS 48、WARN 3、FAIL 0**。
- 51/51 的 `file` 与 INDEX 文件名逐字一致；51/51 台账都有 R-id 行且行内/文内出现文件名；
  PDF 题名/一作 51/51 匹配（题名比对按大小写、连字符、全半角归一化）。
- 年份有 10 条未印在前两页（`未印`），按 bib 的 venue/DOI 字段核对；其中 R-55、R-85 另有跨来源年份不一致（WARN）。

## 4. 引用逐条表

> 列说明：`bib/INDEX` = key 能解析、r-id 与 INDEX 一致、INDEX 文件名与 bib `file` 一致；
> `台账` = 有 R-id 行且出现文件名；`题名/一作/年份` 为前两页比对；`引用位置` 为中文稿 §/表 + 英文稿位置。

| R-id | key | 本地 PDF | bib/INDEX | 台账 | 引用位置 | 题名/一作/年份 | 状态 |
|---|---|---|---|---|---|---|---|
| R-01 | `wang2026neuroweaver` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-03 | `zhao2026automi` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-05 | `higashionna2026agentic` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-08 | `zhao2026eegagent` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-15 | `abdou2026eegai` | ✓ | ✓ | ✓ | §2、§4 | ✓/✓/✓ | **PASS** |
| R-16 | `jiang2025neurolm` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-19 | `chevallier2024moabb` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-20 | `benaroch2022prior` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-22 | `gennatas2020eaml` | ✓ | ✓ | ✓ | §2 | ✓/✓/未印 | **PASS** |
| R-35 | `barbaste2025rethinking` | ✓ | ✓ | ✓ | §2 | ✓/✓/未印 | **PASS** |
| R-36 | `ghaffarzadeh2025llm` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-43 | `pfurtscheller1999erd` | ✓ | ✓ | ✓ | §1、§4 | ✓/✓/✓ | **PASS** |
| R-44 | `pfurtscheller2006mu` | ✓ | ✓ | ✓ | EN§3、§3 | ✓/✓/✓ | **PASS** |
| R-45 | `ang2008fbcsp` | ✓ | ✓ | ✓ | §1、§2、§4 | ✓/✓/✓ | **PASS** |
| R-46 | `blankertz2008optimizing` | ✓ | ✓ | ✓ | EN§3、§1、§2、§3、§4 | ✓/✓/✓ | **PASS** |
| R-47 | `guo2017calibration` | ✓ | ✓ | ✓ | §4 | ✓/✓/✓ | **PASS** |
| R-48 | `chen2026unintfm` | ✓ | ✓ | ✓ | EN§4、§2 | ✓/✓/✓ | **PASS** |
| R-49 | `jiang2024labram` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-50 | `yang2023biot` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-51 | `wang2024eegpt` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-52 | `wang2025cbramod` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-53 | `zhou2025csbrain` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-54 | `elouahidi2025reve` | ✓ | ✓ | ✓ | §2 | ✓/✓/✓ | **PASS** |
| R-55 | `zheng2017seed` | ✓ | ✓ | ✓ | EN§3、§1、§3 | ✓/✓/2019≠台账2017 | **WARN** |
| R-56 | `obeid2016tuh` | ✓ | ✓ | ✓ | EN表8、§1、§3 | ✓/✓/✓ | **PASS** |
| R-57 | `kostas2021bendr` | ✓ | ✓ | ✓ | §1 | ✓/✓/✓ | **PASS** |
| R-58 | `demir2022eegnext` | ✓ | ✓ | ✓ | §1 | ✓/✓/✓ | **PASS** |
| R-59 | `lu2024aiscientist` | ✓ | ✓ | ✓ | §1 | ✓/✓/✓ | **PASS** |
| R-60 | `bran2023chemcrow` | ✓ | ✓ | ✓ | §1 | ✓/✓/✓ | **PASS** |
| R-61 | `yang2024sweagent` | ✓ | ✓ | ✓ | §1 | ✓/✓/✓ | **PASS** |
| R-62 | `congedo2017riemannian` | ✓ | ✓ | ✓ | EN§3、§1、§2、§3、§4 | ✓/✓/✓ | **PASS** |
| R-63 | `cui2023neurogpt` | ✓ | ✓ | ✓ | §1 | ✓/✓/未印 | **PASS** |
| R-64 | `he2020euclidean` | ✓ | ✓ | ✓ | EN§3、§3 | ✓/✓/未印 | **WARN** |
| R-65 | `pedregosa2011sklearn` | ✓ | ✓ | ✓ | EN§3、§3 | ✓/✓/✓ | **PASS** |
| R-66 | `chapman2025sleepbands` | ✓ | ✓ | ✓ | EN§3、§3 | ✓/✓/✓ | **PASS** |
| R-67 | `gramfort2013mne` | ✓ | ✓ | ✓ | EN§3、§3 | ✓/✓/✓ | **PASS** |
| R-68 | `sun2016coral` | ✓ | ✓ | ✓ | EN§3 | ✓/✓/未印 | **PASS** |
| R-70 | `vandijk2022tdbrain` | ✓ | ✓ | ✓ | EN表8、§3 | ✓/✓/✓ | **PASS** |
| R-73 | `vonweltin2018slowing` | ✓ | ✓ | ✓ | EN表8、§3 | ✓/✓/未印 | **PASS** |
| R-74 | `lawhern2018eegnet` | ✓ | ✓ | ✓ | EN表3、EN表4、EN表5、§2、表3、表4、表5 | ✓/✓/✓ | **PASS** |
| R-75 | `schirrmeister2017eegcnn` | ✓ | ✓ | ✓ | §2 | ✓/✓/未印 | **PASS** |
| R-76 | `yang2023contrawr` | ✓ | ✓ | ✓ | EN表3、EN表4、EN表5、表3、表4、表5 | ✓/✓/未印 | **PASS** |
| R-77 | `efron1979bootstrap` | ✓ | ✓ | ✓ | §4 | ✓/✓/✓ | **PASS** |
| R-78 | `grandini2020metrics` | ✓ | ✓ | ✓ | §4 | ✓/✓/✓ | **PASS** |
| R-79 | `viera2005kappa` | ✓ | ✓ | ✓ | §4 | ✓/✓/✓ | **PASS** |
| R-80 | `song2021sttransformer` | ✓ | ✓ | ✓ | EN表3、EN表4、EN表5、表3、表4、表5 | ✓/✓/✓ | **PASS** |
| R-81 | `song2023eegconformer` | ✓ | ✓ | ✓ | EN表3、EN表4、EN表5、表3、表4、表5 | ✓/✓/✓ | **PASS** |
| R-82 | `hanley1982roc` | ✓ | ✓ | ✓ | §4 | ✓/✓/✓ | **PASS** |
| R-83 | `li2022ffcl` | ✓ | ✓ | ✓ | EN表3、EN表4、EN表5、表3、表4、表5 | ✓/✓/✓ | **PASS** |
| R-84 | `jing2023sparcnet` | ✓ | ✓ | ✓ | EN表3、EN表4、EN表5、表3、表4、表5 | ✓/✓/✓ | **PASS** |
| R-85 | `physionet2026hmc` | ✓ | ✓ | ✓ | EN表8、附录 | ✓/✓/2021≠文件名2026 | **WARN** |

**WARN 明细**

- **R-64**：bib/PDF 一致（IEEE TBME 67(2):399–410, 2020；PDF 是 arXiv:1808.05464v2），但台账第 1560 行仍写 **IEEE TNSRE 2020** → A-05。
- **R-55**：PDF 题名/一作 Zheng 一致；bib `year=2019`（IEEE TAFFC 10(3):417–429），台账/文件名写 2017（early access）→ B-04。
- **R-85**：DOI `10.13026/t79q-fr32` 正确、附录表 8 已引用；bib `year=2021`，文件名/INDEX 用 2026（本地快照年），PDF 只有 Accessed 2026-11-26 → B-05。

## 5. 任务书 §2.5 重点复核

| 项 | 期望 | 实测 | 结论 |
|---|---|---|---|
| R-01 题名 | NeuroWeaver v4 实际题名 | bib 题名 = `NeuroWeaver: An Autonomous Evolutionary Agent for Exploring the Programmatic Space of EEG Analysis Pipelines`，与本地 PDF（arXiv:2602.13473v4）逐字一致；合作者 Wang/Yang/Liu 一致 | ✅ 已修好 |
| R-64 venue | IEEE TBME 67(2):399–410 | bib 正确；PDF 为 arXiv v2；**台账仍写 IEEE TNSRE 2020** | ⚠️ bib 已修，台账未修（P1） |
| R-80 合作者 | Jia, Xueyu / Xie, Longhan | bib `Song, Yonghao and Jia, Xueyu and Yang, Lie and Xie, Longhan`，与 PDF 首页一致 | ✅ |
| R-81–R-84 | 已入库；bib 与表格引用一致 | R-81 EEGConformer / R-82 Hanley / R-83 FFCL / R-84 SPaRCNet 均在 bib + INDEX + 台账；`tab_r1–r3` 的 `\cite` 与条目一一对应；PDF 题名/一作/年份匹配 | ✅（INDEX 的「被引用节」列仍显示 `—`，是索引过期，见 B-02） |
| R-85 HMC DOI | 10.13026/t79q-fr32，附录表 8 引用 | bib DOI 正确；中文附录表 8（`08-appendix.tex:27`）与英文 `tab_datasets.tex:18` 均有 `\cite{physionet2026hmc}` | ✅（年份口径见 B-05） |
| `refs/inbox/` | 清空 | 0 个文件；`check_refs.py` PASS | ✅ |

## 6. 内容核查明细

### 6.1 数字与表 3–9

**通过项（逐项复算）**

- 表 3 与正文 §4.3.1：TUAB .8461 vs REVE .8315 → 差 .0146（正文 .015）；TUEV .6737，Uni .6991 / CSBrain .6903 / REVE .6759（排名第 4、差距 .025）；SEED .7911 vs Uni .7337（差 .0574 → .057）。
- 表 4：TDBrain .8498 vs Uni .8369（.0129 → .013）；ADFTD .8099 vs BIOT .7763（.0336 → .034）；BCIC .5851 vs REVE .6396（.0545 → .055）。
- 表 5：Workload .7690 vs ContraWR .6755（.0935 → .094）；HMC .7334，REVE .7401 / CSBrain .7345（第 3、差 .0067 → .007）；TUSL .7625，CSBrain .8571 / Uni .7844（第 3、差 .0946 → .095）。
- 排名口径：5 项第一（TUAB/SEED/TDBrain/ADFTD/Workload）、6 项前二（+BCIC）、8 项前三（+HMC/TUSL）、最差第 4（TUEV）——与 §4.3.1 和摘要/结论一致。
- 表 6 与 `notes/metrics-full-2026-11-26.md` 逐项一致（BA/κ/macro-F1/recall/多数类占比；最大复现差 4.95e-5，远小于 3 位小数）。
- 表 7 与 metrics 补录一致（AUC/ECE；TUSL ECE 不可得，表内 `--` 并带脚注）。
- 成本：10.5 s（Zyma）–279.7 s（TUEV）、单折峰值 8.7 GB、CBraMod ≈480 A5000 GPU-h / CSBrain ≈404 A100 GPU-h / REVE 260 A100 GPU-h 均有 `notes/` 记录支撑。
- 参数量/节点数：线性臂 131–5,988（6 个数据集）、树集成 21,500–1.43×10⁶ 节点，与表 1 一致。

**发现的不一致**

- **A-02**：`recall 范围最宽的是 TUEV(.469–.896)` 错误——HMC .417–.884 宽 .467 > TUEV .427。
- **A-03**：表 8 的 TUEV 写 `83,932/29,421 窗 … 5 s`，但这两个数是官方 refine 的 **2 s@500 Hz** 口径；本文 TUEV 实际是 5 s@200 Hz 的 **112,237 窗（68,270/15,662/28,305）**，与表 6 的 `n=112,237`、表 9 的 `5 s` 冲突。
- **B-13**：表 6 TUAB `n=2,990` vs 表 8 `2,717+276=2,993`，差 3 条 recording 未说明。

### 6.2 摘要/结论与 4.3 排名

- 摘要「多数任务排名第一或前列」、结论「多数任务排名第一或前列，并在部分任务上明显领先」与 §4.3.1 的 5/6/8 统计一致。
- 结论点名的 TUEV/BCIC/TUSL 落后任务与表 3–5 一致（第 4/2/3）。
- **A-06**：BCIC 被写成「零样本跨被试」，但附录 §6 明确 EA+CORAL 使用全部被试无标签数据（转导），en/§3 也把 EA/CORAL 标为 transductive、与 zero-shot 分开报告——口径冲突，需改词。

### 6.3 交叉引用

- 中文 `\ref` 11 个目标、英文 `\ref`/`\cref`/`\eqref` 全部解析；两版 PDF **0 个 `??`**，日志 **0 个 undefined**。
- 表号核对：表 2 = 划分/评测；表 3–5 = 主结果；表 6–7 = 指标；表 8 = 数据集细节；表 9 = 预处理——与 aux 一致。
- 唯一标签问题是英文 4 个重复 `sec:qual`（B-01），以及未接入的 `tab_split.tex` 重复 `tab:split`（B-11）。

### 6.4 残留占位

| 位置 | 内容 | 判定 |
|---|---|---|
| `paper/paper1/zh/main.tex:35` | `\author{作者信息待定}`，PDF 标题页可见 | **P1（A-07）** |
| `paper/paper1/zh/**` | 无 `\todo` / `\needcite` 调用、无「待补/引用?/关键词一/Dummy」 | ✅ |
| 英文稿 | Author One/Two、`example.edu`、`Dummy abstract text`、`keyword one…` | 既定「英文未完成」状态，§8 |

### 6.5 术语

- ASA 在 §1 明确定义为「智能体信号分析（Agentic Signal Analysis，ASA）」；摘要/结论直接使用 ASA，可接受。
- 全文（中/英/摘要/关键词）**没有 iEEG**；无需按「展望例外」处理。
- `plan / 规则 / 候选空间 / 冻结` 用法一致；无「候选空间」与「搜索空间」混用导致的矛盾。
- 小问题：`eeg分析` 小写（B-07）。

### 6.6 重复

- 4.3.1 与 4.3.2 都逐数据集复述同一批 BA 数字（B-14），属轻度冗余，不影响一致性；建议 4.3.2 只保留 κ/macro-F1/recall/AUC/ECE。
- 摘要/结论与 4.3 是正常的首尾呼应，未发现互相矛盾的数字。

## 7. 问题清单（P0 / P1 / P2）

### P0 · 阻断投稿（0 条）

无。两版都能编译，引用门禁 PASS，所有被引 key 都能解析。

### P1 · 必须修（7 条）

#### A-01 · 中文 PDF 缺字：κ/上标 ⁴⁶⁹ 被丢弃

- **位置**：`paper/paper1/zh/draft.md:228,241,245（生成后 paper/paper1/zh/sections/04-experimental-setup.tex:102,110,119）`
- **问题**：zh/main.log 有 7 条 Missing character：κ(U+03BA) 与 ⁴/⁶/⁹；PDF 实际渲染为「九项任务的 � 在.447」「2.2×10�–1.4×10�」，数值含义受损。
- **修法**：把裸 Unicode 改为数学模式：κ→$\kappa$，10⁴/10⁶/10⁹→$10^{4}$/$10^{6}$/$10^{9}$（或改用 \textsuperscript）。

#### A-02 · 「recall 范围最宽的是 TUEV」错误

- **位置**：`paper/paper1/zh/sections/04-experimental-setup.tex:98（源 paper/paper1/zh/draft.md:224）`
- **问题**：TUEV .469–.896 宽 .427；HMC .417–.884 宽 .467，HMC 才是最宽。同句后半「最小 recall 最低的是 HMC(.417)」正确，前后自相矛盾。
- **修法**：改为「recall 范围最宽的是 HMC（.417–.884），最小 recall 最低的也是 HMC（.417）」。

#### A-03 · 表 8 的 TUEV 规模/协议与表 6、表 9 不一致

- **位置**：`paper/paper1/zh/sections/08-appendix.tex:21；paper/paper1/en/tables/tab_datasets.tex:12；对照 paper/paper1/zh/tables/tab_metrics.tex:12`
- **问题**：表 8 写 TUEV「83,932/29,421 窗…5 s」，但 83,932/29,421 是官方 refine 的 2 s@500 Hz 口径；本文 TUEV 实际用 5 s@200 Hz 协议，窗口数为 68,270/15,662/28,305，合计 112,237（=表 6 的 n），预处理表也写 5 s。
- **修法**：表 8 改为「112,237 窗（68,270/15,662/28,305）；16 双极 5 s」；若保留官方 refine 数，需另起一列并标注 2 s@500 Hz。

#### A-04 · 数据集引用缺失：表 8/表 1 未引 BCIC、ADFTD、Zyma/Workload（bib 有 R-69/R-71/R-72 却从未被引）

- **位置**：`paper/paper1/zh/sections/08-appendix.tex:20-28（SEED:22, ADFTD:24, BCIC:25, Workload:26）；paper/paper1/en/tables/tab_datasets.tex:13,15,16,17；paper/paper1/zh/sections/03-method.tex:91-99`
- **问题**：任务要求数据集引在表 8。当前表 8 只有 TUAB/TUEV、TDBrain、HMC、TUSL 有 \cite；SEED、ADFTD、BCIC-IV-2a、Workload 四行无引用。bib 中 brunner2008bcic(R-69)、miltiadous2023adftd(R-71)、zyma2019mentalarithmetic(R-72) 因此成为从未被引的条目。
- **修法**：在表 8 对应行补 \cite{brunner2008bcic}、\cite{miltiadous2023adftd}、\cite{zyma2019mentalarithmetic}、\cite{zheng2017seed}（SEED 可继续用 R-55）；表 1 的 Zyma/BCIC/SEED/ADFTD/HMC 行同步补。

#### A-05 · 台账 R-64 venue 仍是 IEEE TNSRE（应为 IEEE TBME 67(2):399–410）

- **位置**：`docs/analagent/10-citation-ledger.md:1560`
- **问题**：bib 与 PDF 均为 IEEE Transactions on Biomedical Engineering 67(2):399–410, 2020；台账写「IEEE TNSRE 2020」。任务书特别点名要复核此项。
- **修法**：台账该行改为「IEEE TBME 67(2):399–410, 2020；arXiv:1808.05464」。

#### A-06 · BCIC 被称「零样本跨被试」，但正文/附录实际是转导（用目标被试无标签数据）

- **位置**：`paper/paper1/zh/sections/00-abstract.tex:2；paper/paper1/zh/sections/07-conclusion.tex:6；对照 paper/paper1/zh/sections/08-appendix.tex:59 与 paper/paper1/zh/sections/04-experimental-setup.tex:23`
- **问题**：附录写明 BCIC 用 EA+CORAL、EA 统计量取自全部被试与 session 的无标签数据，属 transductive；en/§3 也明确把 EA/逐被试 z/CORAL 标为 transductive，与 zero-shot 分开报告。摘要/结论把它写成「零样本跨被试」会误导审稿人。
- **修法**：统一为「无标签/转导跨被试（EA+CORAL）」；若强调 zero-shot，需另报一个不用目标被试统计量的版本（目前没有该数字）。

#### A-07 · 中文稿残留占位：作者信息待定

- **位置**：`paper/paper1/zh/main.tex:35（渲染在 PDF 标题页）`
- **问题**：PDF 第 1 页显示「作者信息待定」；这是投稿前必须替换的占位，不属于既定英文未完成状态。
- **修法**：填作者/单位/通讯；若需匿名评审，改为 Anonymous submission 或按会议模板处理。


### P2 · 建议修（15 条）

#### B-01 · 英文稿同名 \label{sec:qual} ×4（3 个重复定义），产生 multiply-defined 警告

- **位置**：`paper/paper1/en/sections/04-experimental-setup.tex:19,22,25,28`
- **问题**：en/main.log 有 3 条 Label sec:qual multiply defined（另 3 条 @cref），共 4 个同名 \subsection{Qualitative Analysis}；当前无人 \ref 它，所以未出现 ??，但会污染日志并妨碍后续补写。
- **修法**：保留一个 \label{sec:qual}，其余删除或改成 sec:qual-2/3/4；这 4 个占位小节也应在英文补写时合并。

#### B-02 · refs/INDEX.md 的「被引用节」列对 R-81–R-84 过期

- **位置**：`refs/INDEX.md:67-70`
- **问题**：R-81–R-84 已在 zh/en 的 tab_r1–tab_r3 中被 \cite，但 INDEX 仍显示「—」；R-85 只登记了 tab_datasets.tex，未反映 zh 附录引用。INDEX 由 tools/build_ref_index.py 生成，当前是表格更新前的快照。
- **修法**：重新运行 python3 tools/build_ref_index.py，并确认 R-81–R-84 行变为 tab_r1.tex, tab_r2.tex, tab_r3.tex。

#### B-03 · 附录「493 个 run 目录」等统计已过期

- **位置**：`paper/paper1/zh/sections/08-appendix.tex:65`
- **问题**：实测 runs/ 下 554 个目录；runs/INDEX.md 记 549 个 run（2026-11-19）。235/77/158 与 7.83/10.55 h 来自 notes/total-runtime-2026-11-17.md，之后新增 run 未计入。208 个 EXP 目录当前仍成立。
- **修法**：更新为「截至 2026-11-26：554 个 run 目录（runs/INDEX 登记 549），…」或给统计加日期限定；重跑耗时合计脚本。

#### B-04 · R-55 年份 bib 与台账/文件名不一致

- **位置**：`docs/analagent/10-citation-ledger.md:1547；paper/paper1/bib/refs.bib（zheng2017seed）`
- **问题**：bib year=2019（IEEE TAFFC 10(3):417–429）；台账行与文件名写 2017（early access），PDF 首页是 2016 arXiv 版。三处年份口径没有说明。
- **修法**：统一为 2019，并在台账注「early access 2017」；或三处都改 2017 并说明引用的是 early-access 版。

#### B-05 · R-85 年份三处不一致

- **位置**：`paper/paper1/bib/refs.bib（physionet2026hmc）；refs/INDEX.md:71；paper/paper1/zh/sections/08-appendix.tex:27`
- **问题**：bib year=2021（HMC 数据集发布），文件名/INDEX 用 2026（本地快照年），PDF 只有 Accessed 2026-11-26，无出版年。
- **修法**：bib 保持 2021（数据集版），在 note 写「snapshot accessed 2026-11-26」；INDEX 文件名可保留快照年，但台账补一句说明。

#### B-06 · 表 3–5 的预训练基线行未附 \cite；CNN-Transformer 全文无出处

- **位置**：`paper/paper1/zh/tables/tab_r1.tex:15,22-32（tab_r2/r3 同构）；paper/paper1/en/tables/tab_r1.tex:15`
- **问题**：SPaRCNet/EEGNet/EEGConformer/FFCL/ST-Transformer/ContraWR 行有 \cite；NeuroLM-XL、EEGPT、Uni-NTFM、BIOT、LaBraM、CBraMod、CSBrain、REVE 行没有。这些文献虽在 §2.1 有引用，但表格无法逐行溯源。CNN-Transformer 在全文与 bib 中都没有出处。
- **修法**：给预训练基线行补对应 \cite（R-16/R-51/R-48/R-50/R-49/R-52/R-53/R-54）；CNN-Transformer 补原始文献或明确标为「内部实现/无公开出处」。

#### B-07 · 「eeg分析」大小写/空格错误

- **位置**：`paper/paper1/zh/sections/01-introduction.tex:6（源 draft.md:28）`
- **问题**：句首写「eeg分析通常使用…」，与全文 EEG 大写不一致。
- **修法**：改为「EEG 分析通常使用…」。

#### B-08 · 引言贡献列表被压成正文内联编号

- **位置**：`paper/paper1/zh/sections/01-introduction.tex:6-14（源 draft.md:29-37）`
- **问题**：md2tex 把「1 我们…」到「5 我们…」渲染为正文段落而非 enumerate；第 1 条与「具体的我们有以下贡献：」同段，PDF 里可读性差。
- **修法**：在 draft.md 用 `- ` 列表或显式 `1.` 列表，让 md2tex 生成 enumerate；或直接改写为 (1)…(5) 的编号段落。

#### B-09 · 摘要「万级树节点」与结论「万级到百万级节点」不一致

- **位置**：`paper/paper1/zh/sections/00-abstract.tex:2；对照 paper/paper1/zh/sections/07-conclusion.tex:6 与 paper/paper1/zh/sections/04-experimental-setup.tex:110`
- **问题**：树集成臂实际为 21,500–1.43×10⁶ 节点，摘要写「万级树节点」漏掉 TUEV 的百万级节点。
- **修法**：摘要改为「万级到百万级树节点」，与结论/4.4 一致。

#### B-10 · 附录用台账编号 R-62/R-64/R-68 代替 \cite；中文稿 CORAL 无正式引用

- **位置**：`paper/paper1/zh/sections/08-appendix.tex:59；paper/paper1/zh/sections/03-method.tex:30`
- **问题**：PDF 读者看不到 R-62/R-64/R-68 指向哪篇文献；中文方法节只引了 congedo/he/blankertz，没有引 sun2016coral（英文 §3 有）。
- **修法**：改为 \cite{congedo2017riemannian}、\cite{he2020euclidean}、\cite{sun2016coral}；在中文 3.2 的 EA/CORAL 句补 \cite{sun2016coral}。

#### B-11 · en/tables/tab_split.tex 未被 main.tex 接入，且与 BCIC 转导状态冲突

- **位置**：`paper/paper1/en/tables/tab_split.tex:11,30-31；paper/paper1/en/main.tex（未 \input）`
- **问题**：文件重复定义 \label{tab:split}（与 tab_data.tex 冲突）；脚注说「the zero-shot number is always the main entry」，但 BCIC 主结果 .5851 恰是 EA+CORAL 转导版（§3 也把 BCIC 列为 transductive）。
- **修法**：决定保留 tab_data 还是 tab_split：删掉未用文件，或接入并把 BCIC 行改为「main entry = transductive」；同步修正脚注。

#### B-12 · 孤儿表文件 tab-dl.tex / tab_dl.tex 未接入任何 main.tex

- **位置**：`paper/paper1/zh/tables/tab-dl.tex；paper/paper1/en/tables/tab_dl.tex`
- **问题**：两份表都未被 \input，且其中「手工特征」是同划分臂、与主表最佳设置不可混用；留在源码里容易被误接入。
- **修法**：归档到 notes/ 或明确标注「未使用，勿接入」；若要报告冻结表示对照，应单独成节并解释口径。

#### B-13 · 表 6 的 TUAB n=2,990 与表 8 的 2,717+276=2,993 差 3 条

- **位置**：`paper/paper1/zh/tables/tab_metrics.tex:11；paper/paper1/zh/sections/08-appendix.tex:20；paper/paper1/en/tables/tab_datasets.tex:11`
- **问题**：两表相差 3 个 recording，正文未说明是否因缺标签/读取失败被丢弃。
- **修法**：核对后统一；若确有 3 条被排除，在表 8 或表 6 加脚注说明。

#### B-14 · 4.3.1 与 4.3.2 重复复述同一批 BA 数字

- **位置**：`paper/paper1/zh/sections/04-experimental-setup.tex:82,86,90（4.3.1）与 :98（4.3.2）`
- **问题**：两节都逐数据集列出 .846/.674/…；4.3.2 又重复 4.3.1 的 BA，读者会觉得冗余，且两处一旦改数容易不同步。
- **修法**：4.3.2 只保留 κ/macro-F1/recall/AUC/ECE，BA 用「见表 3–5」交叉引用；或反之。


#### B-15 · 同一数据集在表 1 叫 Zyma、在表 6/8 与正文叫 Workload

- **位置**：`paper/paper1/zh/sections/03-method.tex:94；paper/paper1/zh/tables/tab_metrics.tex:17；paper/paper1/zh/sections/08-appendix.tex:26；paper/paper1/zh/sections/04-experimental-setup.tex:90,119`
- **问题**：表 1（分析方案）与 4.4 成本段用「Zyma」，表 6 指标表、表 8 数据集细节与 4.3.1 用「Workload」；二者指同一批 Zyma 2019 心算数据（metrics 补录里记作 Zyma）。读者无法确定是否两个数据集。
- **修法**：首次出现时写「Workload（Zyma 心算数据）」，之后统一用一个名字；表 1 与表 6/8 的 Dataset 列保持一致。

## 8. 英文稿现状（既定状态，不判错）

| 文件 | 现状 |
|---|---|
| `en/sections/00-abstract.tex` | `Dummy abstract text for layout check.` |
| `en/sections/01-introduction.tex` | 只有图 1（`fig:radar-pair`）与 `\label{sec:intro}`，无正文 |
| `en/sections/02-related-work.tex` | 4 个小节标题与 label，无正文 |
| `en/sections/03-method.tex` | **唯一完整正文**（§3，含图 2–4、Eq.1–6、表 1） |
| `en/sections/04-experimental-setup.tex` | 只有表输入 + 4 个重复占位「Qualitative Analysis」 |
| `en/sections/05b-rules.tex` | 4 个小节标题，无正文 |
| `en/sections/06-discussion.tex` | 3 个小节标题，无正文 |
| `en/sections/07-conclusion.tex` | 只有 `\section{Conclusion}` |
| `en/sections/08-appendix.tex` | 附录正文（数据集/预处理两小节），已接入表 8、表 9 |
| `en/main.tex` | 作者/单位/邮箱/Keywords 均为占位 |

> 结论：英文正文只有 §3 是完整正文（附录有少量脚手架文字，§4 只有表输入）；其余为既定占位。按任务书不判错，但投稿前必须补齐（尤其 §4 结果与 §6 讨论）。

## 9. 未被引用的 bib 条目（6 条）

| key | R-id | 判断 |
|---|---|---|
| `brunner2008bcic` | R-69 | **BCIC-IV-2a 数据集文献，应引未引**（A-04） |
| `miltiadous2023adftd` | R-71 | **ADFTD 数据集文献，应引未引**（A-04） |
| `zyma2019mentalarithmetic` | R-72 | **Workload/Zyma 数据集文献，应引未引**（A-04） |
| `kim2026capable` | R-02 | 疑为英文 §2.4（长程自主/团队 vs 单 agent）预留；中文稿无对应小节 |
| `cemri2025mast` | R-11 | 同上（MAS 失败分类学） |
| `huang2024selfcorrect` | R-26 | 同上（LLM 自纠） |

## 10. 建议修复顺序

1. **A-01** 中文缺字（改 `draft.md` 三处 Unicode 为数学模式）——最低成本、直接影响 PDF 可读性。
2. **A-03** 表 8 TUEV 规模/协议；**A-02** recall 范围判断；**A-04** 数据集引用——三处都在结果/附录，审稿人最易抓。
3. **A-05** 台账 R-64 venue；**A-06** BCIC「零样本」措辞；**A-07** 作者占位。
4. P2：先 B-01/B-02/B-05/B-04 这类元数据与日志卫生，再处理 B-06/B-08/B-09/B-14 等表达问题。

## 11. 验收对照

- [x] `make -C paper/paper1 all` 成功（中文 25 页、英文 14 页）。
- [x] `tools/check_refs.py` PASS（0 WARN）。
- [x] 中文 PDF 无 `??`、无 undefined；英文现状如实记录。
- [x] 每条问题都有 `文件:行号` 与建议修法（§7）。
- [x] 未修改 `paper/`、`refs/`、bib、台账；新增仅 `runs/exp-fulltext-audit-20261126/` 与 `notes/fulltext-audit-2026-11-26.md`
  （`build/` 被 gitignore；md2tex 重生成已验证幂等）。
