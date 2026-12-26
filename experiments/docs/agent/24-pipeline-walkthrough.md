# 24 · 全流程实现与运行手册（九数据集 benchmark / 2026-11）

> 状态：**active**（2026-11-17 刷新）。
> 最后更新：**2026-11-17**。
> 适用范围：当前 benchmark 的**数据入口 → 协议/预注册 → 特征缓存 → R/F 臂 → 一次性 test → 指标/审计 → run/笔记登记 → 论文图**。
> 与既有文档的分工：
> - [`17-walkthrough.md`](17-walkthrough.md)：**设计层**端到端总览（先读）；
> - [`26-task-design.md`](26-task-design.md)：task card → R/F 候选空间 → 执行；
> - [`27-eval-standard.md`](27-eval-standard.md)：E0–E4 分层、clip 分组、聚合与指标；
> - [`30-cross-dataset-results.md`](30-cross-dataset-results.md) / [`31-cross-task-adaptation.md`](31-cross-task-adaptation.md)：跨数据集结果与适应规范；
> - [`35-agent-process.md`](35-agent-process.md)：AI 在流程中的贡献（论文 §3 底稿）；
> - 本文：**实现层**——实际脚本、缓存、产物、坑与复现顺序；
> - [`23-weekly-report-spec.md`](23-weekly-report-spec.md)：周报交付规范，不重复。

> **2026-11-17 的重要变化**：主线已从「T1/T2/SEED 三臂 + 插件 run」转为
> **九数据集 benchmark + 长程自主优化 + 论文**。本文因此以九数据集为默认背景；
> T1/T2/SEED/DEAP/Workload 的三臂实现只保留为**历史线指针**（见 §2.2、§5.2）。

---

## 0. 一页速查

| 层 | 现在用什么 | 产物 / 登记 |
|---|---|---|
| 数据事实 | `data/registry.yaml`（r6，仍 `UNVERIFIED`）、`data/inventory/`、`data/subsets/*.json` | 逐记录 path/sha256/split；**可用性以 `notes/dataset-cards-2026-11-14.md` 与实测为准** |
| 协议对齐 | [`notes/alignment-inventory-2026-11-14.md`](../../notes/alignment-inventory-2026-11-14.md)、[`notes/comparability-table-2026-11-14.md`](../../notes/comparability-table-2026-11-14.md) | 9 数据集逐项「同划分/同窗/同标签」判定 |
| 预注册 | [`notes/preregistration-5datasets-2026-11-14.md`](../../notes/preregistration-5datasets-2026-11-14.md)、[`notes/test-budget-2026-11-14.md`](../../notes/test-budget-2026-11-14.md) | 五份一次性 test 的冻结配置与预算 |
| 特征/缓存 | `tools/<dataset>_*.py` → `runs/exp*/features_*.npz` | 缓存 + `.summary.json`；见 §4.2 |
| 臂 R | `rule_library/<task>/RULES.md` + `pipelines/run_r_*_rules.py` | 规则库（目前只有 ADFTD/TUSL 完整）；见 §5.1 |
| 臂 F | `spaces/<space_id>.yaml` + `pipelines/candidate_space.py` + `tools/<dataset>_*dev*.py` | 候选空间 hash、selection/配置、`decode_plan`（历史线） |
| 地板/基线 | `tools/floor_random.py`、`tools/<dataset>_baseline.py` | 随机/无外部知识/同数据线性基线 |
| 一次性 test | `tools/<dataset>_test_oneshot.py` | `runs/<run>/arm.json` + `<dataset>_test.json` + CI + **逐 trial 证据层**（`runs/audit-replay-20261117/`，派生回放；见 §1.1） |
| 指标 | `tools/report_metrics.py`、`tools/session_metrics.py` | `metrics.json` / 会话遥测；见 §7 |
| 登记 | `experiments/INDEX.md`、`runs/INDEX.md`、`notes/INDEX.md` | 三处必须同步；见 §7.2 |
| 论文 | `paper/paper1/`（`en/`+`zh/`+`figures/`） | 见 §10.3；`make -C paper check-refs` 是硬门禁 |

**环境**：当前 benchmark 脚本用 **`.venv/bin/python`**（含 mne / sklearn / scipy）；
早期 T1/T2/SEED 流水线仍可用 `.venv-analysis/bin/python`。

---

## 1. 系统分层

实现上分六层，保证「结果可归因」：

1. **数据层**：只读；registry/subset/manifest 固定 trial 集合与被试划分。
2. **协议层**：task card（`26`）、候选空间（`spaces/`）、split、预注册与 test 预算。
3. **表示层**：手工特征/切空间/形态特征 → `.npz` 缓存（大文件不入库，靠脚本重建）。**臂 D（`D-029`，2026-11-19 起）**：可在同一位置改用**冻结预训练编码器**（CBraMod，`tools/dl_embed.py` → 200 维池化嵌入），但它**不是工具**：不进候选空间、表示在 run 前固定、权重 revision/sha256/污染清单落 `weights_manifest.json`（见 [`38-arm-d-representation.md`](38-arm-d-representation.md)）。
4. **臂层**：只替换「决策来源」——R 规则、F 选择、L 直判、地板；输入与划分相同。
5. **测量层**：逐单位预测（历史上）或汇总报告（2026-11-14 后的一次性 test）+ 统一指标 + 位移/泄漏审计。
6. **交付层**：`runs/` 登记、`notes/` 笔记、`paper/` 与 `figures/`。

### 1.1 两种 run 形态（**读数字前先分清**）

| 形态 | 时间 | 典型目录内容 | 可追溯性 |
|---|---|---|---|
| **早期正式 run** | 2026-11-13 之前 | `meta.json` / `transcript.jsonl` / `predictions.jsonl` / `process.json` / `roles/` / `l-arm/calls.jsonl` | 逐 trial 可重算（`INV-032`） |
| **晚期 benchmark run** | 2026-11-12 起（benchmark 化切换） | `arm.json`（`run_arm/v1`）+ `<dataset>_test.json` / dev 报告 + `run.log`；特征在 `.npz` 缓存 | 汇总 JSON + 缓存 + 脚本；**130 个 `arm.json` run 中 127 个没有任何 per-trial 预测**（2026-11-17 递归实测）。结果级 run 现以**派生回放证据层**补足，见下行 |

> ⚠️ **口径缺口（2026-11-17 记录，2026-11-17 复核并处理）**：晚期一次性 test 的 `arm.json` 只有一句摘要，
> `<dataset>_test.json` 只有 `reports` / `bootstrap_ci95` / `per_file` 等聚合，
> **没有逐 trial `predictions.jsonl`**。这与 [`12-metrics.md`](12-metrics.md) §0 纪律 1、
> `02` §3.5 规则 3、`03` §4.7、`05` `L21`（**`INV-032` 已生效**）不一致。
>
> **实测范围（2026-11-17 递归核对，不是「五个一次性 test」那么窄）**：
>
> - `runs/` 共 214 个 run 目录，**130 个有 `arm.json`，其中 127 个在任何子目录都没有 prediction 文件**；
>   有 `arm.json` 且同时有逐 trial 预测的只有 3 个（`exp068` / `exp069` / `exp132`）。
> - 缺口从 **2026-11-12 的 benchmark 化切换**开始，不是 11-14 才有；早期（11-05～11-11）的 run
>   大多把预测放在 `<arm>/predictions.jsonl`（嵌套路径，也不符合 `03` §4.7 的根级约定，但至少存在）。
> - **退化证据**：11-13 的 `exp132`（BCIC test 07–09）写了 `test_predictions.jsonl`（1,728 行，含四类概率）；
>   11-14 的五份一次性 test 没写——是流程切换时契约没跟着走，不是能力问题。
>
> **已做的处理（不是只记一笔）**：
>
> 1. 门禁：[`Makefile`](../../Makefile) 新增 `make verify-predictions`（`tools/check_predictions_gate.py`），
>    结果级 run（有 `*_test.json`）缺证据层 = **FAIL**；弃权走显式清单 `data/predictions_exempt.json`（WARN，不静默）。
> 2. 证据层：`runs/audit-replay-20261117/` 是七个结果级 run 的**确定性回放**（脚本+输入缓存 sha256 全记），
>    含逐 trial `predictions.jsonl` + 全概率矩阵；聚合与登记 JSON 逐位比对（`aggregate_diff.json`）。
>    **它是 `derived` 证据，不冒充 L21 原件**（缺 `splits.json` / `split_digest` / `frozen_at` 时间链）。
> 3. 前向：7 个 one-shot / 转导脚本已改为运行即写 `predictions/<arm>/`（`tools/pred_io.py`），新 run 不再产生缺口。
> 4. 详情与可靠性判定：[`notes/predictions-gap-audit-2026-11-17.md`](../../notes/predictions-gap-audit-2026-11-17.md)。
>
> **引用纪律**（不变，且现在可机械检查）：引用晚期数字必须同时给出
> **脚本 + 输入缓存 + `arm.json` + 结果 JSON（+ 证据层 `predictions/`）**；不能只报一个 BA。
> 注意：**事后补写 `predictions.jsonl` ≠ L21 合规**——`L20/L21` 要求 `splits.json.frozen_at` 早于首行预测、
> 每行带 `split_digest` 与 `arm_id`，事后补写无法诚实满足；这七份只能作为「派生回放」，不能改写历史。

---

## 2. 数据层

### 2.1 当前 benchmark 的九个数据集

> 事实来源：`notes/comparability-table-2026-11-14.md` §2–§3、`notes/dataset-cards-2026-11-14.md`、
> `notes/dataset-inventory-2026-11-14.csv`。`dataset_task_map.yaml` 在 2026-11-17 已补
> `benchmark_datasets` 索引，但它的 `datasets` 仍只覆盖有 subset/manifest 的任务；
> benchmark 的可用性/协议仍以笔记为准，**不能只看该索引文件**。

| 数据集 | 任务（类数） | 数据规模 / 单位 | 我们用的协议 | 一次性 test | 可比性 |
|---|---|---|---|---:|---|
| **TUAB** | 2 类异常 | 2,717 rec（108,560 窗）/ eval 276 rec（253 患者） | 16 双极、10 s@200 Hz；官方 split；train 患者 5 折 | **.8356**（recording BA，**患者聚类** CI [.7846,.8789]） | B |
| **TUEV** | 6 类事件 | 112,237 窗（68,270 / 15,662 / 28,305） | 16 双极、5 s@200 Hz；官方 eval=test；train 前缀 80/20 | **.5546**（窗级，CI [.4997,.6168]） | B |
| **BCIC-IV-2a** | 4 类 MI | 5,184 trial；train 2,784 / val 1,152 / test 1,152 | 22 导、[2,6] s→800@200 Hz；A01–05 / A06–07 / A08–09 | **.2326**（零样本）；转导 **.5851**（新预注册） | B（仅 08–09） |
| **HMC** | 5 类睡眠 | 91,248 / 22,124 / 23,871 epoch（100/25/26 患者） | 4 EEG（F4/C4/O2/C3）、30 s@256 Hz；CSBrain 划分 | **.7334**（epoch） | B |
| **Zyma Workload** | 2 类 rest/mentalArith | 36 被试；预注册 26/5/5 文件（test 31–35 共 10 文件） | 19 EEG、末 60 s、4 s/hop 2 s@200 Hz | **.6241**（窗级，NeuroLM 协议）；零样本 LOSO-31 **.7419** | B |
| **TDBrain** | 2 类（A/B/C/D 四口径） | 1,036 例；A 343/147，C 725/311 | restEC 26 导；固定 70/30（seed 20261113） | A **.8498**（健康-有病轴）/ C **.5601**（官方 MDD） | C |
| **ADFTD** | 3 类 A/C/F | 88 人（36A/23F/29C）；61/27 | 分层 70/30；train 4 折 GroupKFold | **.5969**（旧协议）；.7157（新协议跨源集成，test 一次性、非盲测，见 §2.1.1 / `EXP-188`） | C |
| **TUSL** | 3 类 bckg/slow/seiz | 38 患者 / 299 段；8 患者 / 105 段 test（TUSL-1 seed 0 切分） | 患者级 6:2:2；纵向双极 + 5 带 bp + SVM(C=3) | **.7062**（新协议一次性 test，患者级 CI [.533,.828]）；旧 bp-beta 流程 .5714 | C |
| **STEW** | 2 类 rest/task | 48 被试；01–36 / 37–48 | 14 导、128 Hz；固定划分 | **.9167** / AUC .9444 | D（无外部对照） |

### 2.1.1 dev-only 优化的最新进展（2026-11-18，**不改上表的一次性 test 数字**）

上表是**最终评估口径**。dev 侧的优化在 2026-11-17 → 11-18 持续推进，当前 dev 最好数字如下
（全部 train/val only，test 未评分；细节见各笔记与 `metrics/final_numbers.yaml` 的 `status: dev` 行）：

| 数据集 | dev 基线 | 当前 dev 最好 | 机制 | 证据 |
|---|---|---|---|---|
| **TUSL** | bp95+logreg 患者级重复 CV **.6479 ± .0106** | **纵向双极(8 对)+5 带+SVM：dev .7438 ± .0136（嵌套 .7234）→ 一次性 test .7062 [.533,.828]**（已执行，`EXP-179`） | 参考方式：双极是空间高通，压掉共模；CAR→双极与双极逐位相同；5 s 窗/6 带/滤波无益；双极间相干/协方差过拟合（−2.4~−4.8 pp） | `EXP-174/177`、`notes/tusl-bipolar-2026-11-17.md`、`notes/preregistration-tusl-bipolar-2026-11-17.md` |
| **ADFTD** | mean+logreg LOSO **.5525 [.447,.657]** | **3 类：跨数据源固定集成 LOSO .7023 [.600,.795] → 固定 27 人 test 一次性 .7157 [.528,.884]（`EXP-188`，非盲测）**（配对 Δ +.0423 [+.008,+.089]；单次 70/30 .7157 偏高，20 次随机 70/30 均值 .6644±.0568；**探索性**：成员来自 dev 观察）；保守基座仍是 **zsubj⊕mean .6601 [.552,.755] / 70-30 .6681**（嵌套复核通过）；derivatives+zsubj LOSO .6828 但 70-30 .6311（线索，F 召回 .609）；+grad 探索到 .6808 但**置换 p=.074 未通过**；**2 类 AD vs HC 副线（65 人，单列）：LOSO .8099 [.706,.905]** | 表示层饱和：扩展特征库/EA 黎曼/段长 2·4 s/相对功率/自适应频带/带通全负；raw 带通控制说明 derivatives 增益不是滤波；集成增益来自多模型 + 去伪迹数据源 | `EXP-168/171/175/176/178/182/183/185/187`、`notes/adftd-optim-2026-11-18.md`、`notes/adftd-spatial-2class-2026-11-17.md` |
| **TUEV** | morph224⊕morph2 1:1：OOF **.6011** / val **.6104** | **未确认提升**（七族非 DL 尝试：散射表示、OvO、先验校正、类对专家、spsw 权重、spsw 专家、逐类决策权重；最后者 val .6164（+0.6 pp）但配对 CI [−.046,+.041] 跨 0、Kappa −.045 → 判噪声级） | 非 DL 手工特征在 6 类上已到平台 | `EXP-166/169/172/173`、`notes/tuev-decision-layer-2026-11-17.md` |

- **2026-11-18 第二轮 dev 探索（`EXP-189`–`EXP-196`）**：复杂性/排列熵、cross-PE、PLI 图度量、
  α 相关切空间、细粒度 8 带、AR(10)、CSP 监督空间滤波、标签传播、伪迹剔除、集成校准**全部未超过 base .6601**；
  唯一“看起来有效”的 base+SEF（LOSO .6816）被 20 次随机 70/30（−3.7 pp，4/20 胜）与配对 CI（跨 0）否证。
  详见 [`notes/adftd-adv-2026-11-18.md`](../../notes/adftd-adv-2026-11-18.md)。
- **2026-11-18 瓶颈诊断（`EXP-197/198`）**：C vs 异常 .829、C–F .688、A–F .693；F 召回 .478；
  学习曲线 ~50 人饱和、split-half r=.958、η² .358（零 p95 .163）→ 问题在 **FTD 边界 + 小样本 + 标签异质性**，
  不是特征/管线；两阶段决策 +1.15 pp（F 不变）。详见
  [`notes/adftd-diagnosis-2026-11-18.md`](../../notes/adftd-diagnosis-2026-11-18.md)。
- 口径警告：dev 数字**不能替换**上表的一次性 test 数字；ADFTD/TUSL 的 dev 改进若要进最终表，
  必须先冻结协议 → 预注册 → 新 test 一次性评分（需用户批准）；
- TUEV 的 dev 改进路径只剩预训练表示（违反非 DL 主线，需用户裁决）或换任务（事件级检测，不与 5 s 并表）；
- 图：[`fig08_dev_optimization_ladder`](../figures/fig08_dev_optimization_ladder.png)（dev 阶梯与负结果）。

**同一批数据的不同「Workload」不是一回事**：Zyma 2019（19 导/36 人）、STEW（14 导/48 人）、
Workload_pBCI（61 导/15 人）三者禁止并表。

### 2.2 历史线与暂停的数据集

| 数据集 | 状态 | 关键结果 | 位置 |
|---|---|---|---|
| **T1 = BNCI2014-004** | 历史（200 档） | E-test：F .6476 / R .6416 / L .6363 / F-adapt .6879 | `docs/30`、`EXP-026/034/035` |
| **T2 = BNCI2014-002** | 历史（200 档） | E-test：F .4922 / F-adapt .5891 / R .5271 / L .5236；T2-200 .5260 | `docs/30`、`EXP-024/030/031` |
| **SEED** | 历史（11 个实验） | E3-only：vote .6566 / fm .7273（G-dev）；E3+E4 .6202/.8376 因 **E4 停用**不再引用 | `docs/29`、`EXP-032…052` |
| **DEAP** | 冻结（负结果） | 修正 `.mat` 标签后 valence .4944；`.dat` 标签部分 `9−x`，旧数字全废 | `notes/deap-python-label-corruption-2026-11-12.md` |
| **FACED** | 暂停（test 未读） | dev valence .5645 / arousal .5529；刺激身份混淆 → 停止 test | `notes/faced-label-audit-2026-11-12.md` |
| **Workload_pBCI** | 基线（R 负结果） | F .4612；E3 .5758；R .311（C-007 先验不迁移） | `docs/30`、`EXP-055/056` |
| **SEED-VII / SEED-VIG / TUAR** | 未做 | `adapter_needed` / 排除 | `data/dataset_task_map.yaml` |

### 2.3 registry 与「登记 ≠ 可用」

- `data/registry.yaml` 仍是 **r6**（7,520 条，2026-11-02 路径迁移）；`check_registry.py` 预期
  **UNVERIFIED / exit 1**：`bids` / `import` / `channel_map` 未生成、FACED license 未核实。
- 新数据集先写进 **inventory**（`data/inventory/inventory-2026-11-04-new-datasets.json`），
  fingerprint/license/task_family 未核实前不得进 `data_scope`，也不得伪造 r7。
- **当前 benchmark 的可用性判断以笔记为准**：`notes/dataset-cards-2026-11-14.md`（数据事实/坑）、
  `notes/alignment-inventory-2026-11-14.md`（能否对齐外部协议）、`notes/dev-gotchas-2026-11-14.md`（标签/ID/缓存坑）。

### 2.4 数据审计案例（每个新数据集都要重做一遍）

| 事故 | 事实 | 教训 / 位置 |
|---|---|---|
| **DEAP `.dat` 标签损坏** | valence/arousal 部分为 `9−x`；`data/subsets/deap-*.json` 因此失效 | 只用 `.mat`/CSV；`notes/deap-python-label-corruption-2026-11-12.md` |
| **FACED 刺激身份混淆** | 9 类情绪与刺激身份混淆，dev .3444 不可解释 | stop test；`notes/faced-label-audit-2026-11-12.md` |
| **TUEV eval 的「4 个患者」** | eval 文件名首段是类名，被当成 patient id；实际 80 recording / 159 EDF | 只影响统计字段，不影响指标；`comparability-table` §5 |
| **BCIC 少 96 trial** | CBraMod/CSBrain 对 `A04T` 只取 run 3–6 | 为对齐必须删同样 96 trial；`notes/preregistration-5datasets-2026-11-14.md` §1 |
| **HMC 划分更正** | 旧 70/30 与 CSBrain 100/25/26 不同，差 1–2 pp | 重建划分（`tools/hmc_csbrain_split.py`）；`EXP-133` |

---

## 3. 划分、分层与预注册

### 3.1 五条硬规则（所有数据集）

1. **划分单位 = 被试/患者/记录**；禁止 trial/窗级随机切分（`INV-030`）。
2. **split run 前冻结**，落 `split.json` 或预注册文档；run 中改 = 换条件（`INV-031`）。
3. **选择只在 train 内**（内层 CV/嵌套），val 只报不选；test 只评一次。
4. **transductive 必须单列**：EA、被试 z、被试内归一化、CORAL、自训练、标签传播都用了目标无标签数据，
   **不得**与零样本并列，也不得进零样本口径。
5. **test 一次性**：每个「数据集 × 协议」只评一次；已用过的 test 只能标「开发估计」或「已知看过 N 次的复评」。

### 3.2 E0–E4 分层（`27`）

| 层 | 含义 | 是否用目标数据 |
|---|---|---|
| **E0** | within-session / 同被试 | 不用 |
| **E1** | cross-session | 不用 |
| **E2** | cross-subject zero-shot（LOSO） | 完全不用 |
| **E3** | cross-subject + 无标签适应（transductive / fixed-N） | 无标签 |
| **E4** | cross-subject + N 条有标签 | ⛔ **禁止用于 test/E-test**（`INV-035`，2026-11-17）；仅 G-dev 方法研究/历史 |
| **L\*** | 段级随机切分（泄漏对照） | 禁止进主表 |

> 文献的 90% 多是 E0；我们的 .50 往往是 E2。**不标层的数字不得进比较表**。

### 3.3 test 预算台账

五份同协议一次性 test 已于 2026-11-14 全部执行完毕（`notes/p3-test-summary-2026-11-14.md`）；
Zyma/BCIC 在弱数据集 goal 中又各执行了**新协议**的预注册 test（`EXP-157/154`）。
各数据集的读取次数、协议与「是否还能再评」以 `notes/test-budget-2026-11-14.md` 与各 run 的
`test_use` 字段为准。**再次使用 test 需要用户明确批准并新预注册**。

### 3.4 预注册的写法

一份可执行的预注册至少冻结：数据集与版本、任务/标签定义、原始规模、我们的窗/滤波/重采样、
划分单位与来源（含具体被试名单）、选型位置（train 内几折）、test 预算、是否 transductive、
指标与阈值、停止条件、以及**该 test 的历史使用次数**。模板见
`notes/preregistration-5datasets-2026-11-14.md` 与 `notes/preregistration-bcic2a-transductive-2026-11-14.md`。

---

## 4. 表示层与缓存

### 4.1 任务卡与候选空间

- **task card** 先写：任务、数据事实、领域假设、假设 → 特征映射、明确不用的信息（`26`）。
- **候选空间**写成 `spaces/<space_id>.yaml`，选择前冻结并记录 sha256；冻结后改 = 新条件。
  当前已有：`global`、`tuab-2class-v1`、`tuev-6class-v1`、`bcic2a-4class-v1`、`hmc-sleep-5class-v1/v2`、
  `tdbrain-2class-v1`、`adftd-3class-v1`、`tusl-3class-v1`、
  `stew-2class-v1`、`seed-3class-v2`、`deap-2class-v1`、`workload-3class-v1`。
- `make verify-space` 校验空间合法性与 `global` 的 hash 一致性。

### 4.2 特征脚本与「不要重造」的缓存

| 数据集 | 脚本 / 缓存 | 缓存内容 |
|---|---|---|
| TUEV 5 s | `tools/tuev_biot_rewindow.py` → `runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz` | 112,237 × 128 |
| TUEV 形态 | `tools/tuev_morph5s.py` / `tools/tuev_morph2.py` | 112,237 × 224 / × 166 |
| HMC | `tools/hmc_feat_cache.py` → `runs/exp106-hmc-featcache-20261113/hmc_features.npz` | 137,243 × 28 |
| TUAB | `tools/tuab_rewindow.py` → `runs/exp154-tuab-rewindow-20261114/features_tuab.npz` | 409,083 × 128（约 190 MB） |
| TUAB 形态 | `tools/tuab_morph.py` | 409,083 × 130 |
| Zyma | `tools/zyma_optimize.py` → `runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz` | 1,798 × (950+950+95) |
| BCIC | `tools/bcic2a_csbrain_protocol.py` → `runs/exp146-bcic2a-csbrain-dev-20261114/features_csbrain.npz` | 3,936 × (110+1265+1375) |

> `.npz` 受 `.gitignore` 规则忽略；换机器/新窗口**必须先确认缓存存在**，否则脚本会重算（几分钟到十几分钟）。
> 特征维度/顺序、通道映射、参考方式都属于「口径」，写进笔记时不能省。

### 4.3 历史线：T1/T2 的 18/90 维特征表

早期三臂线的 T1（3 导 × 6 特征 = 18 维）与 T2（15 导 × 6 = 90 维）特征表，
以及 SEED 的 310/372 维旁路，仍在 `pipelines/l_features.py`、`tools/make_seed_l_features.py` 中；
它们只服务臂 L 与历史报告（`docs/30`），**不是**当前九数据集的表示层。

---

## 5. 臂层：R / F / L / 地板

### 5.1 臂 R（先验规则）

- 规则库按任务建：`rule_library/<task>/rules.yaml` + `RULES.md` + `sources/`；
  当前完整的是 **ADFTD** 与 **TUSL**；历史 AB-R-T1/T2/SEED/DEAP/Workload 在 `experiments/EXP-0xx`。
- 求值器：`pipelines/run_r_rules.py`（早期二类）、`run_r_binary_rules.py`、`run_r_multi_rules.py`、
  `run_r_multi_rules_v2.py`、`run_r_ordinal_workload.py`。
- 校准：只允许在训练折上有界校准；测试折不取统计量。
- **现状（诚实口径）**：九数据集里 R 多数很弱——TUSL R 3 类 .4822、Workload R .311、
  只有 ADFTD Stage1 有 .667 的筛查价值。R 是「可执行假设」的载体，不是性能主力。

### 5.2 臂 F（冻结原语 + 选择）

- 核心不是模型，而是「从冻结的候选空间里选一个配置并冻结」。
- 早期入口：`pipelines/select_plan.py` / `select_plan_all.py` → `decode_plan`（`EXP-007/022` 等）。
- 当前入口：`pipelines/candidate_space.py` + `tools/<dataset>_*dev*.py`；选择发生在 train 内
  （嵌套 CV / GroupKFold），val 只报；一次性 test 脚本按预注册配置执行。
- **F 是九数据集 benchmark 的主力臂**；与外部对比的「我们」基本都指 F + 手工表示。
- 跨任务通用性：候选空间必须由 task card 假设导出，不得照搬全局空间（`26` §1）。

### 5.3 臂 L（零样本逐 trial，历史线）

- 仅 T1/T2/SEED 跑过：`pipelines/run_l_api.py` + `dsh-env/prompts/l-*.md`；
  T2 L E-test 640 条约 45 min / 3.66M tokens / off-peak ≈ $1.71（`EXP-031`）。
- 九数据集 benchmark **不含 L**；论文中 L 属于「知识来源」历史证据，不是当前主表臂。
- 输出：类别 + 五档 confidence；解析失败保留为 parse failure，不补默认值。

### 5.4 地板与基线

- **随机地板**：`tools/floor_random.py`（`EXP-038`）。
- **无外部知识地板**：匿名数值表给 LLM（`EXP-040`）。
- **同数据线性基线**：各数据集 `tools/<dataset>_baseline.py`（bandpower/切空间 + logreg/LDA）。
- 任何「F 有用」的主张，必须先超过地板（随机 / 无外部知识），并与同数据线性基线对照（`08` §8.1.4）。

---

## 6. 一次 run 的生命周期

### 6.1 晚期 benchmark run（默认形态）

```text
预注册（写死配置/划分/test 预算）
  → 特征缓存（.npz；已存在则复用）
  → train 内选择（nested CV / GroupKFold）
  → 一次性 test（one-shot 脚本）
  → runs/<run>/arm.json + <dataset>_test.json
  → notes/<dataset>-test-oneshot-<date>.md（含 12 字段划分块 + test 使用史）
  → runs/INDEX.md / experiments/INDEX.md / notes/INDEX.md 登记
```

示例（TUEV，复现见 `notes/repro-package-2026-11-14.md`）：

```bash
.venv/bin/python tools/tuev_test_oneshot.py --out /tmp/tuev_test_repro
# 期望：primary BA .5546（CI 约 [.4997,.6168]）
```

其余四个把 `--out` 换成临时目录；Zyma 需要 `runs/exp149-.../features_multiscale.npz` 存在。

### 6.2 早期正式 run（历史线）

```text
spec（analagent/experiment/v1）
  → dsh-env/run-experiment.sh run
  → runs/<run_id>/{meta.json,transcript.jsonl,plan.json,g/,f-arm/,l-arm/,r-arm/,metrics.json}
```

- `meta.json`：输入指纹、split hash、命令、环境、成本；
- `transcript.jsonl`：逐步骤事件/退出码/耗时；
- `predictions.jsonl`：一行一 trial（`y_true/y_pred/confidence/decided`）；
- `process.json`：解析后的参数/计划/记录文件指针（`03` §4.12）；
- L 另有 `calls.jsonl` + `prompt.txt`。

### 6.3 产物与可追溯性

- 报告数字必须能追到「run 目录 + 划分文件 + 脚本 + 缓存」；
- 指标口径以 `12-metrics.md` 为准；跨 run 指标（B0、翻转率、校准、成本）进
  `experiments/<exp>/analysis/` 或 `data/session_traces/`；
- 不能重算的指标不得进主表（晚期 one-shot 的 per-trial 缺口见 §1.1）。

---

## 7. 指标、门禁与登记

### 7.1 指标口径（九数据集）

| 指标 | 用途 |
|---|---|
| `balanced_accuracy` | 主指标；按评估单位（trial/epoch/窗/recording/文件）聚合 |
| `cohen_kappa` / `macro_f1` / `auc` / `auc_macro` | 并列报告；不看单一 accuracy |
| 逐类 recall / precision | 看类塌缩与稀有类（TUEV spsw/pled、BCIC feet/tongue） |
| `coverage` | 弃权比例；ITT 与 decided 分开 |
| 95% CI | **按被试/患者聚类** bootstrap；小样本（3–5 被试）必须注明 CI 不可靠 |
| 成本 | tokens / 墙钟 / 费用；`tools/cost_report.py`、`cost_live.py` |

> 随机水平不是统一的：BA/macro-F1 = `1/K`；AUC = 0.5；kappa = 0；AUPRC = 正类患病率。

### 7.2 门禁（每次改动都要跑相关项）

```bash
python3 tools/check_runs_index.py --runs runs --index runs/INDEX.md
python3 tools/check_notes_index.py --notes-dir notes --index notes/INDEX.md
make verify-label-budget          # process.json 的 labels 块
make verify-space                 # spaces/*.yaml + global hash
make verify-state                 # TODO/任务板状态同步
make verify-session-traces        # 会话遥测 manifest/metrics
make -C paper check-refs          # 论文引用本地化（投稿前必须 PASS）
```

历史线另有 `make verify-plugin-env` / `verify-plugin-run RUN=...` / `verify-min`。

### 7.3 登记三处

| 位置 | 记什么 |
|---|---|
| `experiments/INDEX.md` | EXP 编号、标题、状态、目标规范、目录 |
| `runs/INDEX.md` | 每个 run 的标题、对应 EXP、状态（`done/pilot/aux/superseded/void`）、关键结果、体积 |
| `notes/INDEX.md` | 每份笔记的日期 + 一句话结论；`check_notes_index.py` 会校验 |

---

## 8. 实验矩阵与结果映射

### 8.1 九数据集（同协议一次性 test，2026-11-14）

| 数据集 | 我们的 dev（上界） | test（一次性） | 外部同协议最好 | 判定 |
|---|---:|---:|---:|---|
| TUAB | OOF .8419 / val .8580 | **.8356** | REVE .8315 | 同水平（+0.4 pp 在 CI 内） |
| HMC | OOF .7063 / val .6990 | **.7334** | CSBrain .7345 | 同水平（−0.11 pp） |
| Zyma | .7639 / .7379 | **.6241** | NeuroLM .6172–.6345 | 同区间（不能宣称超过） |
| TUEV | OOF .6011 / val .6104 | **.5546** | LaBraM .6409 / Uni .6991 | 高于 BIOT .5281，低于预训练 8–15 pp |
| BCIC | .3800 / .3160 | **.2326** | CSBrain .5657 | 灾难性失败（< chance .25） |

> 另：TDBrain A .8498（健康-有病轴）/ C .5601（官方 MDD）；ADFTD .5969；TUSL nested .6718 / test .5714；
> STEW .9167（无外部）。完整口径与可比性见 `notes/p3-test-summary-2026-11-14.md`、
> `notes/scoreboard-2026-11-13.md`、`notes/comparability-table-2026-11-14.md`。

**模式**（比单格数字更重要）：

| 任务类型 | 数据集 | 手工表示 vs 预训练 |
|---|---|---|
| 整段判读 / 周期信号 | TUAB、HMC | 同水平 |
| 稀有瞬态事件 | TUEV | 落后 8–15 pp（BIOT 之上、LaBraM 之下） |
| 跨被试 + 小样本 MI | BCIC | 崩溃（零样本 < chance） |
| 跨被试 + 文件级 | Zyma | 在预训练区间内，无优势 |

### 8.2 历史线与数据效率

- T1/T2/SEED/DEAP/Workload 的数字见 `docs/30-cross-dataset-results.md`；
- 训练数据量–性能曲线（九数据集）见 `notes/data-efficiency-curves-9ds-2026-11-15.md` 与
  `figures/fig01_data_efficiency_9ds.{png,pdf}`；
- 论文图（雷达图/ t-SNE / BCIC 流程示意）见 `figures/INDEX.md`，由 `tools/figures_build.py` 生成，**禁止手改 PNG**。

---

## 9. 失效模式与判读规则

> 完整归因：`notes/weak-datasets-failure-analysis-2026-11-15.md`；只读审计与更正：
> `notes/weak-datasets-root-cause-audit-2026-11-15.md`；已证伪方向：`notes/negative-results-2026-11-14.md`。

1. **BCIC = 跨被试位移 + 条件位移**，不是「信息不存在」：零样本 .2326，转导 .5851；
   零样本非 DL 上界约 .38（两次独立确认）。引用 .2326 时必须同时写「转导可到 .5851」。
2. **TUEV = 任务天花板**：5 s 窗周边混入异类事件 16.4%（spsw 35.7%）；gped/pled 类对 BA .592；
   散射/频带/上下文/类权重/两阶段五条表示路已证伪。spsw recall 是结构性短板。
3. **Zyma = 5 被试抽样 + 标签住在被试内**：test .6241 与 dev .7639 差 13.9 pp ≈ 2.16 SE；
   test 几何比 .897（在 dev 范围内）→ 同分布低端抽样，不是分布外。
4. **TUSL/SEED/ADFTD/TDBrain 的「弱」里，协议/样本/标签定义 > 表示**：TUSL 划分效应 10 pp；
   SEED 聚合口径 vote/fm 差 21.7 pp；ADFTD 亚型上限 ~.59；TDBrain A/C 定义差 29 pp。
5. **实现 bug 会制造方向性假象**：EA einsum 通道轴、CORAL 方向反（exp192 void）、
   TUEV `argmax` 列号当标签（BA .04–.07 假象）——负结果必须跨实验一致性检查。
6. **dev 不是上界也不是下界**：HMC 反向 +2.7 pp，Zyma/BCIC −11～−14 pp；对外数字必须引用 test。
7. **小样本不能支撑 2 pp 结论**：BCIC 2–3 被试、Zyma 5 被试、TUSL 8 患者、ADFTD 27 人；
   CI 宽度大于模型差距时只能写「同水平/不可区分」。

---

## 10. 复现命令（最小集）

### 10.1 五个一次性 test（审计用；重跑会违反预算规则）

```bash
.venv/bin/python tools/zyma_test_oneshot.py  --out /tmp/zyma_test
.venv/bin/python tools/tuev_test_oneshot.py  --out /tmp/tuev_test
.venv/bin/python tools/hmc_test_oneshot.py   --out /tmp/hmc_test
.venv/bin/python tools/tuab_test_oneshot.py  --out /tmp/tuab_test
.venv/bin/python tools/bcic2a_test_oneshot.py --out /tmp/bcic_test
```

期望值、缓存与脚本的对应表见 `notes/repro-package-2026-11-14.md` §1；不要用重跑结果覆盖已登记数字。

> **预算口径（2026-11-17 明确）**：上述重跑是**确定性回放**——不选配置、不调阈值、不产生新决定，
> 只用于核对「同一脚本+同一缓存是否给出同一聚合」。因此它**不消耗一次性 test 预算**
> （与 `exp187`–`exp189` 的只读位移审计同口径，见 [`notes/test-budget-2026-11-14.md`](../../notes/test-budget-2026-11-14.md) §5）。
> 回放产物只作证据层（`runs/audit-replay-20261117/`），**禁止**用它替换已登记数字；
> 若聚合与登记值不一致，那是**发现**，必须开新记录，不是「新结果」。

### 10.2 协议重建 / dev

| 用途 | 命令 |
|---|---|
| TUEV 5 s 重切 | `tools/tuev_biot_rewindow.py` |
| HMC CSBrain 划分 | `tools/hmc_csbrain_split.py` |
| TUAB 16 双极 10 s | `tools/tuab_rewindow.py` |
| BCIC CSBrain 协议 | `tools/bcic2a_csbrain_protocol.py` |
| Zyma NeuroLM 协议 | `tools/zyma_neurolm_protocol.py` |
| TUAB dev | `tools/tuab_protocol_dev.py` / `tuab_opt2.py` / `tuab_morph.py` |
| TUEV dev | `tools/tuev_protocol_dev.py` / `tuev_morph5s.py` / `tuev_opt2.py` / `tuev_morph2.py` / `tuev_opt3.py` |
| HMC dev | `tools/hmc_protocol_dev.py` / `hmc_optimize.py` / `hmc_redo.py` |
| Zyma dev | `tools/zyma_stability.py` / `zyma_optimize.py` / `zyma_p2_dev.py` |
| BCIC dev | `tools/bcic2a_kernel_dev.py` / `bcic2a_csp_sweep.py` / `bcic2a_final_dev.py` |

### 10.3 论文与图

```bash
make -C paper paper1        # -> paper/paper1/build/en/main.pdf, build/zh/main.pdf
make -C paper check-refs    # 引用本地化门禁
make -C paper sync          # 中英节文件对齐
.venv/bin/python tools/figures_build.py   # 重建 figures/（勿手改 PNG）
```

---

## 11. 新数据集 / 新任务接入清单（2026-11-17 版）

> 纪律不变：**不允许只有 baseline 或只有 L 的「半个任务」**；R 与 F 都必须有结构性内容，
> 否则标 `partial`，不得进三臂主表。

1. **数据审计**：文件数/大小、通道名/顺序、采样率、单位、license、官方 split；核对 fingerprint。
2. **标签审计**：标签来源（自评/刺激/临床）、阈值、类别平衡、刺激身份/被试泄漏（DEAP、FACED 的教训）。
3. **登记**：inventory（先）→ registry（核实后）；`dataset_task_map.yaml` 写 tier/类数/采样率/通道；
   未核实字段留空，**不猜**。
4. **task card**（`26`）：任务、数据事实、领域假设、假设 → 特征映射、明确不用的信息。
5. **候选空间**：`spaces/<space_id>.yaml`；由假设导出，不照搬全局空间；选择前冻结 + sha256。
6. **划分**：官方优先；否则固定 seed + 分层 + 被试/患者分组；落 `split.json`；写 E0–E4 层与 transductive 声明。
7. **预注册**：写死配置、指标、CI、停止条件、test 历史次数；**在跑 test 之前**。
8. **特征 + 基线**：特征缓存（`.npz`）、同数据线性基线、随机/无外部知识地板。
9. **R 臂**：`rule_library/<task>/`（逐条出处 + 预期方向 + 独立 review）；没有规则库 = R 未接入。
10. **F 臂**：候选空间 + train 内选择 + 一次性 test；没有 selection/plan = F 未接入。
11. **产物**：`arm.json` + 结果 JSON + **逐 trial `predictions.jsonl`（硬要求，`INV-032`）** + 笔记（含 12 字段划分块与 test 使用史）。
    验收：`make verify-predictions` 必须 PASS（该 run 缺证据层即 FAIL）；脚本侧统一用 `tools/pred_io.py` 落盘。
12. **登记与门禁**：`experiments/INDEX.md`、`runs/INDEX.md`、`notes/INDEX.md`；跑 §7.2 的门禁；
    `make verify-label-budget`、`make verify-space` 必须 PASS。

---

## 12. 未决与风险（2026-11-17）

| 项 | 状态 / 风险 | 位置 |
|---|---|---|
| `T-099` 晚期 run 无 per-trial predictions | **已处理一半**：结果级 7 个 run 有派生回放证据层 + 门禁 `make verify-predictions`；**仍开放**：127 个非结果级 run（含 dev）无证据层、L21 原件不可追认 | §1.1；[`notes/predictions-gap-audit-2026-11-17.md`](../../notes/predictions-gap-audit-2026-11-17.md)；验收 = 新 run 走 `tools/pred_io.py` 且门禁绿 |
| registry 仍 r6 / UNVERIFIED | 登记 ≠ 可用；新数据集只在 inventory | `data/README.md` |
| E4 / E3+E4 结果全部 retired | **禁止用于 test/E-test**；SEED .6202、Workload .4885 等不得进主表/主图 | `docs/analagent/08-eval.md §8.1.8`、[`notes/e4-retired-2026-11-17.md`](../../notes/e4-retired-2026-11-17.md) |
| `dataset_task_map.yaml` 已补 benchmark 索引（11-17） | `datasets` 仍只覆盖有 manifest 的任务；benchmark 条目不等于 registry 登记 | `data/dataset_task_map.yaml` |
| `docs/30`、`docs/31` 停在 11-12 | 早于五格一次性 test；引用前先看 `p3-test-summary`/`scoreboard` | `docs/30`、`docs/31` |
| 五份 test 预算已用尽 | 新协议/新问题需用户批准 + 新预注册 | `notes/test-budget-2026-11-14.md` |
| Zyma 只有 5 个 test 被试 | 被试聚类 CI [.6138,.9138]（窗级 [.7169,.8171] 仅分析层），不能支撑「超过」 | `notes/zyma-test-calib-2026-11-14.md` |
| TUEV spsw / BCIC feet/tongue | 结构性短板，不必再开新表示路 | §9；`negative-results` |
| 论文仍为骨架 | §1–§7 正文待写；§4.1 需要 A/G 分类表 | `paper/paper1/README.md` |
| `runs/` 体积 | 1.0 GB+（2026-11-14 复核）；缓存不入库，换机需重建 | `runs/INDEX.md` |

---

## 13. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-06 | 建立实现层全流程手册：T1/T2/SEED 的数据/划分/特征/R/F/L/run/指标/审计/复现/接入清单 |
| 2026-11-10 | 补 T1 L E-test、被试级 CI、fixed-N、地板、SEED L |
| **2026-11-17** | **按九数据集 benchmark 重写**：九数据集表与协议、E0–E4/预注册/test 预算、特征缓存表、当前 R/F 现状与 L 历史线、晚期/早期两种 run 形态与 per-trial 缺口、五格一次性 test 结果与失效模式、复现命令、接入清单与风险 |
