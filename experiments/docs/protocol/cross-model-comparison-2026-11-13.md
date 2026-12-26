# 横向对比：REVE / CSBrain（+ Uni-NTFM/CBraMod/LaBraM/BIOT）在本地已做数据集上的使用情况（2026-11-13）

> 目的：把 REVE（NeurIPS 2025, arXiv:2510.21585）与 CSBrain（arXiv:2506.23075）纳入横向对比，
> 并盘点它们**用了哪些数据集**、在**我们做过实验的数据集**上报告了什么数字、协议是否可比。
> 证据等级：我直接读了 arXiv HTML 正文（{检索·全文}）；未读到的地方标【未查证】。
> 结论先行：**这两篇的 TUAB/TUEV/TUSL 都是在 TUEG 语料内预训练**（REVE 还预训练了 TDBRAIN），
> 且 split/窗长/通道与我们不同 → 只能做「同数据集、不同协议」的参考，不能当同条件对比。

## 1. 数据集使用盘点（谁用了什么）

### 1.1 总表

| 数据集（我们跑过的加粗） | REVE | CSBrain | Uni-NTFM | 我们 |
|---|:--:|:--:|:--:|:--:|
| **TUAB** | ✅ | ✅ | ✅ | ✅ |
| **TUEV** | ✅ | ✅ | ✅ | ✅ |
| **BCIC-IV-2a** | ✅ | ✅ | ✅ | ✅ |
| **HMC** | ✅（5 类） | ✅（5 类） | ✅（5 类） | ✅（5 类） |
| **TUSL** | ❌ | ✅ | ✅ | ✅ |
| **TDBrain** | ⚠️ **仅预训练语料**，无下游 | ❌ | ✅ | ✅ |
| **ADFTD** | ❌ | ❌ | ✅ | ✅ |
| **STEW** | ❌ | ❌ | ❌（Uni 的 Workload 是 **Zyma 2019**，不是 STEW） | ✅ |
| FACED | ✅ | ✅ | ❌ | 历史（已暂停） |
| SEED / SEED-V | ❌ | ✅（SEED-V） | ✅（SEED） | 历史（SEED） |
| PhysioNet-MI / SHU-MI | ✅（PhysioNet） | ✅ | ❌ | ❌ |
| ISRUC | ✅ | ✅ | ❌ | ❌ |
| Mumtaz / MentalArithmetic | ✅ | ✅ | ❌ | ❌ |
| CHB-MIT / Siena | ❌ | ✅ | ❌ | ❌ |
| BCIC2020-3 | ✅ | ✅ | ❌ | ❌ |
| SEED-VIG | ❌ | ✅ | ❌ | ❌ |

### 1.2 各篇的完整数据集清单

- **REVE**（10 个下游任务）：PhysioNet-MI、BCIC-IV-2a、TUEV、TUAB、HMC、ISRUC、FACED、Mumtaz、MentalArithmetic、BCIC2020-3。
- **CSBrain**（16 个数据集 / 11 类任务）：BCIC-IV-2a、PhysioNet-MI、SHU-MI、FACED、SEED-V、CHB-MIT、Siena、ISRUC、HMC、BCIC2020-3、SEED-VIG、MentalArithmetic、Mumtaz2016、TUEV、TUAB、**TUSL**。
- **Uni-NTFM**（9 个）：TUAB、TUEV、SEED、**TDBrain**、**ADFTD**、BCIC-IV-2a、Workload（Zyma）、HMC、TUSL。

→ 我们做过的 8 个数据集里，**TDBrain 只有 Uni 做了下游**（REVE 只拿它当预训练语料，CSBrain 没用）；**ADFTD 只有 Uni 做了下游**；
**TUSL 有 CSBrain + Uni**；**STEW 三家都没做**（注意 Uni 的 "Workload" 是 Zyma 2019 mental arithmetic，不是 STEW）。

## 2. 在我们数据集上的报告数字（附协议）

### 2.1 TUAB（2 类异常）

| 方法 | BA | 其他指标 | 协议 |
|---|---:|---|---|
| REVE-Base（fine-tune） | **.8315** | — | 16 双极导联、0.3–75 Hz、重采样 200 Hz、409,455 个 10 s 样本 |
| REVE-L（linear，带 pooling） | .821 | — | 同上；Table 4；无 pooling 时 .809 |
| CSBrain | .8172 | AUC-PR .9005 / AUROC .8957 | 23 导原始→16 双极、200 Hz、409,455×10 s；官方 train/test + 8:2 train/val |
| CBraMod | .8289 | — | 同上 |
| LaBraM-Base | .8140 | — | 同上 |
| Uni-NTFM large（fine-tune） | .8197 | AUC-PR .8982 / AUROC .8964 | 未报告具体窗长/通道（按 LaBraM 系协议） |
| BIOT | .7959 | — | — |
| **我们（F）** | **.7944** | AUC .8843 | **23 导 250 Hz、每 recording 40 窗、Welch bandpower + logreg** |

### 2.2 TUEV（6 类事件）

| 方法 | BA | Kappa | wF1 | 协议 |
|---|---:|---:|---:|---|
| **CSBrain** | **.6903** | .6833 | .8333 | 16 双极导联、0.3–75 Hz、200 Hz、**112,491 个 5 s 样本**（BIOT/LaBraM 划分） |
| REVE-Base | .6759 | .6783 | .8451 | 同上（200 Hz、5 s、16 导） |
| CBraMod | .6671 | .6772 | .8342 | 同上 |
| Uni-NTFM large | .6991 | .7030 | .8466 | 未细报协议 |
| LaBraM-Base | .6409 | .6637 | .8312 | 同上 |
| BIOT | .5281 | .5273 | .7492 | 同上 |
| **我们（shape_et_deep + OOF 调权）** | **.5435** | .4534 | .6949 | 官方 refine：**83,932 train / 29,421 eval、2 s @500 Hz、16 导** |

注意：TUEV 的 **样本数/窗长/采样率/划分**都不同（112,491×5 s @200 Hz vs 113,353×2 s @500 Hz），
BA 不能直接对；我们的 spsw recall = 0，而他们没报告逐类 recall（无法核对 spsw）。

### 2.3 BCIC-IV-2a（4 类运动想象）

| 方法 | BA | 协议 / test 被试 |
|---|---:|---|
| REVE-Base（fine-tune） | **.6396** | 5,184 个 4 s 试次、22 导、250 Hz（划分未在正文明说；【未查证】） |
| CSBrain | .5657 | 5,088 个 [2,6] s 试次、200 Hz；**train 1–5 / val 6–7 / test 8–9** |
| Uni-NTFM large | .5608 | — |
| LaBraM-Base | .4869 | — |
| CBraMod | .5138 | — |
| **我们** | .4997（dev）/ .4024（全 9） | **dev sub01–06 nested**；**test sub07–09 未动** |

⚠️ CSBrain/REVE 的 test 落在 **sub08–09**，正是我们保留的 test 7–9 的子集 → 我们的 .4997 是 dev-only，**不能与他们的 8–9 test 数字比**。

### 2.4 HMC（5 类睡眠）

| 方法 | BA | Kappa | wF1 | 协议 / 被试划分 |
|---|---:|---:|---:|---|
| REVE-Base（fine-tune） | **.7401** | .6982 | .7638 | 4 导、30 s、137,243 epoch、256 Hz；**划分未在正文报告**【未查证】 |
| CSBrain | .7345 | .6818 | .7506 | 同一批 137,243 epoch；**前 100 训练 / 25 验证 / 26 测试**（subject-independent） |
| Uni-NTFM large | .7311 | .6832 | .7572 | — |
| LaBraM-Base | .7286 | .6812 | .7554 | — |
| BIOT | .6862 | .6295 | .7091 | — |
| **我们（test .6814 开发估计）** | .6814 | .6013 | .6902 | 固定 **70/30 = 106/45 被试**；**train-only 最好 .7043**（106 患者 5 折 OOF） |

⚠️ 数据集大小（137,243）与我们完全一致，但 **split 不同**（100/25/26 vs 106/45），且我们的 test 已复用。
**另外**：CSBrain 的 Table 1 把 HMC 写成 “4-class”，但其附录 D.4 明确写 “137,243 labeled samples across five classes”
（W/N1/N2/N3/R）——**以附录的 5 类为准，Table 1 的 4-class 是笔误**（{检索·全文}）。
我们 train-only 的 .7043 才是与他们同“量级”的诚实数字（仍低于 .73–.74）。

### 2.5 TUSL（3 类 bckg/slow/seiz）

| 方法 | BA | Kappa | wF1 | 协议 |
|---|---:|---:|---:|---|
| **CSBrain** | **.8571** | .7828 | .8568 | 23 导、10 s、200 Hz、**245 样本**、**6:2:2 划分**（是否 patient-independent 未说明） |
| Uni-NTFM large | .7844 | .6853 | .7746 | — |
| LaBraM-Base | .7625 | .6407 | .7614 | — |
| CBraMod | .7388 | .6149 | .7453 | — |
| BIOT | .5785 | .2012 | .2394 | — |
| **我们** | .5714（固定 8 患者 test）/ .6718（nested patient 5 折 F） | — | — | **299 段、19 导、10 s @256 Hz、patient-grouped** |

⚠️ 样本数（245 vs 299）、通道（23 vs 19）、划分（6:2:2 vs patient-grouped）都不同；
CSBrain 的 .8571 高度可疑（245 样本 + 未说明 patient-independent + 在 TUEG 上预训练），只能当**上限参考**。

### 2.6 TDBrain / ADFTD / STEW（只有 Uni 或没人做）

| 数据集 | 外部数字 | 我们 | 可比性 |
|---|---:|---:|---|
| **TDBrain** | Uni-NTFM large **83.69**（fine-tune）/ 82.46（linear） | **.8498**（MDD vs healthy，开发）；官方 MDD vs non-MDD **.5601** | Uni 的 2 类标签定义**未报告**；REVE 只在预训练里见过 TDBRAIN（因此 REVE 不是 TDBrain 的干净基线） |

**TDBrain 两类定义的仓库核查（2026-11-13 补）**：

1. 论文给的匿名仓库 `anonymous.4open.science/r/Uni-NTFM-0924` 现已 **401（过期/撤销）**；
2. 公开 GitHub 仓库 `Zhisheng-researcher/Uni-NTFM` 只有 3 个 commit、4 个文件
   （`README.md`、`load.py`、`model.py`、`train.py`），README 明说只提供「部分核心实现」
   （模型、数据加载、训练脚本、基础训练流程）；
3. 全仓库 + 全部历史 commit 检索 `tdbrain / MDD / depress / healthy / label`：**0 命中**；
   `load.py` 是预训练 H5 懒加载器（只返回 data+mask，**没有 label**），`model.py` 无分类头/num_classes，
   `train.py` 是预训练脚本 → **仓库没有任何下游任务代码，因此无法从仓库确认 TDBrain 两类是什么**；
4. 间接线索（**【推断】**）：论文 Table 7 的 “1274 subjects” 正好等于 TDBRAIN 数据集原文的
   **N = 1274**（Sci Data 2022, PMC9198070：1274 名被试 / 1346 个 session，含复测；MDD 426、
   ADHD 271、SMC 119、OCD 75 等，且含 Healthy 与 UNKNOWN 255）→ Uni 用的是**全量队列**，
   不是我们的 MDD-vs-healthy 子集；最可能的 2 类是「健康 vs 精神/神经科患者」，
   但论文与仓库都没写 UNKNOWN/Healthy 的编码方式，**不能断言**；
5. 数据集版本也会影响这个 2 类：数据集原文 Healthy 仅 47（正式诊断口径），
   而本地 V3.1 `participants.csv` 是 HEALTHY=183 / NAN=257 → 样本构成不可考。
6. 进一步核查（谁可能提供了“公开协议”）见 [`notes/tdbrain-public-protocols-2026-11-13.md`](tdbrain-public-protocols-2026-11-13.md)：
   Gour 2023 的 “psychiatric dysfunction” 是 **5 类/3 类**；MENTAL 2024 的二分类是 MDD-vs-HC / ADHD-vs-HC；
   官方 challenge 是 MDD-vs-non-MDD；**没有“全量 1274 的公开 2 类协议”**，
   而 Uni 的对比工作（LaBraM/BIOT/CBraMod/EEGPT/NeuroLM）全都不报 TDBrain → TDBrain 列是 Uni 自跑。

| **ADFTD** | Uni-NTFM large **76.61** | **.5969**（切空间，88 人） | Uni 表 7 写 **65 人**，我们有 88 人 → 子集/协议不同 |
| **STEW** | 三家都没做（Uni 的 Workload 是 Zyma 2018/2019 MAT） | .9167 | **没有外部同数据集对照** |

## 2.7 “Workload” 同名不同数据：三个数据集（2026-11-13 核查）

| 名称 | 来源 | 被试 | 导联/采样率 | 任务/类别 | 我们有吗 |
|---|---|---:|---|---|---|
| **Uni/NeuroLM 的 Workload** | Zyma et al. 2019 | **36** | 19 导 / 500 Hz | 连续减法（serial subtraction）vs 静息 → 2 类 | ❌ 没有 |
| **我们的 STEW** | Lim et al. 2018 STEW | **48** | 14 导 / 128 Hz | SIMKAP 任务 vs rest（2 类） | ✅ 已做（BA .9167） |
| **我们的 Workload_pBCI** | MATB（多属性任务电池） | **15**（12 dev + 3 eval） | 61 导 / 250 Hz | easy / med / diff（3 类） | ✅ 早期实验（3 类） |

**结论**：我们的 “workload” 与 Uni 的 “Workload (Zyma 2019)” **不是同一个数据集**
（被试数、导联、采样率、任务都不同）；因此 Uni 的 Workload 64.16 只能与 Zyma 比，
**不能**与我们的 STEW .9167 或 pBCI 结果并列。
若要同任务对比，需要引入 Zyma 数据集（36 被试/19 导/500 Hz）重跑——记为长期计划的候选（成本：一次 onboarding）。

## 3. 预训练语料与泄漏风险（最关键的一条）

| 模型 | 预训练语料 | 与本地下游数据集的关系 |
|---|---|---|
| **REVE** | 61,415 h / 92 数据集 / 24,274 被试；含 **TUH 平台（14,987 被试 / 26,847 h / 1 个数据集）** 与 Clinic 组（19,290 被试 / 50,581 h / 8 个数据集）；**TDBRAIN 明确出现在其预训练数据来源/许可清单**（GPL-3.0）→ 属于 Clinic 组之一（组内 8 个数据集与来源逐一对应关系未列，此句为【检索·全文】+【推断】） | **TUAB/TUEV 是 TUH 的子集** → 同语料预训练；**TDBRAIN 也进过预训练** → 不能把 REVE 当 TDBrain 的零样本基线 |
| **CSBrain** | **只用了 TUEG**（1,109,545 个 30 s 段、>9,000 h、200 Hz） | TUAB/TUEV/TUSL 都是 TUH 派生 → **同语料预训练** |
| **Uni-NTFM** | 28,000 h / 17,000+ 被试；语料含 TUEG（此前核查） | TUAB/TUEV 同语料风险；TDBrain **不在**其预训练列表（此前核查） |

两篇论文我都检索过 leak/overlap/contamination/exclude 关键词：**都没有“排除下游 recordings”的声明**
（REVE 的 overlap 命中是 patch overlap，CSBrain 的 overlap 命中是无关上下文）。
→ 结论：**REVE/CSBrain 在 TUAB/TUEV/TUSL 上的数字很可能被同语料预训练抬高**，报道时必须写这一条。

## 4. 对我们的直接结论

1. **同条件可比性排序**（从高到低）：HMC（同数据同类别，仅 split 不同）> TUAB（同数据集，窗/通道不同）>
   TUEV（同数据集，窗长/采样/划分都不同）> BCIC（test 被试不同）> TUSL（样本/划分/通道都不同）≈ TDBrain/ADFTD（标签/被试数未报告）。
2. **我们目前的位置**：TUAB/TUEV/HMC 都低于这些预训练模型（HMC train-only .7043 vs .73–.74；
   TUEV .5435 vs .67–.69；TUAB .7944 vs .82–.83），差距主要来自**大模型 + 同语料预训练 + 不同协议**，
   不能简单归因于表示层；
3. **不要拿我们的 TUSL .5714/.6718 去比 CSBrain 的 .8571**，也不要用 REVE 做 TDBrain 基线；
4. **可借鉴的**：他们的统一评测协议（BIOT/LaBraM 的 16 导 200 Hz 预处理）如果能对齐，才值得做一次真正的同协议比较；
   否则横向表只能用来定位差距，不能用来下“谁更强”的结论。

## 5. 顺带修正我们自己的两处引用错误（重要）

| 位置 | 原来 | 核实后 |
|---|---|---|
| scoreboard TUEV 对照 | “Uni 76.25” | **错**：Uni-NTFM 的 TUEV BA 是 **69.91**（fine-tune）/ **62.44**（linear）；**76.25 是 LaBraM 的 TUSL BA**（Uni 表 3） |
| scoreboard TDBrain 对照 | “Uni 82.46” | 82.46 是 **linear probing**；fine-tune 是 **83.69** |
| scoreboard HMC 对照 | “Uni 71.55” | 71.55 是 **linear probing**；fine-tune 是 **73.11** |
| scoreboard TUSL 对照 | “Uni 73.14 linear” | 线性 73.14；fine-tune 是 **78.44** |

（Uni-NTFM 数据来源：arXiv:2509.24222v2 Table 1/2/3；REVE：arXiv:2510.21585v1 Table 1/2/4 与附录 C.6/C.7/C.8；
CSBrain：arXiv:2506.23075v1 Table 1/2 与附录 D.4/D.9–D.11。）
