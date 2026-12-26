# TDBRAIN 的公开 2 类协议核查：Uni-NTFM 到底照搬了什么？（2026-11-13）

> 问题：Uni-NTFM 的 TDBrain（2-class, 1274 subjects, "Psychiatric Dysfunction Classification"）
> 用的是哪两个类？是否存在他们照搬的公开 benchmark 协议？
> 结论先行：**没有找到可照搬的公开「2 类」协议**。Uni 的 TDBrain 2 类是自定义且未报告的；
> 他们对比的 11 个工作**全都不报告 TDBrain**，所以 Table 2 的 TDBrain 列是他们自己跑的。
> 建议：TDBrain 用我们自己的三种定义分别报数，Uni 的数字只作参考并标注「口径未报告」。

## 1. 仓库层面：拿不到（已在 cross-model 笔记记录）

- 论文匿名仓库 `anonymous.4open.science/r/Uni-NTFM-0924` → **HTTP 401（失效）**；
- 公开 GitHub `Zhisheng-researcher/Uni-NTFM` 只有 4 个文件、3 个 commit，README 明说「部分核心实现」；
- 全历史检索 `tdbrain/MDD/depress/healthy/label` = **0 命中**；`load.py` 无 label，`model.py` 无分类头；
- 论文 v1/v2 正文与附录（Table 7）都只写 "Psychiatric Dysfunction Classification, 2-class, 1274 subjects"。

## 2. 他们对比的那些工作用了什么数据集（是否报告 TDBrain）

| 对比工作 | 下游数据集 | 是否用 TDBrain |
|---|---|---|
| LaBraM-Base (arXiv 2405.18765) | TUAB、TUEV、SEED（TUSL 仅出现在 TUEG 预训练语料描述里） | ❌ |
| BIOT (arXiv 2305.10351) | TUAB、TUEV | ❌ |
| CBraMod (arXiv 2412.07236) | TUAB、TUEV、SEED、PhysioNet-MI、BCIC-IV-2a、SHU-MI、FACED、ISRUC、Mumtaz2016 | ❌ |
| EEGPT (NeurIPS 2024) | BCIC-2A、BCIC-2B、Sleep-EDFx、PhysioP300、TUAB、TUEV | ❌ |
| NeuroLM (arXiv 2409.00101) | TUAB、TUEV、SEED、HMC、Workload、TUSL | ❌ |
| SPaRCNet / EEGNet / CNN-Transformer / EEGConformer / FFCL / ST-Transformer / ContraWR | 各自原始论文面向 TUH/SEED/sleep 等，**均无 TDBrain** | ❌ |

→ **TDBrain 列没有「别人报告过的数字」可抄**：Uni 必然是自己跑了这些 baseline（这也解释了为什么
他们的 TDBrain 数字连 SPaRCNet/EEGNet 这种任务模型都有，而这些模型原论文根本不碰 TDBrain）。

## 3. 公开 TDBRAIN「精神障碍」任务到底长什么样

| 来源 | 任务定义 | 类别/样本 | 指标 |
|---|---|---|---|
| **数据集原文**（van Dijk 2022, Sci Data, PMC9198070） | 只提供数据库：1274 被试 / 1346 session；indication 表：MDD 426、ADHD 271、SMC 119、OCD 75、…、**UNKNOWN 255、Healthy 47** | 无预设 2 类任务 | — |
| **Gour et al. 2023**（Brain Informatics 10:25，[*Psychiatric dysfunction via raw and imbalanced EEG*](https://doi.org/10.1186/s40708-023-00201-y)） | **5 类**：Healthy / MDD / ADHD / SMC / OCD；另做 **3 类**（MDD/ADHD/SMC）；窗口级 + 患者级 | 与数据集表一致（Healthy 47） | Accuracy / F1（**不是 BA**） |
| **MENTAL 2024**（Brain Informatics 11:26, [DOI](https://doi.org/10.1186/s40708-024-00240-z)） | 二分类「one disorder vs healthy」：MDD(360) vs HC(47)、ADHD(234) vs HC(47)；「one disorder vs all disorders」；3/5 类多分类 | 1274；HC=47 | Accuracy |
| **官方 TDBRAIN Challenge**（Rules v1.1） | 诊断 track：**MDD vs non-MDD**，BA，盲测 held-out N=60，阈值 >70% | 311 / 725（我们本地 clean 口径） | Balanced Accuracy |
| **CoSupFormer 2025**（arXiv 2509.20489） | **PD(25) vs HC(25)** 子集，eyes-closed，subject-independent split | n=50 | AUPRC 等 |

**关键点**：

1. "Psychiatric Dysfunction" 这个名字来自 **Gour et al. 2023**，但 Gour 是 **5 类/3 类**，**不是 2 类**；
2. 公开文献里的 TDBRAIN 二分类是「**某一个障碍 vs 健康**」（MDD-vs-HC 用 47 个 HC）或「**PD vs HC**」，
   以及官方 challenge 的「**MDD vs non-MDD**」——**没有一个是「全量 1274 的 2 类」**；
3. Uni 的 "2-class + 1274 subjects" 最可能是把 Gour/MENTAL 的多类任务**自行二值化**（例如 healthy vs 其余），
   但**没有任何公开文本或代码写出这个二值化规则** → 只能标【推断】，不能当协议。

## 4. 数据集版本问题（为什么连“复现”都做不到）

| 口径 | Healthy | MDD | UNKNOWN/NAN | 总数 |
|---|---:|---:|---:|---:|
| 数据集原文 / Gour / MENTAL | **47** | 426（Gour/MENTAL 表）| 255 | 1274 |
| 我们本地 V3.1 `participants.csv` | **183** | 322 | 257 | 1303 unique ID（1363 行） |
| 我们匹配到 BDF 的 clean 子集 | 179 | 322 | — | 1106 clean / 1036 matched |

→ 即使知道「healthy vs 其余」，也无法复现 47 个 healthy（V3.1 已更新为 183），
样本构成、类别比例、UNKNOWN 处理方式都不一样。

## 5. 决定（按用户指示：找不到就报我们自己的定义）

TDBrain 对外**同时给出我们的三种定义**，并把 Uni 的 82.46/83.69 标为「口径未报告，不可比」：

| 我们本地口径 | n（类） | 结果（开发估计） | 与公开口径的关系 |
|---|---:|---|---|
| **A. MDD vs healthy** | 490（311/179） | BA **.8498**（切空间，eval 一次） | 公开文献最常见的二分类（但 HC 用 47 vs 我们 179） |
| **B. healthy vs 其他 clean 诊断** | 1036（179/857） | BA **.7312**（bandpower，eval 一次） | 最接近「psychiatric dysfunction = healthy vs patient」的二值化 |
| **C. MDD vs non-MDD（官方）** | 1036（311/725） | BA **.5601**（eval 首次） | 官方 challenge 同定义 |
| D. MDD vs 其他诊断（剔 healthy） | 857（311/546） | BA **.5793** | MDD 特异性检查 |

**推荐写法**：

- 与 Uni/外部模型比较时，用 **B（healthy vs 其他诊断）** 作为「psychiatric dysfunction」的对应口径，
  并注明「Uni 的 2 类未见定义，若其是 healthy vs patient 可对照 B，但 HC 数量不同」；
- **A** 作为我们方法学上的最强结果，但必须同时说明它是 health-vs-patient 轴（exp121）；
- **C** 作为官方可核对口径，单独一行，不与 A/B 混。
