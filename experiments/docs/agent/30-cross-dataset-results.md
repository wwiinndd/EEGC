# 30 · 跨数据集指标结果（历史快照，截至 2026-11-12）

> **2026-11-17 状态**：本页是 **2026-11-12 的历史快照**，早于五份同协议一次性 test。
> 当前九数据集的结果与判定以
> [`notes/p3-test-summary-2026-11-14.md`](../../notes/p3-test-summary-2026-11-14.md)、
> [`notes/scoreboard-2026-11-13.md`](../../notes/scoreboard-2026-11-13.md)、
> [`notes/comparability-table-2026-11-14.md`](../../notes/comparability-table-2026-11-14.md) 为准。
> 本页只保留作历史对照，**不得**作为当前对外数字来源；本次只加状态与指针，不改历史数字。
> 最后更新：**2026-11-17**。
>
> ⛔ **E4 注（2026-11-17，`INV-035`）**：本页涉及“有标签组合 / E4 / P20”的数字（T1/T2/SEED/DEAP/Workload）
> 全部 retired，不得进主表/主图；E3 结果不受影响。见 [`notes/e4-retired-2026-11-17.md`](../../notes/e4-retired-2026-11-17.md)。

> ⚠️ **DEAP 警告（2026-11-12）**：本页 DEAP 的 valence/arousal 数字（§4.6、§4.7）
> 基于 `data_preprocessed_python/*.dat` 的损坏标签（部分 `9−x`），**全部作废**。
> 修正标签后的 G-dev 方向反转（valence > arousal），见
> [`34-deap-valence-prereg.md`](34-deap-valence-prereg.md) 与
> [`notes/deap-python-label-corruption-2026-11-12.md`](../../notes/deap-python-label-corruption-2026-11-12.md)。
> Workload/T1/T2/SEED 不受影响。

> 覆盖：T1（BNCI2014-004，2 类 MI）、T2（BNCI2014-002，4 类 MI）、SEED（3 类情绪）、DEAP（2 类情绪）。
> 口径警告：不同数据集的任务/单位/数据预算/层不同，**只能在同一数据集、同一层内比较**；
> 跨数据集的“高低”只作方向性观察。统一标准见 [`27-eval-standard.md`](27-eval-standard.md)。

## 1. T1（2 类运动想象；trial 级；chance .5）

| 条件 | 数据 | BA(ITT) | 备注 |
|---|---|---:|---|
| F（V0） | G-dev 3 折 | .5708 | EXP-007 S1 |
| F（V0） | E-test 3 被试 / 1,240 | **.6476** | EXP-026 |
| F-adapt（E3） | G-dev | **.6934** | EXP-034 |
| F-adapt（E3） | E-test | **.6879** | EXP-034 |
| R（规则） | G-dev 200 | .6018 | EXP-013/029 |
| R（规则） | E-test 1,240 | .6416 | EXP-019 |
| L（LLM） | 200（G-dev） | .5869 | 采样 200 |
| L（LLM） | E-test 1,240 | .6363 | EXP-035 |

## 2. T2（4 类运动想象；trial 级；chance .25）

| 条件 | 数据 | BA(ITT) | 备注 |
|---|---|---:|---|
| F（V0） | G-dev 10 折 | **.6450** | EXP-022 |
| F（V0） | E-test 4 被试 / 640 | .4922 | EXP-024（塌缩） |
| F-adapt（E3） | G-dev | **.7606** | EXP-030 |
| F-adapt（E3） | E-test | **.5891** | EXP-030 |
| R（规则） | G-dev 1,600 | .5906 | EXP-021 |
| R（规则） | E-test 640 | .5271 | EXP-021 |
| L（LLM） | 200 | .5250 | EXP-023 |
| L（LLM） | E-test 640 | .5236 | EXP-031 |

## 3. SEED（3 类情绪；clip 级；chance .3333；G-dev 11 折 / E-test 4 被试）

| 条件 | 层 | G-dev | E-test |
|---|---|---:|---:|
| LDA 310-D | E2 | .4838 | .4347 |
| F-v1（全局空间） | E2 | .4389 | .4819 |
| F-v2（任务空间） | E2 | .4697 | 未跑 |
| R-v1（AB-R-SEED） | E2 | .4121 | .3972 |
| R-v2（通道无关） | E2 | .3990 | 未跑 |
| LDA | E3（无标签归一化） | **.6566 / .7273**（vote/fm） | — |
| LDA | E3+E4 N=30 | **.7177 / .8301** | — |
| LDA | E3+E4 N=20（预注册） | .6960 / .8131 | **.6202 / .8376** |

（E0 .7212/.7354、E1 .6020/.6364、E2 .5333/.5111，均为 1000/类。）

## 4. DEAP（2 类情绪；clip 级；chance .5；24 被试 LOSO）——⚠️ 全部作废（标签损坏）

| 条件 | valence | arousal |
|---|---:|---:|
| R（规则） | .5104 | .4870 |
| R + E3 归一化 | .4900 | .4835 |
| F（段级） | .4814 | .5141 |
| F（clip 投票） | .4615 | .5368 |
| LDA E2 | .5068 | .5029 |
| LDA E3 | .4853 | .5215 |
| **LDA E3+E4 N=20** | **.5358** | **.5672** |

## 4.5 Workload_pBCI（3 类 mental workload；chance .333；12 被试 LOSO）

| 条件 | BA(ITT) |
|---|---:|
| E0 within-subject | **.8977** |
| E2 cross-subject | .4825 |
| E3 只归一化 | **.5758** |
| E3+E4 N=40 | **.5971** |
| F（12 plans，2 s epoch） | .4612（fold .358–.529） |
| R（C-007 先验） | .3108（负结果） |

→ Workload 上 **E3 > E2 > F > R**；F 的 12-plan 空间没有超过基线，R 的 C-007 先验不迁移。

## 4.6 E-test 确认（EXP-057，2026-11-12）

| 数据集 | N | G-dev | E-test vote | E-test fm |
|---|---:|---:|---:|---:|
| DEAP valence | 20 | .5358 | **.4990** | .4729 |
| DEAP arousal | 20 | .5672 | **.4348** | .4727 |
| Workload | 40 | .5971 | **.4885** | .4885 |

→ **G-dev 的增益没有在 held-out 被试上复制**（DEAP 近 chance、Workload 仍高于 chance 但大幅下降）；
E-test 被试少（8/3）是限制，但不能据此写成“有效”。

### 4.7 DEAP 诊断（EXP-059）——**已作废（标签损坏）**

- 旧标签来自 `.dat`（部分 `9−x`），下面结论全部不成立：
  - ~~标签：960 trial 中 high 197 / low 752（4:1）、近中性 13–24%~~（修正后 valence 515/434）；
  - ~~valence 都接近 chance~~（修正后 valence E2 .5444 是唯一正向）；
  - ~~arousal 可达 E2 .554~~（修正后 gt5+logreg E2 .4527）；
- 保留本段只为记录“损坏标签如何误导诊断”；有效结论见
  [`34-deap-valence-prereg.md`](34-deap-valence-prereg.md) §2.2。

### 4.8 DEAP 修正标签后的 32 被试 LOSO（EXP-060，2026-11-12）

协议 A（预注册，只跑一次）：trial 级 7 维特征（5 频带均值 + DASM/RASM），logreg(balanced)，
leave-one-subject-out × 32；labels 取自 `.mat`。

| arm | n | BA | 95% CI | 判定 |
|---|---:|---:|---|---|
| valence / gt5（主） | 1,264 | **.4944** | [.4631, .5240] | **FAIL** |
| arousal / gt5 | 1,263 | .4824 | [.4296, .5360] | null |
| valence / subject_median（E2†） | 1,262 | .5324 | [.5074, .5604] | 描述性 |
| arousal / subject_median（E2†） | 1,250 | .5032 | [.4785, .5283] | null |

→ 修正标签后，该特征组合在 **gt5 主端点口径**下没有跨被试 valence/arousal 解码证据；
G-dev 的 valence .5444 未在 A 复制；`subject_median` 次要臂 .5324（E2†）不作成功声明。
DEAP 32 被试已被 A 用过，内部无干净 holdout；
下一步只能走外部数据（B）。详见 [`34`](34-deap-valence-prereg.md) §11 与
[`EXP-060`](../../experiments/EXP-060-deap-valence-loso/README.md)。

## 5. 跨数据集观察

> ⚠️ 本节凡涉及 DEAP 的条目（F 弱、归一化 −2~+2 pp、N=20 的 +3~6 pp、R 接近 chance、
> 数据利用率等）都建立在损坏标签上，**作废**；只保留 T1/T2/SEED/Workload 的观察。
> DEAP 需按 [`34-deap-valence-prereg.md`](34-deap-valence-prereg.md) 重做。

1. **F 的强弱依数据集而定**：T2/T1（运动想象、trial 级）F 强（.645/.648）；
   SEED/DEAP（1 s 段、情绪）F 弱甚至低于 chance。
2. **E3 归一化不是普适的**：T1 +6.2 pp、T2 +11.6 pp、SEED +12.3 pp（vote）；
   **DEAP 反而 −2~+2 pp**——数据集相关，不能写成通用结论。
3. **有标签组合在 SEED 收益最大**（N=30 fm .830），T1/T2 只有 +0.2~0.9 pp（trial 级、标签少），
   DEAP 只有 N=20 时 +3~6 pp。
4. **R 在所有数据集都弱**（T2 .59 最好，SEED/DEAP 接近 chance）；规则先验没有稳定超过 LDA/F。
5. **L 只在 T1/T2 有小幅优势**（.64/.52），成本高，按用户决定暂缓。
6. 数据利用率：SEED 29.7%（clip 100%）、T1 56.4%、T2 100%、DEAP 53.4%。

## 6. 不可比点（必须随表引用）

- T1/T2 是 trial 级（一个 epoch 一个样本），SEED/DEAP 是 1 s 段 + clip 聚合；
- 各数据集数据预算不同（SEED F/R 用 60/类；E3/E4 用 1000/类；T1/T2 用全 dev）；
- 标签定义不同（2/3/4 类；DEAP 是 >5/<5 二分；SEED 是离散三类）；
- 通道映射均为 curated（SEED/DEAP 未独立核验）；
- E-test 使用次数不同（SEED 3 次、T1/T2 各若干次），每条件只应一次。

## 7. 下一步对齐（历史；2026-11-17 注：已被九数据集 benchmark 取代）

> 2026-11-13 起，下一阶段已从本页四数据集转为九数据集 benchmark（TUAB/TUEV/BCIC/HMC/
> Zyma/TDBrain/ADFTD/TUSL/STEW），见 `notes/alignment-inventory-2026-11-14.md` 与
> `notes/preregistration-5datasets-2026-11-14.md`。本节保留作当时的计划记录。


1. 每个数据集先补 **E0/E1/E2** 同层基线（T1/T2 已有；DEAP 有 E0/E2；SEED 全）；
2. R/F 在 DEAP/SEED 上按同预算重跑（R/F 的 60/类 vs 1000/类）；
3. 新数据集（SEED-VII/FACED）先做 adapter + 标签映射审计，再进表。
