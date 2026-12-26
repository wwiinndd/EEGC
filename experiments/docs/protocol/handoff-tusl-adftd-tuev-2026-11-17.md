# 新窗口 handoff：TUSL / ADFTD / TUEV dev-only 优化（2026-11-17）

> 本文件是**新窗口唯一入口**。只读本文件 + §2 的 6 个文件即可接上。
> 目标：不改主表、不碰 test，只做 dev-only 优化；收敛后再谈新 test 预注册。
> 硬约束：`INV-035`（测试标签只用于最终评分；E4 禁用）；非 DL 主线；test 已用尽的数据集不得再评。

## 1. 一句话状态

- 三数据集的问题已定位：
  - **TUSL**：19 vs 23 导、patient-grouped vs 无 seed folder 6:2:2、train-only vs 全局归一化；
  - **ADFTD**：88 人/3 类 vs Uni 65 人/3 类、10 s/500 Hz vs 1 s/256 Hz；
  - **TUEV**：协议已对齐，低分主因不是混合窗（P2 clean≈all），而是 gped/pled 类对与表示。
- 下一步：先跑 dev-only 的 TUSL-1/3、ADFTD-1/2、TUEV-1；全部不读 test。

## 2. 新窗口先读（按顺序）

1. 本文件；
2. [`three-dataset-split-methods-and-optimization-2026-11-17.md`](three-dataset-split-methods-and-optimization-2026-11-17.md)（对照方法划分矩阵 + 实验清单）；
3. [`csbrain-tusl-split-audit-2026-11-17.md`](csbrain-tusl-split-audit-2026-11-17.md)（CSBrain 无 seed/全局 z，不可照抄）；
4. [`adftd-65-subject-audit-2026-11-17.md`](adftd-65-subject-audit-2026-11-17.md)（65 人 3 类 vs 2 类，不可混）；
5. [`tuev-clean-mixed-2026-11-17.md`](tuev-clean-mixed-2026-11-17.md)（clean vs mixed 结果）；
6. [`weak-datasets-failure-analysis-2026-11-15.md`](weak-datasets-failure-analysis-2026-11-15.md)（主因/机制）；
7. 规范：`docs/analagent/27-eval-standard.md`、`docs/analagent/24-pipeline-walkthrough.md`。

## 3. 数据与代码入口

| 数据集 | 数据 | 现成工具 | 备注 |
|---|---|---|---|
| TUSL | `/home/argonaut/DataDisk/Epolepsy/TUSL/edf` | `tools/tusl_rf.py`（`anns/edf_segments/feats`）、`tusl_automl.py` | 本地 19 导、256 Hz、10 s 段 |
| ADFTD | `/home/argonaut/DataDisk/ADFTD`（BIDS） | `tools/adftd_rf.py`（`subjects/read_feats`）、`adftd_tangent.py` | 88 人/3 类、19 导 500 Hz |
| TUEV | 缓存 `runs/exp143.../features_biot5s.npz` + `exp161/exp163` | `tools/tuev_theory_diag.py`、`tools/tuev_*` | 16 双极、5 s@200 Hz |

## 4. 先做的三个实验（dev-only）

### TUSL-1：固定 seed 的 patient-level 6:2:2

- 复用 `tusl_rf.py` 的 `anns()` + `edf_segments()`；按患者排序，固定 seed 分层 60/20/20；
- 19 导、10 s、256 Hz；**train-only 全局 z**（不是 CSBrain 的全局含 test）；
- 特征：5 频带 log bandpower + rel + stats；分类器 logreg/LDA；
- 指标：patient-level BA / Kappa / wF1 / 逐类 recall；
- 对比锚点：nested .6718 / 固定 test .5714（历史）；
- 产出：`runs/exp2xx-tusl-split-20261117/` + note；不要读 test。

### ADFTD-1：1 s / 256 Hz + subject-level 聚合（3 类）

- 复用 `adftd_rf.py` 的 `subjects()`；重采样 256 Hz、1 s 非重叠段；
- 每段 5 频带 log bandpower；被试级 = 段特征均值（或中位数）；
- 分层 70/30（61/27）或 LOSO（dev）；
- 指标：subject-level BA/Kappa/wF1；对比现有 .5969；
- 不删人、不做 65 人子集。

### TUEV-1：clean 子集 pairwise（gped/pled）

- 用 `tuev_theory_diag.py` 的 `scan_rec`/`align` 思路；
- 混合窗定义：事件中点 ±2.5 s 内有另一类事件；
- 在 clean train 上训练 gped vs pled，clean val 上评 BA/AUC；
- 若仍 ~.59，则支持“类对本身难”；若升到 .7+，则混合标签是问题；
- 不读 test。

## 5. 禁止事项

1. **不读 test 标签**（`INV-035`）；TUSL/ADFTD/TUEV test 都已使用，不能再评；
2. **不复制 CSBrain 的全局归一化（含 test）/无 seed 随机**；
3. **不为了让数字好看删 test 样本/患者**；清理规则只能基于 train/dev 预先写死；
4. **不把 2 类 AD+HC 与 3 类 A/C/F 混表**；
5. **不把 TUEV 5 s 与事件级任务混表**。

## 6. 需要用户

- TUSL：23 导原始 EDF / CSBrain 245 清单；新 test 批准；
- ADFTD：Uni 65 人清单/预处理；是否允许 2 类副线；临床变量；新 test 批准；
- TUEV：专家盲评 200 窗；是否允许预训练；是否接受事件级任务。

## 7. 交付

每个实验：
- `runs/exp2xx-*/` + `arm.json` + 结果 JSON；
- `notes/<dataset>-<exp>-2026-11-17.md`（含 12 字段划分块、test 状态）；
- `runs/INDEX.md`、`experiments/INDEX.md`、`notes/INDEX.md` 登记；
- 若产生最终数字，更新 `metrics/final_numbers.yaml`（状态 dev）。

## 8. 本轮已执行（2026-11-17 下午，dev-only）

| 实验 | run / 实验号 | 结论一句话 | 笔记 |
|---|---|---|---|
| TUSL-1 | `runs/exp203-tusl-patient-split-20261117` / `EXP-164` | 段级 val BA **.6488 ± .1149**（5 seed，bp95+LDA），与 .6718 同量级；**划分方差是主因**（单次切分跨度 .496–.770）；train-only z 对 bandpower+线性模型**逐位不变** | [`tusl-split-2026-11-17.md`](tusl-split-2026-11-17.md) |
| ADFTD-1 | `runs/exp204-adftd-1s-subject-20261117` / `EXP-165` | 1 s/256 Hz **没有提升**：LOSO 1 s .5525 vs 10 s .6175，配对 Δ −.065 [−.148,+.018] | [`adftd-1s-2026-11-17.md`](adftd-1s-2026-11-17.md) |
| TUEV-1 | `runs/exp205-tuev-clean-pairwise-20261117` / `EXP-166` | clean 与 all 同向 → 混合窗非瓶颈；类对**可分**（holdout BA .772/.AUC .875；去事件通道元数据 .843/.918）；**exp182 的 .592/.585 = cap-3000 抽样，撤销「类对天花板」归因** | [`tuev-clean-pairwise-2026-11-17.md`](tuev-clean-pairwise-2026-11-17.md) |

- 三个 run 均为主口径可复现（重跑 JSON 逐位一致）；test 全部未评分。
- 登记：`runs/INDEX.md` #216–218、`experiments/INDEX.md` EXP-164–166、`notes/INDEX.md` 三行、
  `metrics/final_numbers.yaml` 4 条 `status: dev` 行。
- 需要用户的输入未变（§6）：23 导 EDF/245 清单、Uni 65 人清单、专家盲评、预训练/新 test 批准。

## 9. 第二轮已执行（2026-11-17 晚）：按"外部划分拿不到、先试其他方法"推进

| 实验 | run / 实验号 | 结论 | 是否提升 |
|---|---|---|---|
| TUSL-2 | `runs/exp206-tusl-repeat-cv-20261117` / `EXP-167` | 患者级重复 CV（5 折 × 5 seed）：bp95+**SVM-RBF** 段级 BA **.6833 ± .0078**（基线 .6479，+3.54 pp，5/5 同向）；加特征全部更低 | ✅ |
| ADFTD-2 | `runs/exp207-adftd-hier-20261117` / `EXP-168` | 被试内 z + logreg LOSO **.6546**（+.102 配对 CI [.003,.203]；70/30 不可分辨）；**层级分类失败 ≤.4931** | ⚠️ 仅 LOSO |
| TUEV-2 | `runs/exp208-tuev-ovo-20261117` / `EXP-169` | OvO 耦合 −1.2 pp、先验校正=无操作、gped\|pled 专家覆盖 val +0.6 pp / OOF −1.8 pp | ❌ |

- 登记：`runs/INDEX.md` #219–221、`experiments/INDEX.md` EXP-167–169、`notes/INDEX.md` 三行、
  `metrics/final_numbers.yaml` 2 条 dev 行（TUSL 重复 CV、ADFTD zsubj 转导）。
- 数字变化提示：TUSL 的 dev 主数字从 6:2:2 的 .6488（单次切分口径）更新为重复 CV 的 **.6833**；
  ADFTD 新增 LOSO **.6546**（转导式被试内 z），但 `.5969` 的固定 test 数字不动。
- 仍需要用户：TUSL test 组一次性评分批准、ADFTD 2 类副线批准、TUEV 是否允许预训练（决定"上限"叙事）。

## 10. 第三轮已执行（2026-11-17 傍晚）：嵌套 CV / 组合特征 / 稀有类

| 实验 | run / 实验号 | 结论 | 是否提升 |
|---|---|---|---|
| TUSL 嵌套 CV | `runs/exp209-tusl-nested-20261117` / `EXP-170` | 嵌套（无选择偏差）**.6687 ± .0233**；固定集成 **.6876 ± .0083**；.6833 的选择偏差 ≈ +.015 | ✅（相对基线 .6479 +4.0 pp） |
| ADFTD zsubj⊕mean | `runs/exp210-adftd-zsubj2-20261117` / `EXP-171` | **LOSO .6601 [.552,.755] / 70-30 .6681**，配对 Δ +.1075 [.025,.194] | ✅（两口径同时升） |
| TUEV 稀有类 | `runs/exp211-tuev-rare-20261117` / `EXP-172` | spsw 权重/逐类权重/专家覆盖在 cap-8k 基线上全负 | ❌ |
| TUEV 逐类权重（全量） | `runs/exp213-tuev-pcweights-20261117` / `EXP-173` | val .6164（+0.6 pp）、OOF .6111（+1.0 pp），但配对 CI [−.046,+.041] 跨 0、Kappa −.045 | ❌ 噪声级 |
| TUEV clean vs all（图数据） | `runs/exp212-tuev-clean-repro-20261117` / `—`（aux） | 6 类 .5901(all) vs .5895(clean)；gped/pled .7749 vs .7571 | 复现，无新结论 |

- 登记：`runs/INDEX.md` #222–226、`experiments/INDEX.md` EXP-170–173、`metrics/final_numbers.yaml`
  新增 2 条 dev 行（TUSL 集成 .6876、ADFTD zsubj⊕mean .6601）。
- 图：新增 `figures/fig07_tuev_clean_vs_all`、`figures/fig08_dev_optimization_ladder`（均由
  `tools/figures_build.py` 生成）；`docs/analagent/24-pipeline-walkthrough.md` §2.1.1 增 dev 进展表。
- **TUSL / ADFTD 的 dev 最好数字已更新**；TUEV 不变（仍是 .6011/.6104）。

## 11. 第四轮已执行（2026-11-17 晚，TUEV 冻结）

TUEV 按要求冻结（不再动）。TUSL/ADFTD 继续：

| 实验 | run / 实验号 | 结论 | 是否提升 |
|---|---|---|---|
| TUSL 信号层 | `runs/exp214-tusl-preproc-20261117`、`runs/exp216-tusl-bip-20261117` / `EXP-174` | **纵向双极(8 对) + 5 带 + SVM：段级 .7438 ± .0136（嵌套 .7234 ± .0287）**；CAR→双极与双极逐位相同；滤波/5 s/6 带无益 | ✅ |
| ADFTD 新特征 + 嵌套 | `runs/exp215-adftd-nested-20261117` / `EXP-175` | 固定最好 zsubj⊕mean⊕entropy LOSO .6746，但**嵌套 LOSO 回到 .6601**（= zsubj⊕mean），熵/自相关增益不通过 | ❌（保持 .6601） |

- 数字更新：TUSL dev 主数字 → **.7438（固定）/ .7234（嵌套）**；ADFTD dev → **.6601（嵌套复核通过）**。
- 登记：`runs/INDEX.md` #227–229、`experiments/INDEX.md` EXP-174/175、`metrics/final_numbers.yaml`
  新增 TUSL 双极行并给旧行加「已被超过」注记、`docs/24` §2.1.1 dev 表更新、`figures/fig08` 重建。
- 第五轮（同日）：把 TUSL 的双极搬到 ADFTD → **负结果**（bip LOSO .5258 vs ref .6601；
  拼接 .6393；嵌套 .6983 但 CI [−.019,+.105] 跨 0），`runs/exp217-adftd-bip-20261117` / `EXP-176`；
  → TUSL 的双极增益是**任务/数据特定**的，不能当通用预处理。
- 下一步：TUSL 双极协议可做预注册候选（用 TUSL-1 留出的 8 患者 test，需用户批准）；
  ADFTD 若要再上一层，方向应是"空间滤波+被试内归一"的组合，而不是把 TUSL 的双极搬过来。

## 12. 第六轮已执行（2026-11-17 深夜）：TUSL 耦合特征 / ADFTD 空滤+2 类副线 / TUSL 预注册

| 实验 | run / 实验号 | 结论 | 是否提升 |
|---|---|---|---|
| TUSL 双极耦合特征 | `runs/exp218-tusl-coh-20261117` / `EXP-177` | 相干 −4.8 pp、协方差 −2.4 pp（299 段上过拟合）；嵌套 .7123 < .7234 | ❌ |
| ADFTD 空间滤波 | `runs/exp219-adftd-spatial-20261117` / `EXP-178` | 3 类 ref .6601 / CAR .6595 / 小 Laplacian .5960；嵌套 .7005 但配对 CI [−.025,+.118] 跨 0 | ❌（保持 .6601） |
| ADFTD 2 类副线 | 同上 / `EXP-178` | **AD vs HC（65 人）LOSO .8099 [.706,.905] / 70-30 .7879** | ✅ 新线（单列） |
| TUSL 预注册 | `notes/preregistration-tusl-bipolar-2026-11-17.md` | 冻结「双极+5 带+SVM」，test=8 患者/105 段；**等批准** | ⏸ 挂起 |

- 登记：`runs/INDEX.md` #231–232、`experiments/` EXP-177/178、`notes/INDEX.md` 两行（含预注册）、
  `metrics/final_numbers.yaml` 新增 2 类副线 dev 行（.8099）；`docs/24` §2.1.1 同步。
- 提醒：**2 类副线不得与 3 类混表**，也不等于 Uni 的"65 人 3 类"。
- 待用户：批准 TUSL test 一次性评分（1 次预算）；批准后按预注册脚本执行并回填 final 行。

## 13. 第七轮（2026-11-17 收尾）：TUSL test 一次性评分 + ADFTD 3 类亚型特征

| 事项 | run / 实验号 | 结论 |
|---|---|---|
| **TUSL 新协议一次性 test**（用户已批准） | `runs/exp220-tusl-bip-test-oneshot-20261117` / `EXP-179` | **BA .7062（患者级 CI [.533,.828]）/ K .5167 / wF1 .6849**；逐类 bckg .585 / slow .700 / seiz .833；预测先冻结 sha256 再评分；test 已用尽 |
| ADFTD 3 类 A/F 亚型 | `runs/exp221-adftd-subtype-20261117` / `EXP-180` | +grad LOSO .6808（+2.1 pp），但**置换检验 p=.074（500 次）未通过** → **ADFTD 3 类 dev 最好仍是 .6601** |

- 口径确认：更新的方法里 **Uni-NTFM 是 65 人 3 类**，LEAD/ADformer 是 65 人 2 类（剔除 FTD）
  → 3 类仍是主口径；2 类副线（.8099）单列。
- 数字更新：TUSL final → **.7062**（`tusl-f-e2-bipolar-final`，旧 .5714 保留为历史）；
  ADFTD dev → **.6808（边缘）**，保守基座 .6601。
- 同步：`metrics/final_numbers.yaml`（49 行）、`docs/24` §2.1（TUSL final 行）与 §2.1.1、
  `figures`（fig02/03/04 的 TUSL Ours 改为 .7062、fig08 加 ADFTD +grad 柱）、
  `notes/test-budget` 更新（TUSL 两次已用尽）、`notes/INDEX` 两行。

## 14. 决定记录（2026-11-17）：TDBrain 维持现状

- 用户决定：**TDBrain 不重做**（不做官方 MDD-vs-non-MDD、不换划分）；
- 对外口径固定为：A 口径（健康 vs 已就诊）**.8498**（dev，健康-有病轴）+ 官方 MDD vs non-MDD **.5601**；
  与 Uni `.8369/.8246` 不可比（口径未报告）；
- 九任务图 TDBrain 只画实线（.8498，`*` dev），无 test 虚线；
- 依据：[`ours-numbers-audit-2026-11-17.md`](ours-numbers-audit-2026-11-17.md) §3/§5。
