# 九任务审计台账（2026-12-03）

> 目的：把散落在 notes/runs/experiments 里的审计事件汇总成一张可核对的表，
> 用于论文 §4.5「审核与协调的实际作用」。
> 收录标准：有明确 finding、且导致修正/停止/改口径/改措辞的事件；不收录普通实验日志。
> 角色层（pilot report）与过程层（九任务）分开统计，避免把 smoke run 当成主结果审计。

## A. 九任务过程审计（19 项）

| # | Task | 审计 | Finding | 严重度 | 结果/影响 | 来源 |
|---|---|---|---|---|---|---|
| 1 | TUAB | 泄漏审计 | 无直接标签泄漏，但 eval 被 B/E3 看过后再设计 R/F；F .7811 是开发估计 | 中 | 措辞改为 dev estimate | notes/tuab-leakage-audit-2026-11-12.md |
| 2 | TUAB | 预测/CI 审计 | CI 未按患者聚类 | 中 | CI 口径重算 | notes/predictions-gap-audit-2026-11-17.md |
| 3 | TUEV | 协议审计 | 标注是每通道的、6 类不平衡、.htk 预计算特征、47G；协议未定 | 高 | 暂停实验，先写 task card | notes/tuev-audit-2026-11-13.md |
| 4 | TUEV | 全文数字审计 | 表 8 写 83,932/29,421 窗、2 s@500 Hz，与本文 112,237 窗、5 s@200 Hz 冲突 | 高 | 表 8 修正 | notes/fulltext-audit-2026-11-26.md A-03 |
| 5 | TUEV | 全文数字审计 | 「recall 范围最宽的是 TUEV」错误（HMC 更宽） | 中 | 正文修正 | 同上 A-02 |
| 6 | TUEV | 预测/CI 审计 | 聚类单位无法声明 | 中 | 标注不可算 CI | notes/predictions-gap-audit-2026-11-17.md |
| 7 | SEED | E-test 复用 | E-test 已被用 3 次 | 中 | 停止继续在 E-test 上调参 | notes/agent-collaboration-log-2026-11-12.md |
| 8 | TDBrain | 公开协议审计 | 没有可照搬的公开 2 类协议；3 种定义；healthy-vs-patient .8498 vs MDD-vs-non-MDD .5601 | 高 | 同时报 3 种定义；Uni 不可比 | notes/tdbrain-public-protocols-2026-11-13.md |
| 9 | ADFTD | 65 人审计 | Uni 的 65 人 3 类不可复现；原始 88 人/3 类；没有 split；不能删 FTD 去凑 65 | 高 | 保留 88 人 3 类；2 类单列 | notes/adftd-65-subject-audit-2026-11-17.md |
| 10 | ADFTD | 规则反转 | 0.5–45 Hz 带通反而有害（.5295/.5265 vs raw .6601） | 中 | 写回规则库；最终 plan 不用带通 | draft §4.5.1 |
| 11 | BCIC | 转导复评 | CORAL 方向用反，exp192 .6623 无效；正式 .5851 | 高 | 无效 run 保留并披露；正式结果 exp193 | notes/bcic2a-test-transductive-2026-11-14.md |
| 12 | BCIC | 口径审计 | .5851 被写成「零样本跨被试」，实际是 EA+CORAL+自训练（转导） | 高 | 改为「跨被试」；表 9 标转导 | notes/fulltext-audit-2026-11-26.md A-06 |
| 13 | BCIC | 预测/CI 审计 | CI 重采样单位是 trial，不是被试 | 中 | CI 口径重算 | notes/predictions-gap-audit-2026-11-17.md |
| 14 | Workload | 校准审计 | 窗级 bootstrap 被当成 95% CI，非被试聚类 | 中 | 改为被试聚类 [.6138,.9138] | notes/zyma-test-calib-2026-11-14.md |
| 15 | Workload | test 复用 | test 已读 3 次 | 中 | 披露；.7690 标 transductive/reused | 同上 |
| 16 | HMC | 划分更正 | 训练脚本硬编码 SN001–SN100，漏 SN101/102；数字 .6997→.7015（OOF）、val .6972 | 高 | 改为 sorted[:100]；旧 run 标 superseded | notes/hmc-split-correction-2026-11-14.md |
| 17 | TUSL | CSBrain 划分审计 | 无 split JSON、无 seed、全局归一化含 test；.8571 不可直接比 | 高 | 不做同子集；.8571 只作上限参考 | notes/csbrain-tusl-split-audit-2026-11-17.md |
| 18 | TUSL | 协议审计 | folder-level shuffle 无 seed，245 样本清单未发布 | 高 | 用 patient-grouped、train-only norm | 同上 |
| 19 | TUSL | 结果口径 | 我们的 .7625 与 CSBrain .8571 设置不同，不能宣称同条件 | 中 | 标注「协议对齐、非同子集」 | 同上 |

**小计**：19 项；高 9、中 10；9/9 任务至少 1 项；8 项若未修正会得到错误/不可比的结果
（TDBrain 轴、BCIC CORAL、HMC 划分、TUSL 全局归一化、ADFTD 65、TUAB eval 复用、TUEV 表 8、Workload CI）。

## B. 规则/空间审查（27 项 findings）

| 审查 | 轮次 | findings | 高 | 中 | 低 | 首轮直接通过 | 结果 |
|---|---|---:|---:|---:|---:|---|---|
| SEED v1 | round1 needs_revision → round2 pass | 9 | 1 | 5 | 3 | 否 | 9/9 resolved |
| SEED v2 | round1 needs_revision → round2 needs_revision → round3 pass | 7 | 1 | 3 | 3 | 否 | V2/V3 在 round2 未清，round3 pass |
| DEAP | round1 needs_revision → round2 pass + 1 new | 10+1 | 3 | 4 | 4 | 否 | 10/10 resolved，E1 修复 |
| **合计** | 5 轮 | **27** | **5** | **12** | **10** | **0/2 版本** | — |

SEED 的 2 个 high：
- v1 F1：PR-005 的 statement 含「快乐时下降」，provenance 未列该句；
- v2 V1：ua=0 时 s_neg==s_pos，positive 恒不可选（规则不可执行）。

DEAP 的 3 个 high：
- D1 多折参数未记录；D2 inner/final 弃权规则不一致；D3 valence 允许 ua=0,w=0 退化模型。

## C. 团队报告双审计（3 项 findings）

| Run | Round 1 | findings | 结果 |
|---|---|---|---|
| exp005-104736 | 0/2 pass | 2 中：class_balance 推导算式错误；commands_run 省略 | 退回；后续 124748 重跑 |
| exp005-124748 | 2/2 pass | 0 | 首轮直接签发 |
| exp005-141739 | 1/2 pass | 1 中：evidence pointer 缺失 | 第 2 轮 2/2 pass，修订后签发 |

**小计**：3 份报告；1 份首轮直接通过（33%）、1 份修订后通过、1 份退回/重跑；3 个 findings，全部中；
3/3 不修正都无法签发；没有一个是「数字算错」——数字均被独立重算正确。

## D. 全文/数字审计（22 项）

`notes/fulltext-audit-2026-11-26.md`：22 个问题（A-01…A-07、B-01…B-15），其中 4 个 P0：
中文缺字、TUEV recall 范围、TUEV 表 8 规模、BCIC 零样本措辞。
其余包括引用缺失/错年、重复 label、孤儿表、n=2,990 vs 2,993、Zyma/Workload 命名等。

## E. 证据层审计（系统性）

`notes/predictions-gap-audit-2026-11-17.md`：
- runs/ 214 个目录；130 个有 arm.json；**127/130（97.7%）没有任何 prediction 文件**；
- 有 arm.json 且有逐 trial 预测的只有 3 个；
- 7 个结果级 run 做确定性回放：聚合逐位一致（最大差 0，一个 4.4e-16）；
- 但 2 个 CI 用错 resample 单位（BCIC trial、Zyma 窗）、1 个未按患者聚类（TUAB）、1 个无法声明（TUEV）；
- 处理：新增 `make verify-predictions` 门禁；7 个脚本改为运行即写预测；3 处 CI 重算。

## F. 汇总（可用于论文）

| 层 | 覆盖 | findings | high | 首轮直接通过 | 影响 |
|---|---|---:|---:|---|---|
| 九任务过程审计 | 9/9 tasks | 19 | 9 | — | 8 项会改变数字/结论 |
| 规则/空间审查 | SEED v1/v2 + DEAP | 27 | 5 | 0/2 版本 | 规则冻结前修订 |
| 团队报告双审计 | 3 pilot reports | 3 | 0 | 1/3 | 1 修订、1 重跑 |
| 全文/数字审计 | 论文 | 22 | 4 P0 | — | 表/引用/口径修正 |
| 证据层审计 | 130 arm runs | 127 缺证据 + 4 CI 问题 | 高 | — | 新增门禁 |

**一句话**：九任务里没有一项是「首轮直接接受、未留审计痕迹」的；高严重度问题主要集中在
**口径（零样本/转导、TDBrain 轴）、划分（HMC 硬编码、TUSL 全局归一化）、执行（BCIC CORAL 方向）
与证据层（127/130 run 缺预测）**。这些正是「不修正就会得到错误或不可比结果」的地方。

## G. 百分比汇总（论文用）

> 分母不同，不要跨层相加。最后一行是派生指标，已单独标注。

| # | 指标 | 数量 | 百分比 |
|---|---|---:|---:|
| 1 | 九任务中有审计记录的任务 | 9/9 | 100% |
| 2 | 九任务过程审计 findings | 19 | — |
| 3 | 其中 high | 9/19 | 47.4% |
| 4 | 其中会改变数字/结论 | 8/19 | 42.1% |
| 5 | high findings 中会改变结果 | 8/9 | 88.9% |
| 6 | 规则/空间审查 findings（SEED + DEAP） | 27 | — |
| 7 | 其中 high | 5/27 | 18.5% |
| 8 | 规则版本首轮直接通过 | 0/2 | 0% |
| 9 | 团队报告 findings | 3 | — |
| 10 | 不修正无法签发 | 3/3 | 100% |
| 11 | 团队报告首轮直接签发 | 1/3 | 33.3% |
| 12 | 修订后签发 | 1/3 | 33.3% |
| 13 | 退回/重跑 | 1/3 | 33.3% |
| 14 | findings 是「数字算错」 | 0/3 | 0% |
| 15 | 可审计对象首轮直接通过（3 报告 + 2 规则版本，派生） | 1/5 | 20.0% |
| 16 | 全文审计问题 | 22 | — |
| 17 | 其中 P0 | 4/22 | 18.2% |
| 18 | arm runs 缺逐 trial 预测 | 127/130 | 97.7% |
| 19 | 有逐 trial 预测 | 3/130 | 2.3% |
| 20 | 结果级 run 有 CI 口径问题 | 4/7 | 57.1% |
| 21 | 4 个 CI 问题中已修正 | 3/4 | 75.0% |

> 第 18–21 行的上下文：审计后 7 个结果级 run 做了确定性回放，聚合逐位一致；
> 新增 `make verify-predictions` 门禁。97.7% 是「审计前」的缺口，不是最终状态。
