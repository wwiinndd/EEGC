# 预注册：BCIC-IV-2a 转导复评（新协议 v1，2026-11-14 **先写后跑**）

> 本文件在**执行 test 之前**写死。依据用户 2026-11-14 的授权（test 可继续读）与三条纪律：
> 新协议先预注册、一个协议只评一次、披露该 test 历史使用次数、不用 test 做任何选择。
> 上游：`exp191`（dev LOSO 12 配置，[`bcic2a-align-dev-2026-11-14.md`](bcic2a-align-dev-2026-11-14.md)）；
> 诊断：[`bcic2a-theory-diag-2026-11-14.md`](bcic2a-theory-diag-2026-11-14.md)。

## 0. 为什么这是「新协议」而不是重跑旧协议

- 旧 test 结果：`exp176` 的 **BA .2326（零样本 CSP(8–30)+SVM）/ .2161（+EA）**，同协议、同划分；
- 本次协议**表示、对齐与决策都不同**：EA + 8–30 切空间 + **CORAL（目标特征协方差对齐）** +
  **自训练 2 轮（置信度 .8）** + LDA；这是从未在 A08–A09 上评过的管线；
- 因此它是「BCIC × 新协议 = 新的一次留出评估」，不覆盖、不并列旧数字（旧数字保留在各自 run）。

## 1. 固定配置（不做任何 test 侧选择）

| 项 | 值 |
|---|---|
| 数据 | BNCI2014-001；22 EEG；本地 `X.npy (5184,22,1001)` @250 Hz |
| 删 trial | A04T session/run0–1 共 **96**（与 CSBrain 协议一致）→ 5,088 |
| 划分 | train **A01–A05**（2,784）/ **test A08–A09**（1,152）；val A06–A07 **不参与**（本协议只用 train+test） |
| 预处理 | 逐 trial 去均值 → 0.3–40 Hz（5 阶零相位）→ 取前 1,000 → 重采样 **800 @200 Hz** |
| EA（transductive） | 按 `subject_session` 白化：用**train+test 全部无标签** trial 估计每 session 协方差（A08/A09 各自），对全部数据白化 |
| 特征 | 8–30 Hz 带通 → 每 trial 协方差（去均值、T−1 归一）→ 切空间 253 维（上三角 log-Cov） |
| 对齐 | **CORAL(λ=.1)**：目标（A08–A09 合并 1,152 行）特征均值/协方差对齐到源（A01–A05） |
| 分类器 | LDA(solver='lsqr', shrinkage='auto')，StandardScaler 在源上拟合 |
| 自训练 | 2 轮；每轮用当前模型给目标打伪标签，取 `max prob ≥ .8` 的样本加入训练；不做类平衡重采样 |
| 随机性 | 无随机数（LDA/EA/CORAL 全确定）→ 不需要 seed |

**secondary（同一次运行内预先声明的对照）**：EA + 切空间 + LDA，**不做 CORAL、不自训练**。
它对应 dev 的 `tan_ea_lda`（LOSO .4781 / val .4306）。

**历史参照（不重跑）**：零样本 CSP(8–30)+SVM test BA .2326（exp176）、其 EA 变体 .2161。

## 2. 指标与报告

- 主指标：**trial 级 balanced accuracy（BA）**；
- 并列：Kappa、weighted F1、逐类 recall（feet/left/right/tongue）、混淆矩阵、逐被试 BA（A08、A09）；
- 95% CI：trial 级 bootstrap 2,000 次（`numpy.random.default_rng(20261114)`），报 percentile；
- transductive 标注：**是**（EA 与 CORAL、自训练都用了 A08–A09 的无标签数据）；
- 不做 test 侧阈值/权重/C 调整；`argmax` 决策；一次运行出全部数字。

## 3. 判定（跑之前写死）

- 若 BA ≥ .45：记为「非 DL 转导方法在 BCIC 跨被试上可用」，并与 CSBrain .5657 / Uni .5608 同表（标注协议差异）；
- 若 .38 ≤ BA < .45：记为「高于部署协议 dev 零样本 .3800 的同量级水平，但低于外部预训练表示」；
- 若 BA < .38：记为负结果——「转导对齐也救不了 BCIC 跨被试」，写非 DL 上界，不再消耗 test。

## 4. test 使用史披露

| test 集合 | 历史读取次数 | 明细 | 本次 |
|---|---:|---|---|
| BCIC A08–A09（1,152 trial） | **2** | exp132 旧协议（07–09 主 + 08–09 次级，同一预注册）；exp176 CSBrain 协议 | **第 3 次（新协议，转导）** |

> 记法：`test-budget-2026-11-14.md` 把 BCIC 记 3 次（exp132 的两个子集各计一次）；本系列按
> 「test 文件集合被读取次数」记 2 次。两种记法都披露，不覆盖旧记录。

## 5. 执行与产物

```bash
.venv/bin/python tools/bcic2a_test_transductive.py \
  --prereg runs/exp192-bcic2a-test-transductive-20261114/prereg.json \
  --out runs/exp192-bcic2a-test-transductive-20261114/bcic_test.json
```

- `prereg.json` 在本文件写定后、运行前生成（哈希记录）；
- 结果写入新笔记 `notes/bcic2a-test-transductive-2026-11-14.md`，登记 `runs/INDEX.md` / `notes/INDEX.md`；
- 旧数字（.2326/.2161/.3800/.4997 等）**原样保留**。

---

## 6. 执行偏差与更正（2026-11-14，结果披露前记录）

- **偏差**：`exp192` 第一次执行时，`coral_features` 把 CORAL 论文的 **source→target** 矩阵
  `A = Σ_s^{-1/2} Σ_t^{1/2}` 作用在了 **target** 上；这**不是**本预注册第 1 节写的
  「target 特征协方差对齐到 source」。实测该变换后协方差到 source 的相对距离 1.83、到 target 1.14
  → 并没有对齐到 source。**因此 exp192 不能算本预注册的评估，只作探索性记录并保留。**
- **更正**：按预注册原文实现 `A = Σ_t^{-1/2} Σ_s^{1/2}`（target→source），其余配置一律不变
  （EA、切空间、LDA、自训练 2 轮 .8、指标、CI、seed、判定规则）。更正后的执行记为 `exp193`，
  **这才是本预注册的一次留出评估**。
- **选择声明**：方向更正**不是**看了 test 结果后调参——方向由预注册原文决定；且 dev 上两种方向的比较
  （as-run LOSO .5205 / val .4288；corrected LOSO .4781 / val .4444）显示更正方向在 dev LOSO 上更低，
  我们仍然按预注册执行更正版，不按 dev 结果改口径。
- **test 读取次数**：exp192（无效执行）+ exp193（有效执行）各读一次 A08–A09；加上 exp132、exp176，
  该 test 集合累计被读取 **4 次**。三个数字（.2326/.2161、exp192 探索值、exp193 正式值）并列保留，不覆盖。
