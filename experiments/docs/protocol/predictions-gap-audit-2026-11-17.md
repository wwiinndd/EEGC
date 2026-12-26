# 逐 trial 预测缺口：审计、回放证据、以及「已有实验是否可靠」的判定（2026-11-17）

> **起因**：[`24-pipeline-walkthrough.md`](../docs/analagent/24-pipeline-walkthrough.md) §1.1 的口径缺口记录。
> **本文回答三件事**：① 缺口到底多大；② 补了什么、怎么证明补的东西没改数字；③ **已经做完的实验本身可不可靠**。
> **纪律**：本文所有数字都可由 `runs/audit-replay-20261117/` + `metrics/final_numbers.yaml` 复算；
> 标【实测】的是本轮跑出来的，标【推断】的是判断。

---

## 0. 一页结论

1. **缺口属实，而且比原记录宽**【实测】：`runs/` 214 个目录（审计前；新增本审计目录后 215），**130 个有 `arm.json`，其中 127 个在任何子目录都没有
   prediction 文件**；有 `arm.json` 且同时有逐 trial 预测的只有 3 个（`exp068`/`exp069`/`exp132`）。
   缺口从 **2026-11-12 的 benchmark 化切换**开始，不是 11-14 才有。
2. **数字没有编造**【实测】：7 个结果级 run 全部做了确定性回放，**聚合逐位一致**
   （最大绝对差 0；唯一例外 `zyma_calib` 的 4.4e-16，属浮点结合律）。所以「BA 是多少」是可信的。
3. **但证据层与不确定性不合格**【实测】：7 个 run 的 CI 里有 **2 个用了错误的 resample 单位**
   （BCIC 抽 trial、Zyma-calib 抽窗）、**1 个没按患者聚类**（TUAB）、**1 个无法声明聚类单位**（TUEV）。
4. **判定**：**「点估计可靠，写出来的不确定性不可靠」**。BA/Kappa/逐类 recall 可靠（可复现 + 混淆矩阵算术封闭）；
   区间、AUC、校准在多数晚期 run 上**不可独立复算**；结论层面的风险主要不在「数字错」，
   而在**用低一层的 CI 去支撑「同水平 / 有提升」这类判断**（BCIC、Zyma-calib 两处已构成实质问题）。
5. **已处理**：新增 `make verify-predictions` 门禁（缺证据层 = FAIL）、7 个脚本改为运行即写预测、
   7 个结果级 run 补派生回放证据层、3 处 CI 口径按聚类重算并同步到 registry / notes / `arm.json`。

---

## 1. 缺口范围（【实测】，2026-11-17 递归扫描）

| 口径 | 数量 | 说明 |
|---|---:|---|
| `runs/` 目录 | 214 | |
| 有 `arm.json` | 130 | 即 2026-11-12 起的 benchmark 形态 |
| **有 `arm.json` 但无任何 prediction 文件** | **127** | 占 97.7% |
| 有 `arm.json` 且有逐 trial 预测 | 3 | `exp068`（TUAB win20）、`exp069`（TUAB win40）、`exp132`（BCIC test 07–09） |
| 全库 `*predictions*.jsonl` | 594 个文件 | 覆盖 40 个 run 目录，几乎都是 11-05～11-11 早期线 |
| 结果级 run（有 `*_test.json`） | 10 | 其中 **9 个**无逐 trial 预测（`exp132` 有） |

**三个反例说明这不是「一直如此」**【实测】：

- `exp132`（2026-11-13，BCIC test 07–09）写了 `test_predictions.jsonl`，**1,728 行**、含四类概率向量；
  次日（11-14）的五份一次性 test 反而没写——**流程切换时契约没跟着走**。
- 早期 `exp024` / `exp025b` / `exp030` / `exp035` / `exp043` 等把预测放在 `<arm>/predictions.jsonl`（嵌套路径），
  不符合 `03-trace.md` §4.7 的根级约定，但**数据是存在的**。

---

## 2. 回放证据层（新增，`runs/audit-replay-20261117/`）

做法：把「运行即落盘」加到 7 个脚本（`tools/pred_io.py`），再用**同一脚本 + 同一输入缓存**重跑到独立目录；
不选配置、不调阈值、不产生新决定（预算口径见 `24` §10.1 的豁免说明）。

| run | 数据集 | 逐 trial 行数（两口径） | 数值字段 | 聚合最大差 | 判定 |
|---|---|---|---:|---:|---|
| `exp172` | Zyma base | 290 + 290 | 67 | 0 | 一致 |
| `exp173` | TUEV | 28,305 + 28,305 | 99 | 0 | 一致 |
| `exp174` | HMC | 23,871 + 23,871 | 73 | 0 | 一致 |
| `exp175` | TUAB | 276（recording）+ 36,945（window） | 18 | 0 | 一致 |
| `exp176` | BCIC 零样本 | 1,152 + 1,152 | 53 | 0 | 一致 |
| `exp193` | BCIC 转导 | 1,152 + 1,152 | 57 | 0 | 一致 |
| `exp197` | Zyma calib | 290 + 290 | 43 | 4.4e-16 | 一致 |

每个目录含 `predictions/<arm>/predictions.jsonl`、`probabilities.npz`（全概率矩阵 → AUC/校准可重算）、
`predictions/manifest.json`（脚本与输入 sha256、字段定义）、`aggregate_diff.json`（与登记 JSON 的逐字段比对）。
原 run 目录里有 `audit_replay.json` 指针（门禁会校验指向的 manifest sha256）。

> ⚠️ **这是 `derived` 证据，不是 L21 原件**：没有 `splits.json` / `split_digest` / `frozen_at < 首行` 的时间链，
> 事后补写**不可能**诚实满足 `INV-031`。因此它只能支撑「指标可由逐 trial 预测重算」，
> 不能声称这些历史 run 已合规。

---

## 3. CI 口径：重算与更正（【实测】）

方法：`tools/audit_ci_recluster.py`，整组抽分组键（`12-metrics.md` §3），seed 20261114。

| run | 原报区间 | 实际 resample 单位 | 聚类重算 | 处理 |
|---|---|---|---|---|
| BCIC `exp176` | [.2135, .2507] | **1,152 trial**（2 被试） | 2 组 ⇒ **不给 CI**；逐被试 A08 **.3247** / A09 **.1406** | 改 `not_computed`；原区间作废 |
| BCIC `exp193` | [.5574, .6131] | **1,152 trial**（2 被试） | 2 组 ⇒ **不给 CI**；A08 **.6458** / A09 **.5243** | 同上 |
| Zyma `exp197` | [.7169, .8171] | **290 窗**（5 被试） | **[.6138, .9138]**（B=4,000） | 主口径换成被试聚类；窗级降为分析层 |
| Zyma `exp172` | 无（JSON 只有退化到 [.5,.5] 的文件级） | 5 被试 | **[.5621, .6862]**（B=4,000） | 补进 registry |
| TUAB `exp175` | [.7889, .8773] | **276 recording**（253 患者，18 人 2–4 条） | **[.7846, .8789]**（B=4,000） | 换成患者聚类 |
| HMC `exp174` | [.7029, .7588] | 26 患者 ✅ | [.7040, .7610]（B=4,000） | 口径正确；差异为 bootstrap 次数，**不改** |
| TUEV `exp173` | [.4997, .6168] | 158 文件，**无患者键** | [.4956, .6219]（B=2,000） | 口径只能到文件；**已显式声明** |

**为什么 BCIC 不是「区间偏窄」而是「不该有区间」**：2 个聚类时，聚类 bootstrap 只有 4 种可能的重采样
（{A8,A8}/{A8,A9}/{A9,A8}/{A9,A9}），分位区间退化成两个被试的 BA 极值——它描述的是「被试间差异」，
不是「估计量的抽样不确定性」。按 `12` §6quinquies.5 只能报逐被试值 + 「聚类数不足」。

---

## 4. 本次改了什么（文件级）

| 类别 | 文件 | 改动 |
|---|---|---|
| 门禁 | `tools/check_predictions_gate.py`、`Makefile` | 新增 `make verify-predictions`：结果级 run 缺证据层 = FAIL；弃权走 `data/predictions_exempt.json`（WARN，不静默） |
| 门禁 | `tools/build_final_numbers.py` | provenance 落地检查：`source` 必须存在、`run` 目录必须存在、登记 BA 必须出现在该 run 的 JSON 里 |
| 取证 | `tools/pred_io.py`、`tools/audit_replay_compare.py`、`tools/audit_ci_recluster.py` | 新增（落盘 / 逐字段比对 / 聚类重算） |
| 脚本 | `tools/{zyma_test_oneshot,tuev_test_oneshot,hmc_test_oneshot,tuab_test_oneshot,bcic2a_test_oneshot,zyma_test_calib,bcic2a_test_transductive}.py` | 运行即写 `predictions/`；**指标计算一行未改**（由 §2 的逐位一致背书） |
| 数字口径 | `metrics/final_numbers.yaml`（+ 自动生成的 `.md`） | 3 个 CI 更正 + 2 个补 + `ci_method`/`ci_note`；顺手修了 15 行 `source: docs/30…` 的失效路径（实际在 `docs/analagent/`） |
| 历史记录 | `notes/{bcic2a,tuab,tuev}-test-oneshot`、`zyma-test-calib`、`test-budget`、`comparability-table`、`p3-test-summary`、`weak-datasets-*`、`session-handoff`、`notes/INDEX.md` | 6 类文档里的 CI 引用同步更正，全部带「2026-11-17 更正」标记，旧值保留可见 |
| run 元数据 | 7 个 `runs/exp17x/arm.json` | note 里的 CI 更正 + 新增 `evidence` 指针（`derived: true`） |
| 规范 | `docs/analagent/24`、`17`、`01-task-board` | 缺口口径改准（127/130）、新增 `T-099`、§11/§10 增加硬要求与预算豁免 |

---

## 5. 仍开放

1. **127 个非结果级 run 无证据层**（dev 轮次为主）。门禁只对结果级硬检查；`--all` 会全查，会红。
2. **L21 原件不可追认**：这 7 个 run 永远无法满足 `L20/L21` 的时间链；只能靠「新 run 前向合规」。
3. **`confidence` 语义**：`predictions[]` 的 `confidence` 恒必填，但分类器没有「自报置信度」；本轮记的是
   **预测类最大概率**并在 manifest 注明。若要做校准分析，需先裁定 `TODO-12-1`（score 语义）与
   「非 LLM 臂的 confidence 定义」。
4. **`exp121`（TDBrain A 轴）** 与 `exp192`（无效执行）走显式弃权，理由见 `data/predictions_exempt.json`。
5. **AUC**：现在可从 `probabilities.npz` 重算，但历史 registry 的 AUC 值尚未逐个复核。

---

## 6. 复现命令

```bash
# 门禁（结果级 run 必须有证据层）
make verify-predictions

# 回放（约 9 分钟；不消耗 test 预算，见 24 §10.1）
.venv/bin/python tools/zyma_test_oneshot.py  --out runs/audit-replay-20261117/zyma
.venv/bin/python tools/tuev_test_oneshot.py  --out runs/audit-replay-20261117/tuev
.venv/bin/python tools/hmc_test_oneshot.py   --cache runs/exp106-hmc-featcache-20261113/hmc_features.npz --out runs/audit-replay-20261117/hmc
.venv/bin/python tools/tuab_test_oneshot.py  --cache runs/exp154-tuab-rewindow-20261114/features_tuab.npz --out runs/audit-replay-20261117/tuab
.venv/bin/python tools/bcic2a_test_oneshot.py --out runs/audit-replay-20261117/bcic
.venv/bin/python tools/bcic2a_test_transductive.py --prereg runs/exp193-bcic2a-test-transductive-v1fix-20261114/prereg.json --out runs/audit-replay-20261117/bcic_transductive/bcic_test.json
.venv/bin/python tools/zyma_test_calib.py --prereg runs/exp197-zyma-test-calib-20261114/prereg.json --out runs/audit-replay-20261117/zyma_calib/zyma_test.json

# 逐字段比对 + 聚类重算
.venv/bin/python tools/audit_replay_compare.py --original <登记 JSON> --replay <回放 JSON> --tol 1e-12
.venv/bin/python tools/audit_ci_recluster.py --pred runs/audit-replay-20261117/tuab/predictions/recording
```

---

## 7. 「已经做的实验本身可靠吗」——分层判定

| 层 | 判定 | 依据 | 残余风险 |
|---|---|---|---|
| **数值可复现** | ✅ 可靠 | 7/7 回放逐位一致；脚本+缓存 sha256 在 manifest | 127 个 dev run 未回放 |
| **划分无泄漏** | ✅ 可靠【实测】 | 逐数据集核对 test 与 train 的分组键交集：Zyma `sub-31…35` ∩ train `00–25` = **∅**；HMC 26 名 test 患者 ∩ train(前 100)/val(101–125) = **∅**；TUAB **253 test 患者 ∩ 1,660 train 患者 = 0**；TUEV **158 test 文件 ∩ 286 train 文件 = 0**；BCIC train A01–05 / test A08–09 按被试切开 | Zyma 窗重叠 50%（4 s/hop 2 s）⇒ 窗级 n 不等于独立样本数，已由聚类 CI 吸收 |
| **点估计（BA/Kappa/逐类 recall/F1）** | ✅ 可靠 | 可由混淆矩阵精确重算（11 个报告块，误差 ≤1.1e-16） | — |
| **区间** | ⚠️ 已更正 | 3 处按聚类重算；2 处降级为 `not_computed` | 5 个 Zyma 被试、2 个 BCIC 被试的区间**本质上只能是很宽的**；不能支撑「同水平」 |
| **AUC / 校准** | ⚠️ 事后可算，尚未复核 | 现在有全概率矩阵 | 历史 registry 的 AUC 未逐个复算；校准指标（§5）从未算过 |
| **一次性纯度** | ⚠️ 有折扣但已披露 | BCIC test A08–A09 累计读取 3 次有效（`exp176`/`exp192` 无效/`exp193`）；Zyma 3 次 | 「one-shot」在 BCIC/Zyma 上是「预注册后只做一次决策」，不是「只读一次数据」 |
| **transductive 声明** | ✅ 已声明 | Zyma-calib（逐被试中心化用 test 无标签窗）、BCIC 转导（EA/CORAL/自训练）都写在预注册与笔记里 | 与外部零样本数字**不可直接并表**（已反复声明） |

**一句话**：**这些实验的「算出来的数」经得起复核，但「围着数字说的话」此前经不起复核**——
两处 CI 用了低一层的单位，而它们恰好被用来支撑「同水平/有提升」的判断。
现在数字没变，变的是**不确定性的口径与可审计性**；结论该收紧的地方（BCIC 不给区间、Zyma 区间宽一倍）
已经收紧。

**没有发现的问题也值得说**：本轮没有发现标签错标、测试集泄漏进训练、或人为挑选种子的证据；
`exp192` 的无效执行是**技术错误且已披露**，不是选择性报告。
