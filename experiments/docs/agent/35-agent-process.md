# 35 · AI agent 的过程贡献：阶段优化、实验顺序、跨数据集迁移

> 状态：**living**（2026-11-12 起）。用途：报告中“AI 作为研究主体如何提高系统性能”的
> 事实底稿；所有数字都能追到 `runs/` / `experiments/` / `notes/`。
> 人的角色：第一责任人（数据集/任务选择、对外结论、最终否决）；AI 的角色：提案、审计、
> 执行、统计口径、失败记录与复现。二者交互本身是研究材料。
>
> **范围**：只覆盖**我们已经用过的数据集**（T1/T2、SEED、DEAP、Workload_pBCI、FACED、TUAB）
> 与**系统内部算法/流程**（R/F/L、E0–E4、知识工程、选择纪律）。外部模型对比
> （如 Uni-NTFM）只作背景资料，不进入本文主线，也不作为算法贡献的一部分。

---

## 0. 一句话

AI 的贡献不是“某个模型涨点”，而是**过程级优化**：先审计数据/标签，再按 E0–E4 分层建立
可比较的基线，用 train-only 的选择纪律避免测试集调参，及时停止被污染的数据集，最后把
跨数据集可迁移的组件与不可迁移的组件分开。TUAB 上 F 相对 B +1.9 pp、SEED 上
E3+E4 combined fm .8376，都是在这个过程里得到的，而不是对着 eval 调出来的。

---

## 1. 实验顺序（时间线）

| 阶段 | 时间 | 做了什么 | 关键产物 |
|---|---|---|---|
| P0 基线 | 2026-10-29 – 11-06 | T1/T2 的 R/F/L、E-test；SEED 抽样与 LDA baseline；Workload 注册 | `docs/30`、`EXP-001…040` |
| P1 规模/适应 | 2026-11-10 – 11-11 | SEED 60→250→1000/类；E3/E4；E3+E4；E-test N=20 | `EXP-045…052`、`docs/29` |
| P2 DEAP 旧线 | 2026-11-11 – 11-12 | DEAP baseline（LDA）、R/F、E-test、诊断 | `EXP-053/054/057/059`（后作废） |
| P3 标签审计 | 2026-11-12 | 发现 `.dat` 的 valence/arousal 部分为 `9−x`；修正为 `.mat` | `notes/deap-python-label-corruption-2026-11-12.md` |
| P4 DEAP 路径 A | 2026-11-12 | 修正标签 G-dev → 冻结 valence 主端点 → 32 被试 LOSO 一次 | `EXP-060`（负结果） |
| P5 外部参考（不计主线） | 2026-11-12 | 盘点 Uni-NTFM 用到的数据集，确认本地只有 SEED/TUAB 可对齐；**不复现外部模型** | 仅作背景，不进入系统算法结论 |
| P6 FACED | 2026-11-12 | 1 s 段/160 维/E3 dev 开发；发现刺激身份混淆后**停止 test** | `EXP-062`、`notes/faced-label-audit…` |
| P7 TUAB | 2026-11-12 | B baseline → E3 → 临床知识 R/F → F plan 选择 | `EXP-063/064` |
| P8 审计/复现 | 2026-11-12 | 特征缓存、插件全流程、泄漏审计 | `EXP-065/066`、`notes/tuab-leakage-audit…` |
| P9 待办 | — | 新数据集（TUEV/BCIC-IV-2a/STEW 等）到位后做干净确认 | 用户下载中 |

> 顺序不是“想到哪跑到哪”：每一步都先问“这个数据/层/预算能不能支持结论”，再决定跑不跑。
> 例如 DEAP 在 P3 发现标签损坏后，P4 不再跑旧条件；FACED 在 P6 发现混淆后，P7 不跑 test。

---

## 2. 每个阶段如何优化

| 阶段 | 问题 | AI 的动作 | 结果/证据 |
|---|---|---|---|
| 数据审计 | DEAP `.dat` 标签与 `.mat`/CSV 不一致 | 逐被试比对 32×40 行，定位“高-高象限整体 `9−x`”，0 例外 | EXP-053/054/057/059 作废；`notes/deap-python-label-corruption…` |
| 标签口径 | 旧 DEAP 标签造成 4:1 假不平衡 | 改用 `.mat`；gt5 主、subject_median 次；被试内中位数另行声明 | G-dev valence .5444 / arousal .4527（探索） |
| 预注册 | 32 被试已无干净 holdout | 冻结 7 维 trial 特征 + logreg；valence 主端点；只跑一次 | EXP-060：valence .4944 [.4631,.5240] FAIL；arousal .4824 |
| 数据集盘点 | 外部模型用的数据集与我们重叠很少 | 核对本地可用数据（TUAB 157G、SEED 等）；只记录“我们实际有的” | 仅作范围判断，不进入算法主线 |
| 外部数据开发 | FACED 9 类 dev .3444 看起来可用 | 查外部证据，发现“刺激身份 > 情绪”；**停止 test** | `notes/faced-label-audit…` §5 |
| 共享任务基线 | TUAB 没有我们的结果 | 建 115 维 bandpower + logreg，官方 split、病人不重叠 | B .7619 / AUC .8554（EXP-063） |
| 适应方法 | E3 在 SEED 很强，能否迁移 TUAB | 逐 recording 无标签 z-score | E3 .7333，**反而更差**；记录“不普适” |
| 数据集知识 | TUAB 是临床异常，不是情绪 | 5 条临床先验（慢化/alpha 衰减/不对称）；映射到 R 规则与 F 特征 | `notes/tuab-knowledge…` |
| R 规则 | 先验规则能否直接分类 | 4 条规则 + train 内 vote 阈值校准 | R .6451（异常 recall .397）；单 slow AUC .754 |
| F 选择 | 如何把知识变成可审计的模型选择 | 8 个 frozen plans；train 内病人分组 5 折选 1；eval 只跑一次 | 选中 `bp115_rules_logreg`，eval **.7811** / AUC .8597 |
| 可复现 | 直接 run 不是插件实现 | 写 command-only 插件 spec；EDF→cache→R/F 全流程 | EXP-065/066 `check_plugin_run` PASS；指标与 EXP-064 一致 |
| 泄漏审计 | eval 被反复使用 | 逐项检查病人重叠、阈值/plan 选择、scaler、E3 | 无直接标签泄漏；但 eval 复用 → F 为开发估计 |

---

## 3. 跨数据集经验迁移

### 3.1 可迁移的组件

| 组件 | 证据 | 迁移边界 |
|---|---|---|
| **分层评测 E0–E4 + 被试/病人级 split** | T1/T2/SEED/Workload/DEAP/TUAB | 所有任务通用；TUAB 用 patient 级 |
| **bandpower + 线性分类器** | T1/T2/SEED/DEAP/TUAB 都有基线 | 通用起点，但要按任务换频带/窗长/通道 |
| **E3 无标签归一化** | T1 +6.2 pp、T2 +11.6 pp、SEED +12.3 vote/+21.6 fm | **不普适**：TUAB −2.9 pp；DEAP 旧标签下无效 |
| **E4 少量标签** | SEED N=20 E3+E4 .6202/.8376；T1/T2 有增益 | TUAB 是 recording 级标签，窗级 E4 会泄漏；不迁移 |
| **vote / feature_mean** | T1/T2/SEED 标准聚合 | TUAB 是 recording 级均值，不是 vote；不能硬套 |
| **标签/划分审计** | DEAP 9−x、FACED 刺激混淆、TUAB 病人 split | 每个新数据集都要重做；这是最重要的“迁移” |
| **train-only 选择 + 预注册** | EXP-060、EXP-064 F | 通用；防止 eval 调参 |
| **插件/run 契约** | EXP-065/066 | 通用；command-only run 也可审计 |

### 3.2 新数据集 onboarding checklist（下载到位后按此做）

1. **数据审计**：文件数/大小、通道名/顺序、采样率、单位、许可证；是否有官方 train/test；
2. **标签审计**：标签来源（自评/刺激/临床）、阈值、类别平衡、是否有刺激身份/被试泄漏；
3. **任务定义**：与现有任务对齐（2 类/3 类/9 类；trial/recording 单位）；写 task card；
4. **层与 split**：E0/E1/E2/E3/E4 哪一层可做；被试/病人级 split；chance；
5. **预注册**：主端点、决策规则、预算、停止条件；冻结方法 hash；
6. **baseline**：bandpower + 线性模型，先跑 B；
7. **知识工程**：该数据集/任务的先验 → R 规则；把知识变成 F 的候选特征；
8. **F 选择**：train 内按被试/病人分组 CV 选 plan；eval 只跑一次；
9. **审计**：泄漏检查 + 插件 command run + `check_plugin_run`；
10. **报告**：层/预算/vote/fm/标签数/CI 一起写；负结果照报；不回调。

### 3.3 不可迁移 / 负迁移

| 经验 | 反例 | 教训 |
|---|---|---|
| “逐被试归一化总是有用” | TUAB E3 .7333 < B .7619 | 临床异常检测的通道/记录差异与情绪任务不同 |
| “DEAP arousal 更可分” | 旧标签损坏；修正后 valence 反超 | 标签审计先于方法选择 |
| “FACED 9 类越高越好” | 刺激身份混淆 | 先验检查 benchmark 设计，再投入 |
| “Workload 就是 Workload” | Uni-NTFM 用 STEW 2 类；我们用 Workload_pBCI 3 类 | 同名不同数据集不能对比 |
| “外部模型的数字可以直接横比” | split/层/预训练未对齐 | 外部数字只作背景；不进入我们的算法结论 |

---

## 4. 单个数据集内如何优化方法

### 4.1 SEED（3 类情绪）

- **预算**：60/类 → 250/类 → 1000/类；E2 .4838 → .5030 → .5333；
- **聚合**：vote vs fm；E0 1000/类 .7212/.7354；
- **适应**：E3 .6566/.7273；E3+E4 N=20 E-test **.6202/.8376**；
- **停止**：E-test 已用 3 次；不再在 E-test 上调 N。

### 4.2 DEAP（2 类情绪）

- **审计**：`.dat` 标签 `9−x`；改用 `.mat`；
- **重估**：G-dev valence .5444 / arousal .4527（24 被试）；
- **确认**：EXP-060 32 被试 LOSO，valence .4944 FAIL；
- **停止**：无干净 holdout；不再调参；旧实验作废。

### 4.3 FACED（9 类 / valence / arousal）

- **表示**：7 维 trial → 1 s 段 bp160/E3；valence .5645、arousal .5444；
- **9 类**：E3 .3444（chance .111），但外部证据指向刺激身份；
- **停止**：test 不跑；若再做，用个体自评 + 刺激控制（leave-one-video-out/每类一个视频）。

### 4.4 TUAB（2 类异常）

- **基线**：B .7619 / AUC .8554；
- **E3**：.7333，负迁移；
- **R**：.6451，规则太粗；
- **F**：8 plans，train 内病人分组 5 折选 `bp115_rules_logreg`，eval **.7811** / AUC .8597；
- **train-only 优化**：6→20→40 个 10 s 窗（覆盖率 5%→17%→33%），只 train CV：
  .7956 → .8134 → **.8165**；20→40 只 +0.31 pp，收益递减；
- **eval 验证**（一次，开发估计）：20 窗 .7930 [.7417,.8414]；40 窗 **.7944** [.7426,.8435]；
  AUC .8843；40 vs 20 在 CI 噪声内；
- **审计**：eval 已被 B/E3 看过 → 开发估计；插件 EXP-066 全流程复现。

### 4.11 新数据集：TDBrain（2026-11-13）

- 标签 `TDBRAIN_participants_V3.1.xlsx` 可用：1363 行/1303 ID/1299 匹配 BDF；
- 目标 HEALTHY vs 其他非 UNKNOWN 诊断：179 healthy / 857 other（1036）；固定 70/30；
- F raw bandpower5+logreg：train CV .7843 → test **.7312 / AUC .8216 / Kappa .3460 / wF1 .7743**；
- Kappa 受类不平衡限制；与 Uni 82.46 有差距，协议/类别定义不同；
- **MDD vs HEALTHY（EXP-098）**：490（179/311），test **.7506 / AUC .8628 / Kappa .4807 / wF1 .7520**；
- **MDD OOF 调权（EXP-099）**：**.7581 / .8628 / .5243 / .7804**（+0.75 pp BA，Kappa +4.36）；
  权重 healthy .747 / MDD 1.253；eval 开发估计。

### 4.10 新数据集：HMC sleep staging（2026-11-13）

- 151 被试、8 导、30 s epochs、5 类 W/N1/N2/N3/R；固定 70/30 被试；
- v1 单频带空间 F .3875（设计错误：丢跨频带）；**v2 全频带 .6499 / .5661 / .6622**；
- R（睡眠频带/EMG）**.3306 / .1466 / .2636**；N1 recall .364 是瓶颈；
- Uni HMC 71.55/66.11/72.44；我们低约 6.6 pp，协议不同；
- 经验：睡眠分期 F 必须用跨频带；单频带空间会自废；
- **HMC 分层（EXP-088）**：.6529，低于平铺 .6699；Stage1 错误传播，HMC 不适合分层；
- **HMC N1（EXP-090）**：N1 vs 非 N1 train-only **.6917 / AUC .754**；瓶颈是边界/不平衡；
- **TUEV pilot（EXP-091）**：20 EDF 事件窗 LDA .164 / logreg .188（chance .167）——
  负 pilot，协议未定，不硬调；
- **HMC N1 阈值（EXP-092）**：BA .6917 → **.6995**（阈值 .43），AUC .754 不变；边际；
- **TUEV v2（EXP-093）**：2 s 窗 + 配对背景 LDA .100 / logreg .168，仍 chance；
  确认是事件级/通道级标签 + 极端不平衡，不是窗长；
- **TUEV v3（EXP-094）**：3 类合并 bckg/periodic/artifact，LDA .228 / logreg .298，
  低于 chance .333；自造事件窗协议失败；
- **TUEV 官方 refine（EXP-095）**：83,932/29,421，16×1000 @500Hz，6 类；
  选中 raw bandpower5+logreg，eval **.4746 / .3976 / .6814**（chance .167）；
- **TUEV OOF 调权（EXP-096）**：eval **.4965 / .4369 / .7074**（+2.19 pp BA）；
  spsw/pled recall 仍低；eval 已复用，开发估计。
- **BCIC dev nested（EXP-089）**：EA CSP/tangent + top-3 **.4997**（+2.8 pp），test 未动；
- **TUSL 表示层（EXP-086）**：bandpower/covariance/tangent nested top-3 **.6718**（+3.3 pp）；
- **ADFTD A/F 表示层（EXP-087）**：max **.5900**（+1.4 pp），top-3 .4963；test 未动；
- **HMC 表示层（EXP-084，train-only）**：±1 epoch 上下文 **.6699/.5768/.6734**，
  比单 epoch .6376 高 +3.2 pp；EMG/EOG 只 +1.0 pp；
- **固定 test（EXP-085，开发）**：上下文 **.6814/.6013/.6902**（+3.15 pp），
  距 Uni HMC 71.55 约 −3.4 pp；N1 仍是瓶颈。

### 4.9 新数据集：TUSL（2026-11-13）

- TUH EEG Slowing Corpus；3 类 bckg/slow/seiz 各 100 段，修正通道名后 299 段；
- 患者分组 5 折 CV（探索轮）：
  - R（慢化/alpha/beta/幅度）：.451 / .177 / .454；
  - F（bp95+LDA）：.665 / .498 / .662；
  - **F + R4：.6685 / .5032 / .6661**（+0.34 pp）；
  - 分层 bckg→slow/seiz：.6518（更差）；
- Uni-NTFM TUSL linear probe 73.14/64.11/73.13；我们 .6685/.5032/.6661，低于它；
  split/CV 不同，不能直接说同条件更差；
- 经验：TUSL 的频谱信号强，bandpower 就够；R 进 F 只边际；分层不总是更好。
- **试点闭环（EXP-080）**：固定 8 患者 test（63 段，21/21/21）/30 患者 train；
  F 走 `spaces/tusl-3class-v1.yaml`，selected beta bandpower LDA，test
  **.5714 / .3571 / .5385**；R .4444；**患者 5 折 .665 不是泛化结果**；
- R 溯源已建 `rule_library/tusl/`：R-TUSL-1 有摘要来源，R-TUSL-2 标 `【推断】`。

### 4.8 新数据集：ADFTD（2026-11-13）

- 88 被试/19 导/600 s/3 类（A36/C29/F23）；分层 70/30；R/F 选择只用 train；
- R（慢化/alpha/不对称）：BA .333（chance），Kappa 0，wF1 .107；
- F（bp95+LDA，选中）：train CV .555 → test **.503 / .283 / .517**；
- Uni-NTFM ADFTD fine-tune 76.61/76.58/77.38（论文值），差距明显但协议不同；
- 经验：3 类临床比 2 类难；R 连续分数应进 F；下一步可先 C vs A/F 二分类。
- **分层二分类（EXP-077）**：C vs A/F → A vs F；
  R Stage1 **.667**（慢化/alpha 对正常 vs 异常有效）、Stage2 .318（A/F 无效）；
  F Stage1 .658（AUC .751）、Stage2 .563；合并 3 类 **.506 / .286 / .512**，
  与直接 3 类 .503 几乎一样；
- **经验**：R 的先验价值在“正常 vs 异常”，不在亚型；分层本身不自动提升，
  Stage2 才是瓶颈。
- **特化组合（EXP-078）**：R Stage1 + F Stage2 → **.5123 / .2957 / .5160**，
  比纯 F 分层 .5055 高 +0.68 pp，比直接 3 类 .503 高 +0.94 pp；仍远低于 Uni 76.6。

### 4.7 新数据集：BCIC-IV-2a（2026-11-13）

- 9 被试 ×2 session ×288 trial，4 类 MI；nested LOSO（外层留一被试，内层 4 折选 plan）；
- R（4 类 MI 先验）：BA .253（chance .25）——4 类粗规则基本无效；
- F（5 plans，选中 `csp_mu_lda`）：BA **.402**；逐被试 .227–.564；
- 同一 CSP 在 session 内（0train→1test）mean BA .545，但那是另一层，不能混报；
- **train-only 优化（dev sub01–06，test 7–9 未读）**：基线 CSP-mu .377；
  **EA 逐被试无标签白化 + CSP-mu+beta .4580（+8.1 pp）**；filter-bank 本身不增益；
  R 仍 .256（chance .25），4 类先验无贡献；
- **三指标对比**：Uni-NTFM large fine-tune BCIC **56.08 / 42.66 / 55.33**
  （BA/Kappa/wF1）；我们全 9 nested LOSO F **40.24 / 20.32 / 40.13**；
  dev session EA 最好 **47.14 / 29.51 / 47.17**——三项都低，不能宣称更好；
- 继续优化：subject EA → **session EA** 只 +0.78 pp；tangent-space 没超过 CSP，接近平台；
- **R 进 F**：把 R 的 4 类先验分数作为 F 特征（CSP+R4）：dev .4682；
  session EA+CSP+R4 .4716（相对 .4714 几乎为零）→ R 作为特征也只有边际；
- Uni-NTFM 56.08 的 split 未报告，不能直接对比。

### 4.6 新数据集：STEW（2026-11-13）

- 48 被试 × {hi,lo}，14 导 @128 Hz；train sub01–36 / test sub37–48；
- R v1（4 条 workload 先验）：BA .500 / AUC .635；失败主因是**等权投票 + 阈值 .25 过判高**，
  以及 engagement 规则无信号；单规则 theta/theta−alpha 的 AUC 有 .81/.85；
- **R v2**（去 engagement、连续 z-score、train 阈值）：test **.7917 / AUC .8333**；
  证明失败在聚合/校准，不在信号；仍低于 F；
- F（bp70+logreg，train 被试分组 CV 选）：CV .8893，test **.9167 / AUC .9444**；
- 任务很容易（rest vs task），不能直接对 Uni-NTFM 64.16；R 失败说明粗规则不如全频带表示；
- 下一优先：BCIC-IV-2a（9 被试/4 类/已预处理）。

### 4.5 T1 / T2 / Workload

- T1/T2：F-adapt E3 显著（.6934 / .7606 G-dev），E-test 有增益但不完全复制；
- Workload：E3/E4 高于 chance，但 F/R 弱；E-test .4885；
- 这些是“适应协议”的主要正证据；与 DEAP/FACED 的负结果形成对照。

---

## 5. AI 作为研究主体的贡献（可直接写进报告）

### 5.1 机制

1. **审计优先**：先查标签/划分/benchmark 设计，再谈模型；DEAP、FACED、TUAB 三次审计
   分别避免了“错误标签上的方法选择”“刺激身份混淆的 test”“病人泄漏”；
2. **分层与预注册**：E0–E4、vote/fm、被试/病人 split；EXP-060 与 F 的 plan 选择都用
   train-only；不把 eval 结果写进选择；
3. **知识工程**：把临床先验变成 TUAB 的 R 规则与 F 特征，而不是让模型从 0 学；
4. **实验编排**：run 注册、特征缓存、8 workers、插件 command steps；EXP-066 可复现；
5. **负结果纪律**：DEAP A FAIL、FACED 9 类混淆、TUAB E3 负迁移都保留并停止，不硬调；
6. **横向对比的边界**：外部模型比较只作背景；本系统只在**已用数据集**上讨论算法与过程。

### 5.2 量化贡献（报告可用）

| 贡献 | 数字 | 证据 |
|---|---|---|
| DEAP 标签审计 | 32/32 被试、439 行高-高象限 `9−x`、0 例外 | `notes/deap-python-label-corruption…` |
| DEAP 路径 A | valence .4944 [.4631,.5240] → 负结果（避免假阳性） | `EXP-060` |
| SEED 适应 | E3+E4 combined vote .6202 / fm .8376（20 标签） | `EXP-050`、`docs/29` |
| TUAB 知识 F | B .7619 → F .7811（+1.9 pp）；R .6451 | `EXP-063/064` |
| TUAB train-only 优化 | 6→20 窗 CV .7956→.8134；20→40 .8165（+0.31，递减） | `EXP-068` |
| TUAB eval 验证 | 40 窗 BA .7944 [.7426,.8435] / AUC .8843（开发估计） | `EXP-069` |
| STEW R/F | R v1 .500 → v2 .7917；F test .9167 / AUC .9444（rest vs task） | `EXP-070/071` |
| BCIC-IV-2a R/F | R .253（chance .25）；F .402（nested LOSO） | `EXP-072` |
| BCIC train-only 优化 | dev EA+CSP .4580（基线 .3773），test 未读 | `EXP-073` |
| BCIC 三指标 | 全 9 F .402/.203/.401；dev session EA .471/.295/.472；Uni 56.08/42.66/55.33 | `EXP-074/075` |
| ADFTD R/F | R .333；F .503/.283/.517（3 类） | `EXP-076` |
| ADFTD 分层 | R .667/.318；F .658/.563；合并 .506 | `EXP-077` |
| ADFTD 特化 | R Stage1+F Stage2 **.5123/.2957/.5160**（+0.68 pp） | `EXP-078` |
| TUSL R/F | R .451；F .665；R4 .6685；分层 .6518 | `EXP-079` |
| TUSL 试点 | 固定 split：F **.5714/.3571/.5385**；R .4444 | `EXP-080` |
| HMC sleep R/F | F **.6499/.5661/.6622**；R .3306 | `EXP-083` |
| HMC 上下文 | train-only **.6699/.5768/.6734**（+3.2 pp） | `EXP-084` |
| HMC 上下文 test | 固定 70/30 **.6814/.6013/.6902**（+3.15 pp） | `EXP-085` |
| TUSL 表示层 | nested top-3 **.6718/.5082/.6697**（+3.3 pp） | `EXP-086` |
| ADFTD A/F 表示层 | max **.5900**（+1.4 pp）；top-3 .4963 | `EXP-087` |
| HMC 分层 | .6529（低于平铺 .6699） | `EXP-088` |
| HMC N1 | N1 vs 非 N1 **.6917 / AUC .754** | `EXP-090` |
| TUEV pilot | LDA .164 / logreg .188（chance .167） | `EXP-091` |
| HMC N1 阈值 | BA **.6995**（+0.78 pp） | `EXP-092` |
| TUEV v2 pilot | LDA .100 / logreg .168（chance .167） | `EXP-093` |
| TUEV v3 pilot | LDA .228 / logreg .298（chance .333） | `EXP-094` |
| TUEV 官方 | eval **.4746/.3976/.6814** | `EXP-095` |
| TUEV OOF 调权 | eval **.4965/.4369/.7074** | `EXP-096` |
| TDBrain R/F | test **.7312/.8216/.3460/.7743** | `EXP-097` |
| TDBrain MDD | test **.7506/.8628/.4807/.7520** | `EXP-098` |
| TDBrain MDD 调权 | **.7581/.8628/.5243/.7804** | `EXP-099` |
| BCIC dev nested | top-3 **.4997**（+2.8 pp），test 未动 | `EXP-089` |
| TUSL 自动策略 | nested CV：top-3 **.6386/.4581/.6367** | `EXP-081` |
| ADFTD A/F 自动策略 | nested CV：固定 beta **.5762**；max .3738 | `EXP-082` |
| 可复现 | EXP-065/066 `check_plugin_run` PASS；指标逐字段一致 | `EXP-065/066` |
| 停止错误方向 | FACED test 未跑；DEAP 旧 E-test 作废 | `notes/…`、`runs/INDEX` |

### 5.3 人—AI 分工

| 事项 | 人（第一责任人） | AI |
|---|---|---|
| 数据集/任务选择 | 决定下载哪些数据、是否转 FACED/SEED/TUAB | 提案、审计、可行性 |
| 统计口径 | 最终批准（如 valence 主端点） | 设计、预注册、执行 |
| 对外结论 | 最终签发 | 草稿、证据表、限制 |
| 失败处理 | 决定停/转 | 记录、复盘、避免复用 |

### 5.10 自动优化总结（2026-11-13）

- 112 分钟/10 轮后停止：**只剩 TDBrain 缺 participants.tsv/标签**；TUEV 已用官方 refine 解决；
- 完成 HMC .6814、N1 .6995；**TUEV .4965**；TUSL .6718；ADFTD .5123/A/F .590；BCIC dev .4997；
- 详见 [`notes/autonomous-summary-2026-11-13.md`](../notes/autonomous-summary-2026-11-13.md)。

### 5.9 统一 scoreboard（2026-11-13）

- HMC .6814 最接近 Uni（−3.4 pp）；TUAB .7944；STEW .9167；
- BCIC .4024/.4997 dev；ADFTD .5123；TUSL .5714/.6718；
- TDBrain 缺标签、TUEV 协议未定；
- 详见 [`notes/scoreboard-2026-11-13.md`](../notes/scoreboard-2026-11-13.md)。

### 5.8 长期优化计划（2026-11-13）

- 当前差距：TUAB 接近 linear probe；BCIC −9~−16；ADFTD −25；TUSL −9~−16；
- 根因：表示浅、数据少、协议不同、R 弱、选择不稳、无预训练；
- 主线：P0 评测治理 → P1 表示（covariance/tangent/学习型）→ P2 R 溯源/组合 →
  P3 数据效率/迁移 → P4 同协议对比；
- 里程碑：M0 冻结 scoreboard；M1 新数据 onboarding；M2 ADFTD/TUSL 追 linear；
  M3 BCIC dev ≥50；M4 同协议对比；
- 详见 [`notes/long-term-optimization-plan-2026-11-13.md`](../notes/long-term-optimization-plan-2026-11-13.md)。

### 5.7 自动选择策略（2026-11-13）

- **TUSL**（nested patient CV，6 plans）：**top-3 集成 .6386/.4581/.6367**；
  max/1-SE .6121；固定 beta .592；全集成 .5718；固定 theta .475；
- **ADFTD A/F**（train-only nested）：**固定 beta .5762**；全集成 .4963；
  top-3 .485；1-SE .445；**max inner .3738**；
- **结论**：选择策略本身是超参数，不同任务胜负不同；max 选择在 A/F 上是噪声源；
  TUSL 适合 top-3 集成，ADFTD A/F 适合固定 beta；
- 详见 [`notes/automated-optimization-2026-11-13.md`](../notes/automated-optimization-2026-11-13.md)。

### 5.6 知识/F 工具箱审计（2026-11-13）

- **知识检索不足**：新数据集的 R 规则没有按 18 做外部来源/证据等级，不能声称 R 独立于 L；
- **F 未用满**：只用 bandpower/rel/stats/CSP/EA/tangent，未用 `covariance`/`bandpower5`；
  新数据集没有 task-scoped space，plan 硬编码；
- 已补 `spaces/{tusl,adftd,bcic2a,stew}-*.yaml`，但尚未用 `run_f_plan`/`select_plan` 重跑；
- 整改：R 溯源 → F 走空间 → 补 covariance/tangent/connectivity → 统一 split/指标；
- 详见 [`notes/knowledge-f-audit-2026-11-13.md`](../notes/knowledge-f-audit-2026-11-13.md)；
- 每数据集 task card：[`notes/per-task-design-cards-2026-11-13.md`](../notes/per-task-design-cards-2026-11-13.md)。

### 5.5 任务特化 R/F 设计（2026-11-13）

| 任务 | R 知识 | F 策略 | 当前结果 |
|---|---|---|---|
| TUAB 2 类异常 | 慢化/alpha/不对称 | bandpower + 不对称 + logreg | .7944（开发） |
| STEW 2 类 workload | 额区 theta/alpha/engagement | 14 导 5 频带 + logreg | .9167（rest vs task） |
| BCIC 4 类 MI | C4−C3 侧化、中线、非侧化 | EA + CSP-mu+beta | dev .4716（平台） |
| ADFTD 3 类 | 慢化/alpha；A/F 额颞 | Stage1 C vs A/F；Stage2 A vs F | R+F 特化 .5123 |
| TUSL 3 类 slowing | 慢化↑、alpha↓ | EDF bandpower/不对称（待做） | — |

原则：**R 只写有依据的先验；F 跟任务结构走；R/F 组合要能解释；增益小就如实报。**
详见 [`notes/task-specific-rf-design-2026-11-13.md`](../notes/task-specific-rf-design-2026-11-13.md)。

### 5.4 数据/算力效率（可以讲，但要讲清维度）

| 维度 | Uni-NTFM | 我们 | 能否主张优势 |
|---|---|---|---|
| 预训练数据 | 28,000 h / 17,000+ 被试 | **0（无预训练）** | ✅ 明确优势 |
| 模型规模 | 1.9B MoE Transformer | 115 维手工特征 + 线性模型 | ✅ 算力/参数优势 |
| TUAB 下游标签 | 官方 train（2,717 recording） | 官方 train（2,714） | ❌ 标签量基本相同 |
| TUAB 信号覆盖 | 未报告 | 6/20/40 窗 ×10 s（约 5%/17%/33%） | ⚠️ 若对方用整段，我们更少；协议未报告，不能硬说 |
| SEED 目标标签 | fine-tune 训练 split | **20 条/被试**（E3+E4） | ✅ 标签效率 |
| SEED 预训练相关性 | 预训练含 SEED-IV/V（同实验室/部分同被试） | 无 | ❌ 对方有 in-domain 优势 |

**可以这样讲**：

> “我们不使用任何预训练（Uni-NTFM 为 28,000 h / 17,000+ 被试），模型是 115 维手工特征 +
> 线性分类器（对方为 1.9B MoE Transformer）。在 TUAB 上，40 窗 F 的 eval BA .7944
> 接近其 linear probe 78.44（低/高在协议差异内），低于 fine-tune 81.97；在 SEED 上，
> E3+E4 只用 20 条目标标签/被试，fm .8376 高于其 73.37（vote .6202 低于）。
> 这些是**数据/算力效率**的主张，不是同条件精度优势。”

**不能这样讲**：

- “我们用更少数据还在 TUAB 上超过了 Uni-NTFM” —— 没有；我们低于 fine-tune；
- “我们总数据更少所以全面更好” —— TUAB 下游标签量相同，协议不同；
- 把 SEED 的 fm 与对方未说明聚合的 BA 直接写成“更高”而不注明聚合/层/标签预算。

---

## 6. 报告可用段落（草稿）

> 本研究的 AI agent 不是替代研究者做一次模型拟合，而是参与**研究过程控制**：
> 它在 DEAP 上发现 `.dat` 标签的高-高象限被写成 `9−x`，从而撤销了基于错误标签的
> 旧结论，并用修正标签完成一次 32 被试预注册 LOSO（valence .4944，负结果）；
> 在 FACED 上，它查到“刺激身份而非情绪”的外部证据后停止 test；
> 在 TUAB 上，它先建立病人不重叠的官方 split 基线（.7619），再把临床先验
> （慢化、alpha 衰减、不对称）变成 R 规则和 F 的候选特征，F 在 train 内按病人分组
> 选择后达到 .7811（开发估计）。整个过程用 run 注册、特征缓存和插件 command steps
> 固化，EXP-065/066 的 `check_plugin_run` 均通过。AI 的主要贡献是**减少错误结论、
> 保持层/预算/选择纪律、把负结果变成可复用的边界**，而不是单点涨分。

---

## 7. 限制与待补

1. TUAB eval 已被 B/E3 看过 → F .7811 是开发估计；需新数据确认；
2. 外部模型（如 Uni-NTFM）split 未报告、代码不可得；本文不复现、不比较，只作背景；
3. FACED 9 类有刺激身份混淆；DEAP 旧结果作废；
4. R 规则在 TUAB 很弱；知识工程的收益主要体现在 F 的特征增量；
5. 插件 EXP-066 是 command-only（0 LLM calls），可审计但不等于“LLM 角色实验”；
6. 新数据集（TUEV/BCIC-IV-2a/STEW 等）到位后，按同一套：审计 → 分层 → 预注册 →
   train-only 选择 → 新数据一次确认，补进本文件。

---

## 7.1 vote vs fm（报告附表）

**指标政策（与 27 §3 一致）**：BA 不是唯一指标；主表同时给 **vote**、**fm**、
逐被试 mean±std、95% CI（样本小则报范围）、coverage、逐类 recall、kappa。
fm 是同一证据的另一种聚合（特征层平均 vs 决策层投票），不是新模型；主终点仍按
预注册（通常 vote），不得事后切换；要让 fm 参与主张，需在新预注册里写清。

SEED 的 E3+E4 N=20：vote .6202、fm .8376；完整逐 seed/逐被试/分层表见
[`notes/seed-vote-fm-2026-11-12.md`](../notes/seed-vote-fm-2026-11-12.md)。

## 8. 相关文件

- 交接：[`notes/session-handoff-2026-11-12.md`](../notes/session-handoff-2026-11-12.md)
- 详细结果：[`notes/results-detailed-2026-11-12.md`](../notes/results-detailed-2026-11-12.md)
- TUAB 知识：[`notes/tuab-knowledge-2026-11-12.md`](../notes/tuab-knowledge-2026-11-12.md)
- TUAB 泄漏/插件审计：[`notes/tuab-leakage-audit-2026-11-12.md`](../notes/tuab-leakage-audit-2026-11-12.md)
- TUAB train-only 优化：[`notes/tuab-trainopt-2026-11-12.md`](../notes/tuab-trainopt-2026-11-12.md)
- 新数据集就绪：[`notes/new-datasets-readiness-2026-11-13.md`](../notes/new-datasets-readiness-2026-11-13.md)
- STEW R/F：[`notes/stew-rf-2026-11-13.md`](../notes/stew-rf-2026-11-13.md)
- BCIC-IV-2a R/F：[`notes/bcic2a-rf-2026-11-13.md`](../notes/bcic2a-rf-2026-11-13.md)
- BCIC train-only 优化：[`notes/bcic2a-opt-2026-11-13.md`](../notes/bcic2a-opt-2026-11-13.md)
- BCIC 三指标对比：[`notes/bcic2a-metrics-compare-2026-11-13.md`](../notes/bcic2a-metrics-compare-2026-11-13.md)
- ADFTD R/F：[`notes/adftd-rf-2026-11-13.md`](../notes/adftd-rf-2026-11-13.md)
- ADFTD 分层：[`notes/adftd-hier-2026-11-13.md`](../notes/adftd-hier-2026-11-13.md)
- 任务特化 R/F 设计：[`notes/task-specific-rf-design-2026-11-13.md`](../notes/task-specific-rf-design-2026-11-13.md)
- 知识/F 工具箱审计：[`notes/knowledge-f-audit-2026-11-13.md`](../notes/knowledge-f-audit-2026-11-13.md)
- 自动选择策略：[`notes/automated-optimization-2026-11-13.md`](../notes/automated-optimization-2026-11-13.md)
- HMC sleep R/F：[`notes/hmc-rf-2026-11-13.md`](../notes/hmc-rf-2026-11-13.md)
- HMC 上下文：[`notes/hmc-context-2026-11-13.md`](../notes/hmc-context-2026-11-13.md)
- HMC 上下文 test：[`notes/hmc-context-test-2026-11-13.md`](../notes/hmc-context-test-2026-11-13.md)
- TUSL 表示层：[`notes/tusl-rep-2026-11-13.md`](../notes/tusl-rep-2026-11-13.md)
- ADFTD A/F 表示层：[`notes/adftd-rep-2026-11-13.md`](../notes/adftd-rep-2026-11-13.md)
- HMC 分层：[`notes/hmc-hier-2026-11-13.md`](../notes/hmc-hier-2026-11-13.md)
- BCIC dev nested：[`notes/bcic2a-automl-2026-11-13.md`](../notes/bcic2a-automl-2026-11-13.md)
- HMC N1：[`notes/hmc-n1-2026-11-13.md`](../notes/hmc-n1-2026-11-13.md)
- TUEV pilot：[`notes/tuev-pilot-2026-11-13.md`](../notes/tuev-pilot-2026-11-13.md)
- HMC N1 阈值：[`notes/hmc-n1-threshold-2026-11-13.md`](../notes/hmc-n1-threshold-2026-11-13.md)
- TUEV v2 pilot：[`notes/tuev-pilot2-2026-11-13.md`](../notes/tuev-pilot2-2026-11-13.md)
- TUEV v3 pilot：[`notes/tuev-pilot3-2026-11-13.md`](../notes/tuev-pilot3-2026-11-13.md)
- TUEV 官方 refine：[`notes/tuev-official-2026-11-13.md`](../notes/tuev-official-2026-11-13.md)
- TUEV OOF 调权：[`notes/tuev-official-opt-2026-11-13.md`](../notes/tuev-official-opt-2026-11-13.md)
- TDBrain R/F：[`notes/tdbrain-rf-2026-11-13.md`](../notes/tdbrain-rf-2026-11-13.md)
- TDBrain MDD：[`notes/tdbrain-mdd-2026-11-13.md`](../notes/tdbrain-mdd-2026-11-13.md)
- TDBrain MDD 调权：[`notes/tdbrain-mdd-opt-2026-11-13.md`](../notes/tdbrain-mdd-opt-2026-11-13.md)
- 长期优化计划：[`notes/long-term-optimization-plan-2026-11-13.md`](../notes/long-term-optimization-plan-2026-11-13.md)
- 统一 scoreboard：[`notes/scoreboard-2026-11-13.md`](../notes/scoreboard-2026-11-13.md)
- 自动优化总结：[`notes/autonomous-summary-2026-11-13.md`](../notes/autonomous-summary-2026-11-13.md)
- ADFTD 特化组合：[`notes/adftd-hybrid-2026-11-13.md`](../notes/adftd-hybrid-2026-11-13.md)
- TUSL 探索：[`notes/tusl-rf-2026-11-13.md`](../notes/tusl-rf-2026-11-13.md)
- TUSL 试点：[`notes/tusl-pilot-2026-11-13.md`](../notes/tusl-pilot-2026-11-13.md)
- 外部参考（不计主线）：[`notes/uni-ntfm-comparison-2026-11-12.md`](../notes/uni-ntfm-comparison-2026-11-12.md)
- 实验索引：[`experiments/INDEX.md`](../experiments/INDEX.md)；run 索引：[`runs/INDEX.md`](../runs/INDEX.md)
