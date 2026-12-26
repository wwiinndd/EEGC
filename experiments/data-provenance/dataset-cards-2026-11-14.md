# 数据集逐个说明：结构 / 我们的输入输出 / 潜在问题（2026-11-14）

> 覆盖仓库实际跑过的 **15 个数据集**（另 3 个登记未做）。每个数据集给出四件事：
> **数据结构与特点** → **我们的输入** → **我们的输出** → **潜在问题（我们的 + 他们的）**。
> 证据：数据文件实测（通道/采样/时长，2026-11-14）、各 run 的 json/arm.json、以及各数据集笔记；
> 外部协议来自 `notes/cross-model-comparison-2026-11-13.md`【检索·全文】。标【推断】的为间接推断。
> 可比性分级见 [`comparability-table-2026-11-14.md`](comparability-table-2026-11-14.md)；
> **术语（导/通道、session/recording/trial/epoch 等）见 [`glossary-eeg-terms-2026-11-14.md`](glossary-eeg-terms-2026-11-14.md)。**
> **通道取舍与划分层级（为什么丢导、为什么按被试划分）见 [`channel-and-split-rationale-2026-11-14.md`](channel-and-split-rationale-2026-11-14.md)。**

## 0. 总览（一页）

| 数据集 | 规模（被试/样本） | 我们的输入 | 我们的输出单位 | 最大问题（我们的） | 最大问题（他们的） |
|---|---|---|---|---|---|
| TUAB | 2,717/276 recordings | 23 导 × 10 s × 40 窗；115 维 | recording（2 类） | eval 复用；abnormal recall .722 | 同语料预训练未排除 |
| TUEV | 290 患者 / 113,353 窗 | 16 × 1000（2 s@500）特征 | 2 s 窗（6 类） | spsw 1.07% 不可学；eval 复用 | 5 s@200 划分不同 |
| BCIC-IV-2a | 9 被试 / 5,184 trial | 22 导 × 1001（4 s@250） | trial（4 类） | test 仅 3 被试；EA transductive | train/val 不同 |
| ADFTD | 88 人（36A/23F/29C） | 19 导 × 10 s 段 → 被试均值 | **被试**（3 类） | 27 test 人；MMSE/年龄混淆 | 65 vs 88 人 |
| TUSL | 38 患者 / 299 段 | 19 导 × 段（≥5 s @256） | 段（3 类） | 8 test 患者；test 类平衡非自然 | 245 样本 6:2:2 |
| HMC | 151 患者 / 137,243 epoch | 4 EEG×5 带 +EMG/EOG（28 维） | 30 s epoch（5 类） | test 复用；N1 弱 | split 100/25/26 不同 |
| TDBrain | 1,036 例 | 26 导 × 121 s → bp130+切空间 | 被试（2 类，四口径） | 标签合成/共病；A 轴混淆 | 2 类定义未报告 |
| Zyma | 36 被试 / 72 文件 | 19 导 × 2 s 窗（59/文件） | 文件（2 类） | test 5 被试；眼状态混淆 | split 未报告/数值未核对 |
| STEW | 48 被试 / 96 文件 | 14 导 × 10 s 窗（15/文件） | 文件（2 类） | 12 test 被试；任务太粗 | 无外部对照 |
| SEED | 15 被试 / 45 session | 62 导 × 1 s 段 | 段→clip（3 类） | E-test 4 被试且复用 | split 未报告、元数据矛盾 |
| DEAP | 32 被试 / 1,280 trial | 7 维 trial 特征 | trial（2 类） | 近 chance（负结果） | 无同数据集外部 |
| FACED | 123 被试 / 3,444 trial | 7/160 维窗特征 | trial（2/9 类） | 暂停；9 类弱 | **刺激身份混淆** |
| Workload_pBCI | 15 被试 / 3 类 | 305 维 bandpower | trial/window（3 类） | 3 test 被试；负结果 | 无同数据集外部 |
| T1=BNCI004 | 9 被试 / 6,520（用子集） | 3 导 × 1126（~4.5 s） | trial（2 类） | 用子集（T1 2,440/1,240） | 无外部 |
| T2=BNCI002 | 14 被试 / 2,240（用子集） | 15 导 × 2561（5 s@512） | trial（2 类） | 用子集（T2 1,600/640） | 无外部 |

---

## 1. TUAB（2 类异常检测）

**结构**：Temple University Hospital Abnormal EEG Corpus；**2,717 train / 276 eval recordings**
（train 1,346 abnormal / 1,371 normal；eval 126 / 150），36 导 EDF、**250 Hz**、约 20 min/recording；
标签是 **recording 级**二分类（normal/abnormal），官方 split 患者不重叠（train/eval 目录分好）。
特点：临床真实数据、导联含耳电极（A1/A2）、眼动/肌电伪迹多、标签来自判读但**只有 1 bit**。

**我们的输入**：取 23 导（10-20 + T1/T2 + A1/A2），每 recording 均匀取 **40 个 10 s 窗**；
每窗每导 Welch 5 频带 log 功率 → **115 维**；`bp115_asym + logreg(mean)`。

**我们的输出**：**窗级概率 → recording 级均值** → 2 类；BA/AUC/Kappa/wF1/recall（.7944/.8843）。

**问题（我们的）**：eval 已被 B/E3/F 多轮使用 → 只能标「开发估计」；**abnormal recall .722**
（外部不报逐类，无法定位）；40 窗/20 min 覆盖率仍 ~3.3%；A1/A2 耳电极进入特征（可能混入参考/阻抗差异）。
**问题（他们的）**：REVE/CSBrain/Uni 都在 **TUEG 上预训练**且未声明排除 TUAB recordings；
窗/导联/重采样不同（16 双极 10 s@200 Hz、409,455 样本）；不报逐类 recall。

## 2. TUEV（6 类事件）

**结构**：TUH EEG Event Corpus 2.0.1 的 **官方 refine**：2 s 窗、**16 导、500 Hz（1000 采样）**；
**83,932 train / 29,421 eval** 窗，共 **113,353**（= `.rec` 标注数，1:1）；
类别 `spsw/gped/pled/eyem/artf/bckg`（train 计数 645 / 11,254 / 6,184 / 1,070 / 11,053 / 53,726；
eval 567 / 4,677 / 1,998 / 329 / 2,204 / 19,646）；train 290 患者；eval 80 个 recording id（患者身份不可恢复）。

**我们的输入**：refine 提供的 **16×1000** 原始窗；特征族 = 5 频带 bandpower（80）+ 谱形（spectral-shape）
+ 形态（morph）；模型 logreg / ExtraTrees。

**我们的输出**：**2 s 窗 6 类**；BA/Kappa/wF1/逐类 recall（.5435 / .4534 / .6949，spsw recall 0）。

**问题（我们的）**：**spsw 只占 1.07%**（train 645），窗口级最好 AUC .7386 也到不了可用（spsw 已放弃）；
OOF 调权不稳（exp127 OOF .5888 → eval .5300）；eval 已多次复用；16 导无导联名、未重参考。
**问题（他们的）**：BIOT/LaBraM 用 **5 s@200 Hz、112,491 样本**的另一套划分（≠官方 refine 2 s 划分）；
同语料（TUEG）预训练；不报逐类 recall，spsw 差距无法核对；BA .67–.70 vs 我们 .5435。

## 3. BCIC-IV-2a（4 类运动想象）

**结构**：BNCI2014-001；**9 被试 × 2 session × 288 trial = 5,184**（4 类左/右/脚/舌各 1,296）；
**22 导 EEG、250 Hz、4 s（1001 采样）**（本地 `X.npy` 只留 EEG，原始 25 导含 3 EOG 未用）；
标签均衡；session 之间有明显非平稳。

**我们的输入**：trial 4 s × 22 导；**EA（按 session，无标签）** → mu/beta/wide 带通 → CSP / 切空间 /
Laplacian-16 / R4 先验；nested 选择（外层留一被试、内层 3 折）。dev sub01–06（3,456 trial）。

**我们的输出**：**trial 4 类**；test 07–09 一次性（1,728）→ BA .5272/K .3696；
对齐外部协议的 **08–09 子集**（1,152）→ BA **.5825**/K .4433。

**问题（我们的）**：test 只有 **3 个被试**（08–09 只有 2 个）→ CI 极宽；**EA 是 transductive**；
dev 上限约 .50（表示已饱和）；test 已用完，不能再调。
**问题（他们的）**：CSBrain 用 **train 1–5 / val 6–7 / test 8–9**、[2,6] s@200 Hz；
REVE 5,184 个 4 s@250 Hz 但划分未明说；Uni 协议未细报；样本数 5,088 vs 我们 5,184 → 不同子集。

## 4. ADFTD（3 类痴呆）

**结构**：ADFTD（88 人：**36 AD / 23 FTD / 29 CN**）；19 头皮电极、**500 Hz**、睁眼闭眼
**eyes-closed** 静息、约 13.5 min（5.1–21.3）；BIDS `.set`；参考 Cz（数据集含参考 montage），
derivatives 用 0.5–45 Hz + A1-A2 重参考；附 **MMSE/年龄/性别**。
特点：MMSE 差异极大（AD 17.75 / FTD 22.17 / CN 30），年龄与疾病混杂。

**我们的输入**：每人最多 60 个 10 s 段 → 19×5 log 功率与 **5 频带协方差切空间（950 维）** →
段特征**按被试求均值**；logreg/LDA；固定分层 70/30（**61 train / 27 test**，无随机种子）。

**我们的输出**：**被试级 3 类**（不是段级！）→ BA .5969 / K .4304 / wF1 .6224。

**问题（我们的）**：27 个 test 被试；**MMSE/年龄/病程是强混淆**（分类器可能学的是疾病严重度而非诊断类别）；
段数 60 上限截断长记录；只用闭眼静息，无任务态。
**问题（他们的）**：Uni 只写 **65 人**（我们 88 人）→ 子集/协议不同；无其他外部。

## 5. TUSL（3 类 slowing/seizure）

**结构**：TUH EEG Slowing Corpus 2.0.1；**112 个 EDF**；`.tse` 标注 `bckg/slow/seiz`；
候选段 **100/100/100**（≥5 s，中位 10 s）；我们加载 **299 段 / 38 患者**（1 段因导联名匹配失败被丢）；
**19 导、256 Hz、10 s**；患者级划分：30 患者 236 段 train / **8 患者 63 段 test（每类 21）**。

**我们的输入**：段级 19×T → bp95 / 相对 / stats / theta 协方差 / 切空间；LDA/logreg；train 内患者 4 折选。

**我们的输出**：**段级 3 类**（患者分组评估）→ 固定 test BA .5714；nested patient 5 折 .6718；
R 臂（相对 delta+theta）3 类 .4822。

**问题（我们的）**：**8 个 test 患者**、299 段；test 的类别被**人为平衡**成 21/21/21（真实患病率不是 1:1）；
1 段因导联解析失败丢失（说明解析对通道名敏感）；test 一次。
**问题（他们的）**：CSBrain 245 样本、6:2:2、23 导、10 s@200 Hz，**是否 patient-independent 未说明**；
同语料（TUEG）预训练；BA .8571 高度可疑（只能当上限）。

## 6. HMC（5 类睡眠分期）

**结构**：HMC sleep staging 1.1；**151 患者**，每人 1 个 EEG EDF（≈7.1 h）+ 专家评分；
**8 通导**：`F4-M1 / C4-M1 / O2-M1 / C3-M2 / EMG chin / E1-M2 / E2-M2 / ECG`（参考 M1/M2 **不对称**）；
**256 Hz、30 s epoch**；**137,243 个有标注 epoch**；5 类分布：
W 23,686 / N1 15,548 / N2 50,083 / N3 26,671 / R 21,255。

**我们的输入**：4 EEG×5 频带 + 总功率 + EMG/EOG = **28 维/epoch**（缓存）；±1 epoch 上下文；
logreg（+被试 z）/ HistGB / ET。

**我们的输出**：**30 s epoch 5 类**；固定 70/30 **106 train / 45 test 患者**；train-only 5 折 OOF
**.7043（base）/ .7202（调权）**；test .6814（复用，开发估计）。

**问题（我们的）**：test 已复用一次；**N1 recall 只有 .33–.43**（N1 本身难 + 类别少）；被试 z 是 transductive。
**问题（他们的）**：CSBrain 用 **前 100/25/26 被试（subject-independent）**，其他家 split 未报；
epoch 数与外部一致（137,243）说明数据同版本，但 split 不同 → 不可直接比；外部不报逐类。

## 7. TDBrain（2 类精神/神经科诊断，四口径）

**结构**：TDBRAIN V3.1（加密 BDF）；`participants.csv` **1,363 行**；
我们实际用 **1,036 例 restEC**（有可用 recording + indication 非空）；
**33 通导 = 26 EEG + 4 EOG（VPVA/VNVB/HPHL/HNHR）+ ECG（Erbs）+ EMG（Mass）+ Status（触发通道）**；**500 Hz、121 s** 闭眼静息；一例一被试。
indication：MDD 322（其中**仅 311 是纯 `MDD`**，其余是 `MDD/ADHD`、`MDD/ANXIETY` 等复合标签）、
HEALTHY 183、ADHD 204、NAN 257、SMC 119、OCD 40 等。
四口径：A MDD vs HEALTHY（490）；B HEALTHY vs 其他（1,036）；C 官方 MDD vs non-MDD（1,036）；D MDD vs 其他诊断（857）。

**我们的输入**：26 导 ×121 s → **bp130**（26×5）+ **5 频带协方差切空间**；logreg；切空间 refs 只用 train。

**我们的输出**：**被试级 2 类**；每口径固定 70/30（seed 20261113）→
A 343/147、B 725/311、C 725/311、D 599/258；eval 各一次。

**问题（我们的）**：**标签定义**——C 口径只认纯 `MDD`（311 例），把 **39 例复合 MDD**
（`MDD/ANXIETY` 9、`MDD/OCD` 9、`ADHD/MDD` 5、`MDD/ADHD` 3、`OCD/MDD` 2 等）当 **non-MDD**；
这 39 例占 1,036 的 3.8%、占“带 MDD 标签”的 12.5% → 官方口径的 C 被系统性标签噪声拖低；
indication 字符串还有大小写变体（`bipolar` vs `BIPOLAR`）需 `upper()` 归一；
HEALTHY 只有精准 `HEALTHY`（179 例），而 `NAN/UNKNOWN` 257 例被排除 → 选择偏差；
共病/用药/年龄未入模；A 口径被轴检验证明是 health-vs-patient。
**问题（他们的）**：Uni 的 2 类**定义未报告**（论文/仓库都查不到）；【推断】用全量 1274 队列；
REVE 预训练语料**含 TDBRAIN** → 不能当 TDBrain 基线；无其他外部对照。

## 8. Zyma Workload（2 类静息/心算）

**结构**：PhysioNet `eegmat` 1.0.0（= Uni/NeuroLM 的 “Workload”）；**36 被试 × 2 文件**；
**21 通导 = 19 EEG + A2-A1 + ECG**；**500 Hz**；0.5–45 Hz + 50 Hz notch；耳参考。
`_1` = **闭眼静息**（数据集说明：存最后 3 min，实测 80–188 s，sub-31 只有 80 s）；
`_2` = **心算任务**（serial subtraction，实测 62 s）；2 类；G/B 两组 24/12；年龄 16–26。

**我们的输入**：每条件**前 60 s**、2 s 窗 hop 1 s → 59 窗/文件；4 组特征
（bp95 / bp247 / tan5 / bp247_tan5）；LDA/logreg；预注册 26/5/5 被试（52/10/10 文件）。

**我们的输出**：**文件级 2 类**（窗概率均值）；test 一次性 BA .9000（5 被试）；
零样本 LOSO-31 .7419（AUC .8085）；`tan_tab` AUC .8439。

**问题（我们的）**：test 只有 5 被试；**rest（闭眼）vs task（睁眼心算）→ 眼状态混淆**，
分类器可能抓 alpha 阻断而非 workload（这是**数据集本身**的问题）；rest 时长不一致（README 说 180 s，
实测 80–188 s）；README 滤波描述有笔误（写 “high-pass 30 Hz”，实际 0.5–45 Hz）。
**问题（他们的）**：Uni 的 split **未报告**；NeuroLM 据说同 26/5/5 划分但**数值未逐格核对**；
若用同一数据做预训练（NeuroLM 语料含？）会有 in-domain 优势【未查证】。

## 9. STEW（2 类静息/多任务）

**结构**：STEW（IEEE DataPort）；**48 被试 × {hi, lo}**；14 通导 Emotiv EPOC @ **128 Hz**；
每文件 **150 s**；`lo` = 任务前静息、`hi` = SIMKAP 多任务测试；另附 **1–9 主观 workload 评分**（未使用）；
通道：AF3,F7,F3,FC5,T7,P7,O1,O2,P8,T8,FC6,F4,F8,AF4。

**我们的输入**：每文件 15 个 10 s 窗 → 14×5 log 功率（70 维）；训练 sub01–36 / 测试 sub37–48；
train 内 5 折选 plan。

**我们的输出**：**文件级 2 类**；test 一次 BA .9167 / AUC .9444；R 臂 .500。

**问题（我们的）**：test 12 被试；`hi/lo` 是「任务 vs 静息」而非 workload 等级（任务太粗）；
128 Hz + 消费级 14 导；绝对功率驱动（可能含肌电/眼动/整体幅度）。
**问题（他们的）**：**无外部同数据集对照**（Uni 的 Workload 是 Zyma，不是 STEW）。

## 10. SEED（3 类情绪）

**结构**：SEED；**15 被试 × 3 session × 15 clip**；**62 导**；原始 1000 Hz，Preprocessed_EEG 为 **200 Hz**
（单 trial `62×47,001` ≈ 235 s）；标签 = 每 clip 的 negative/neutral/positive（三类电影片段）。
特点：clip 来自电影，**刺激本身差异大**（低层视觉/听觉特征不同）。

**我们的输入**：**1 s 非重叠段**，每被试每类抽 60 段（seed 20261110）→ G-dev 11 被试 1,980 段 /
E-test 4 被试 720 段；特征 310-D（5 带×62 导）等；11 折选 plan。

**我们的输出**：**段级 3 类 → clip 级投票（vote，主口径）/ 特征均值（fm，次口径）**；
分层结果：E2 .4838；E3 .6566/.7273；**E3+E4 N20 vote .6202 / fm .8376**；E0 .7212/.7354。

**问题（我们的）**：E-test **4 被试**且已被用两次（EXP-041/050）→ 只能当 dev；
**62 导通道顺序是 `curated_unverified`**（未独立确认）；1000→200 Hz 降采样；1 s 段忽略慢变情绪状态。
**问题（他们的）**：Uni 的 SEED **split 未报告**；Table 7 写 “16 subjects / 5-class”与实际（15 被试/3 类）
**矛盾**；预训练含 **SEED-IV**（同被试族）；CSBrain 报的是 SEED-V，不是 SEED。

## 11. DEAP（2 类 valence）

**结构**：DEAP；**32 被试 × 40 个 1 min 音乐视频 trial**；**40 通导 = 32 EEG + 8 外周**；**128 Hz**；
每 trial 63 s（3 s 基线 + 60 s）；标签是**每 trial 自评** valence/arousal/dominance/liking（1–9）。

**我们的输入**：7 维 trial 特征（5 频带 + DASM/RASM 不对称）；logreg(balanced)；32 折 LOSO；
二类 valence（>5 vs <5，=5 排除）。

**我们的输出**：**trial 级 2 类**；池化 BA **.5022 / .4879**（≈chance，负结果，已冻结）。

**问题（我们的）**：单 trial 自评标签噪声大；7 维特征太弱；**历史上有过 `.mat` 标签轴错误**
（已修正，见 `notes/deap-python-label-corruption-2026-11-12.md`）；跨被试近 chance。
**问题（他们的）**：REVE/CSBrain/Uni 都不报 DEAP → **无同数据集外部对照**。

## 12. FACED（9 类情绪 / valence / arousal，已暂停）

**结构**：FACED；**123 被试 × 28 个 30 s 视频 trial**；**32 导、250 Hz**；
9 类情绪（anger/fear/disgust/sadness/amusement/inspiration/joy/tenderness/neutral）；
每 trial 12 项 0–7 自评（含 valence/arousal/liking/familiarity）；区组设计（3 正/3 负/1 中）。
**dev**：sub000–040 + sub061–101（82 人）；**test**：sub041–060 + sub102–122（41 人，**未读**）。

**我们的输入**：bp7 / bp160（通道×频带）窗特征；LOSO/E2；标准化 / 相对 / 被试 z。

**我们的输出**：**trial 级** valence（2 类）/ arousal（2 类）/ emotion9（9 类）；
dev 最好：valence .5645（E3）、arousal .5529、9 类 .2463（chance .111）。

**问题（我们的）**：**暂停**——test 始终未读；9 类基本不可学；dev 只有 82 人。
**问题（他们的）/ 数据集本身**：2026-06 预印本证明 FACED 的分类主要反映**刺激身份**而非情绪
（同一视频片段被同一批人看）→ **任务效度问题**；即使 REVE/CSBrain 报了 FACED 数字也不可比。

## 13. Workload_pBCI（MATB 3 类）

**结构**：pBCI；**15 被试（P01–P15）× 3 session**；每 session 有 `MATBeasy/med/diff` 与 `RS`（静息）；
**61 导（10-10）+ 电极定位文件**；**250 Hz**；`.set`（EEGLAB）；3 类难度；RS 未使用。

**我们的输入**：305 维 log bandpower（61×5）；LDA/logreg；12 折（dev 12 被试 / test 3 被试）。

**我们的输出**：**trial/window 3 类**；F BA **.4612**；E2 .4825；R 臂 .311/.284（负结果）。

**问题（我们的）**：**15 被试、3 个 test 被试**；3 类难度本身可分性弱；RS 未利用。
**问题（他们的）**：无同数据集外部对照——REVE/CSBrain 的 **MentalArithmetic/Mumtaz** 不是 MATB，
Uni 的 Workload 是 Zyma → 三个 “workload” 数据集不能混。

## 14. T1 = BNCI2014-004（2 类 MI，历史 200 档）

**结构**：9 被试 × 5 session（3 train / 2 test）× 2 类（left/right hand）；**3 通导**；
`X.npy` **(6520, 3, 1126)**；1126 采样点 ≈ **4.5 s**（按 250 Hz【推断】）；类均衡 3,260/3,260。

**我们的输入**：**子集**——G-dev 6 被试（sub-01…06）×3 train session = **2,440 trial**；
E-test 3 被试（sub-07…09）×3 train session = **1,240 trial**（数据自带的 `3test/4test` session 未用）；
90 维 bandpower（3 导×5 带×…）；R/L/F/F-adapt 四臂；G-dev LOSO。**L 臂另用 200 样本档**。

**我们的输出**：**trial 级 2 类**；E-test：F .6476 / R .6416（ITT .6306）/ L .6363 / **F-adapt .6879**；
G-dev F-adapt .6934；随机地板 .5136。

**问题（我们的）**：用的是**子集**（2,440 / 1,240 trial，不是全量 6,520）；3 导信息量有限；
E-test 只有 3 个被试；已不在 P0–P4 主表。
**问题（他们的）**：Uni/CSBrain 都不报 BNCI004 → **无外部对照**。

## 15. T2 = BNCI2014-002（2 类 MI，历史 200 档）

**结构**：14 被试 × 1 session × 2 类（right_hand / feet）；**15 导**（Laplacian：C3/Cz/C4 各 +4 邻导）；
**512 Hz、5.0 s（2561 采样）**；`X.npy` (2240, 15, 2561)；类均衡 1,120/1,120。

**我们的输入**：**子集**——G-dev 10 被试 = **1,600 trial**（160/人）；E-test 4 被试（sub-11…14）= **640 trial**；
90 维 bandpower（15 导 Laplacian）；R/L/F/F-adapt；LOSO。**L 臂另用 200 样本档**。

**我们的输出**：**trial 级 2 类**；E-test：F .4922 / F-adapt .5891；T2-200 .5260；随机地板 .4850。

**问题（我们的）**：用的是**子集**（1,600 / 640 trial，不是全量 2,240）；right 偏置明显（旧诊断）；
E-test 只有 4 个被试；不在主表。
**问题（他们的）**：无外部对照。

---

## 16. 横向：这些数据集上「共同存在」的问题

1. **眼状态/任务混淆**（最严重的一类）：
   Zyma（闭眼静息 vs 睁眼心算）、STEW（静息 vs 多任务）、SEED/FACED（看电影）、DEAP（看视频）——
   「workload/情绪」分类很容易被**眼动、眨眼、注视、肌电**而不是认知状态解释。
   Zyma 是唯一有「rest=闭眼 / task=睁眼」直接证据的：它的强 alpha 差异必然混入眼状态效应。
2. **标签定义与噪声**：
   TDBrain 的诊断字符串（复合标签、`NAN/UNKNOWN`、共病、用药）→ 同一特征 A 口径 .8498 / C 口径 .5601；
   HMC 的睡眠分期是单专家判读（N1 尤其不稳）；DEAP/FACED 是**每 trial 一次自评**；
   TUAB/TUEV/TUSL 是临床判读/事件标注（单一来源，无标注者间一致性）。
3. **类别不平衡与稀有类**：TUEV spsw 1.07%；HMC N1 11%；TUSL test 被**人为平衡**（21/21/21，非自然患病率）；
   TUAB eval 126/150 较轻。
4. **test 被试太少**：BCIC 3 人（08–09 2 人）、Zyma 5 人、SEED 4 人、pBCI 3 人、TUSL 8 人；
   只有 TUAB（253 患者）、TDBrain（147–311 例）、HMC（45 人）、ADFTD（27 人）稍能支撑 CI。
5. **协议/预处理不可对齐**：采样率（128/200/250/256/500/512/1000）、窗长（2/4/5/10/30 s）、
   导联数（3–62）、参考（耳/Cz/M1-M2）、滤波（0.5–45 / 0.3–75 …）全都不同；
   外部大多**不报告 split 与逐类 recall**。
6. **预训练语料重合**：TUAB/TUEV/TUSL 是 TUH 派生，REVE/CSBrain/Uni 都在 TUEG 上预训练且未排除下游；
   REVE 预训练含 TDBRAIN；Uni 预训练含 SEED-IV。→ 这些外部数字只能当**上限参考**。
7. **我们自己的纪律风险**：EA/被试 z（BCIC、HMC、SEED E3/E4）是 transductive；
   TUAB eval、TUEV eval、HMC test、SEED E-test 都已复用 → 只能标开发估计；
   Zyma/BCIC/TUSL/ADFTD/TDBrain 的 test 一次性已用完，不能再调。

## 17. 尚未覆盖 / 需要补的

- **微状态**（TDBrain 计划里剩的一项）、**SEED 的 62 导映射独立确认**、**TUEV eval 患者身份恢复**
  （需要原始 TUH session 表）、**FACED 的刺激身份检验**（用同一 clip 的跨被试一致性做负对照）、
  **Zyma 眼状态控制实验**（如用睁眼 rest 做对照，但数据没有）。
