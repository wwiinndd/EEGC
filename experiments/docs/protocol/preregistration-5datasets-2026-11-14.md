# 五份预注册（同协议一次性评估）：BCIC / Zyma / TUEV / HMC / TUAB（2026-11-14，Round 5）

> 50 轮 goal 的 **P0 收口轮**：把 5 个可对齐数据集的「一次性同协议评估」**在跑之前写死**。
> 规则来源：[`test-budget-2026-11-14.md`](test-budget-2026-11-14.md) §1/§3/§5；
> 协议来源：[`alignment-inventory-2026-11-14.md`](alignment-inventory-2026-11-14.md) 与 R2–R4 的核对笔记。
> 本轮**没有读任何 test 标签、没有训练**；本文件是承诺书，不是结果。
> 机读版：`runs/exp145-prereg-20261114/preregistrations.json`。

## 0. 总览（执行时按此顺序）

| # | 数据集 | 划分（预注册） | 输入/窗 | 选型位置 | test 预算 | 协议复现轮 | 参考外部数字 |
|---:|---|---|---|---|---|---|---|
| 1 | **BCIC-IV-2a** | train A01–A05 / val A06–A07 / test A08–A09 | 22 导；去均值 + 0.3–40 Hz；[2,6] s → 800 采样 @200 Hz | train 内 LOSO（A01–05） | 1 次（08–09，1,152 trial） | R6–7 | CSBrain .5657 / REVE .6396 |
| 2 | **Zyma Workload** | train 00–25 / val 26–30 / test 31–35 | 19 EEG；0.1–75+notch50；200 Hz；**末 60 s**；4 s/hop 2 s（29 窗） | val（26–30）文件级 BA | 1 次（10 文件 / 290 窗） | R8–9 | NeuroLM .6172–.6345（窗级） |
| 3 | **TUEV** | test=官方 eval；train/val=官方 train 前缀 80/20（seed 4523, sorted） | 16 双极；0.1–75+notch50；200 Hz；5 s | train 内 5 折（按前缀分组） | 1 次（158 文件 / 28,305 窗） | R10–11 | Uni .6991 / CSBrain .6903 |
| 4 | **HMC** | train SN001–100 / val SN101–125 / test SN126–151 | 4 EEG（F4/C4/O2/C3）；30 s @256 Hz；24 维特征 | train 内 5 折（按被试） | 1 次（26 患者 / 23,871 epoch） | R12–13 | REVE .7401 / CSBrain .7345 |
| 5 | **TUAB** | test=官方 eval；train/val=官方 train 按患者 80/20（seed 20261115） | 16 双极；0.1–75+notch50；200 Hz；10 s | train 内 5 折（按患者） | 1 次（276 recordings / 253 患者） | R14–15 | REVE .8315 / Uni .8197 |

**执行时序（2026-11-14 明确）**：表里的「协议复现轮」只做 **dev**（train/val，不碰 test）；
**5 个一次性 test 统一在 P3（R36–45）按本文件执行**，每个数据集一个协议只用一次。

**五个数字的用途**：都只用于「同协议、同划分」的对照；每个都必须在笔记里同时给 12 字段划分块、
直接写「与外部差多少 pp」以及「差距可归因于什么（表示/预训练/样本）」。

## 1. BCIC-IV-2a（→ CSBrain / CBraMod 协议）

**预注册（冻结）**

```text
数据集与版本：BNCI2014-001（BCIC-IV-2a）；本地 X.npy (5,184, 22, 1001) @250 Hz
任务与标签定义：4 类 MI（left/right/feet/tongue）；标签=数据集原生；无复合标签
原始规模：9 被试 × 2 session × 288 trial = 5,184
我们的通道：22 EEG（原始 25 含 3 EOG，本地已只留 EEG）；单极；无重参考
我们的窗/epoch：逐 trial 去均值 → 0.3–40 Hz（butter 5 阶）→ 取 [2,6] s 前 1,000 采样 → 重采样 800（=4 s@200 Hz）
划分单位：被试级（session 不隔离：A0x 的 E/T 两 session 同侧）
划分来源：CBraMod/CSBrain 公开脚本：train A01E/T–A05E/T，val A06E/T–A07E/T，test A08E/T–A09E/T
规模：train 5 被试 **2,784 trial**（2,880 − 96）/ val 2 被试 1,152 / test 2 被试 1,152（08 的 E/T + 09 的 E/T）
选择方式：train（A01–A05）内 LOSO（留一被试）+ 内层 3 折按 session 分组；val 只报不选
test 使用状态：08–09 在 exp132（旧协议、train 01–06）用过 1 次 → 本次为**同协议第 1 次**
transductive：**否**（不用 EA）。若另报 EA 变体，必须单列并标 transductive，不得与主数字并列
指标：BA 为主 + Kappa/wF1/逐类 recall + AUC(ovr)；阈值 argmax
```

**为了「完全相同」做的两件事（必须照做，否则降级为「协议不同」）**

1. **丢 96 trial**：CBraMod 旧脚本对 `A04T` 只处理 j=3..6（少 2 个 MI run × 48 = 96），CSBrain 的 5,088 就是这么来的
   → 我们**删掉 subject 4 / session 1test / run 0–1 的 96 trial**（本地 `meta.csv` 有 `run` 列）。先置后删，**不做任何挑选**。
2. **不用 EA**：CBraMod 只做逐 trial 去均值 + 带通；EA 是我们旧管线的做法（transductive），本次主数字不用。

**允许的调参范围**：特征族（带宽/功率比/协方差切空间）、分类器（logreg/LDA/ET/**RBF-SVM**）、CSP 类空间滤波——
只在 **train（A01–A05）内部 LOSO** 上选；val 只在选完之后看一次，**不参与选择**。

> **v1.4 修订（2026-11-14 R17，test 尚未执行）**：BCIC 一次性 test 时**固定使用 CSP(8–30)+RBF-SVM**，
> 不再在 CSP 网格上做选择。依据：R17 嵌套 OOF .3341 < 固定配置 .3800；网格选型方差大于配置差异。

> **v1.1 修订（2026-11-14 R7，test 尚未执行）**：分类器候选加入 **RBF-SVM**。依据是 R7 的 train-LOSO 结果
> （切空间+RBF-SVM .3542 > 线性 LDA .3337；见 [`bcic2a-dev-round2-2026-11-14.md`](bcic2a-dev-round2-2026-11-14.md)）。
> 选型仍只在 train 内 LOSO 完成，val/test 均未参与；本修订记录在案，执行 test 后不再改动。

**停止条件**：train 内 LOSO 连续 2 轮（P2 共 2–3 轮）BA 不超本轮最好值 → 关闭 BCIC、进下一个。

## 2. Zyma Workload（→ NeuroLM 协议）

**预注册（冻结）**

```text
数据集与版本：PhysioNet eegmat 1.0.0；36 被试 × 2 文件（rest=_1 / task=_2）
任务与标签定义：2 类（rest=0 / task=1）；文件级标签；无复合标签
原始规模：72 文件；500 Hz；rest 80–188 s，task 62 s
我们的通道：19 EEG（丢 A2-A1 与 ECG）；单极；无重参考
我们的窗/epoch：0.1–75 Hz + 50 Hz notch → 200 Hz；**末 60 s**；4 s 窗 hop 2 s（29 窗/文件）
划分单位：被试级
划分来源：NeuroLM 公开脚本（0–25 / 26–30 / 31–35），与我们的预注册一致
规模：train 26 被试 52 文件 1,508 窗 / val 5 被试 10 文件 290 窗 / test 5 被试 10 文件 290 窗
选择方式：**train（00–25）内部 LOSO 窗级 BA** 在 25 组候选里选一组（{tan5_4s, tan5_2s, tan5_both, bp95, bp95_tan5, bp_rel, tan5_both+brel} × {logreg C∈{.1,.3,1,3}, LDA}）；
val（26–30）只报不选（**v1.2 修订**，理由：val 只有 5 被试，bootstrap 显示 36% 会误选 bp95，差 7 pp）
test 使用状态：test 31–35 在 exp133（旧协议：首 60 s、2 s 窗、500 Hz）用过 1 次 → 本次**同协议第 1 次**
transductive：否（不做被试 z；被试 z 变体若报，单列并标注）
指标：**窗口级 BA 为主**（对齐 NeuroLM 的 2,088 窗单位），文件级 BA/AUC/Kappa 并列；阈值 argmax
```

**判定「成功」的口径**：只看 test 的窗级 BA 与文件级 BA，各报 95% bootstrap CI（文件级 2,000 次）。
**不允许**用 test 选阈值、选特征、选模型；也不允许把 R2 的 dev 数字（.7493）当成 test 预测。

## 3. TUEV（→ BIOT/LaBraM 5 s 协议）

**预注册（冻结）**

```text
数据集与版本：TUH EEG Event Corpus（本地 v2.0.1）；517 文件可用（1 个缺 T1/T2 被跳）
任务与标签定义：6 类（1 spsw / 2 gped / 3 pled / 4 eyem / 5 artf / 6 bckg）；`.rec` 原生
原始规模：113,353 条事件（全 1.0 s）；可用 112,237 窗
我们的通道：16 双极（FP1-F7, F7-T3, T3-T5, T5-O1, FP2-F8, F8-T4, T4-T6, T6-O2,
            FP1-F3, F3-C3, C3-P3, P3-O1, FP2-F4, F4-C4, C4-P4, P4-O2）
我们的窗/epoch：0.1–75 Hz + 50 Hz notch → 200 Hz；5 s（1,000 采样）；事件 [start−2 s, end+2 s]；3× 平铺
划分单位：窗（沿用官方 eval；train/val 在官方 train 内按文件前缀分组，不跨前缀）
划分来源：test=官方 eval；val=290 前缀中 20%（seed 4523，sorted → 58 个前缀）
规模：train 286 文件 68,270 窗 / val 73 文件 15,662 窗 / test 158 文件 28,305 窗
选择方式：train（286 文件）内 5 折（按前缀分组）；val 只报不选
test 使用状态：官方 eval 在旧 2 s refine 协议下复用 ≥3 次（.5435 开发估计）→ 本次**新协议第 1 次**
transductive：否（不做归一化；每特征 train 内标准化）
指标：BA 为主 + Kappa/wF1/逐类 recall（**spsw 单独一行**，因 1.07% 稀有类）；阈值 argmax
```

**特征/模型（v1.5 修订，2026-11-14 R27，test 未执行）**：**morph224 ⊕ morph2 的等权概率平均**
（R22 口径，两个 5 s 窗形态特征块 + logreg(C=0.5, balanced)；OOF .6011 / val .6104），
并同时报 base_small（base128 .1 / morph224 .45 / morph2 .45）作参考。
**不使用** R27 在 OOF 上网格选出的 .1/.4/.5 权重（选择偏差 > 提升幅度）。
**已知限制**：样本数 112,237 vs 外部 112,491（0.23%，因跳过文件/语料版本不同）→ 报告时写这句。

## 4. HMC（→ CSBrain 100/25/26 协议）

**预注册（冻结）**

```text
数据集与版本：HMC sleep staging 1.1；151 患者；137,243 个 30 s 有标注 epoch
任务与标签定义：5 类（W/N1/N2/N3/R）；专家判读；无复合标签
原始规模：151 患者 × 1 次整夜记录；256 Hz
我们的通道：4 EEG（F4-M1 / C4-M1 / O2-M1 / C3-M2）；双极；ECG 不用；不用 EMG/EOG（主口径）
我们的窗/epoch：30 s @256 Hz → 4 EEG × 5 频带 log 功率 + 总功率 = 24 维
划分单位：患者级
划分来源：CSBrain 公开脚本：natsorted(SN001…SN151) → [:100]/[100:125]/[125:]
规模：train SN001–SN100（91,248）/ val SN101–SN125（22,124）/ test SN126–SN151（23,871）
选择方式：train 内 5 折（按患者）+ val 确认；val 之后不再改
test 使用状态：SN126–151 在旧 45 人复用 test 中出现过（旧协议）；本次**新协议第 1 次**
transductive：否（主口径不用被试 z；若报被试 z 变体，单列并标注）
指标：BA 为主 + Kappa/wF1/逐类 recall（**N1 单独报**）
```

**允许的调参**：模型（logreg/LDA/HistGB/ET）、类别权重、±1 epoch 上下文（若实现，必须只用 train 侧统计）。
**不允许**：用 test 的类别分布调先验；用 test 调阈值。

## 5. TUAB（→ 16 双极 10 s@200 Hz 协议）

**预注册（冻结）**

```text
数据集与版本：TUAB v3.0.0（本地 edf/train + edf/eval），01_tcp_ar montage
任务与标签定义：2 类（normal / abnormal）；recording 级标签；无复合标签
原始规模：2,717 train recordings（108,560 个 10 s 窗，旧口径）/ 276 eval recordings（253 患者）
我们的通道：16 双极（同上 TUEV 的 16 对）
我们的窗/epoch：0.1–75 Hz + 50 Hz notch → 200 Hz；10 s（2,000 采样）不重叠；整段按窗铺满
划分单位：recording → 患者（官方 train/eval 患者不重叠）
划分来源：test=官方 eval；train/val=官方 train 患者 80/20（**seed 20261115**，固定）
规模：train ≈2,174 recordings / val ≈543 / test 276（实际数由重建后的 split.json 给出）
选择方式：train 内 5 折（按患者）；val 只报不选
test 使用状态：eval 已被 B/E3/F 等复用 ≥3 次（.7944 开发估计）→ 本次**新协议第 1 次**
transductive：否
指标：recording 级 BA 为主（窗概率均值 → recording），AUC/Kappa/wF1/逐类 recall
```

**已知限制**：外部（REVE .8315 等）同语料 TUEG 预训练且未声明排除 TUAB；LaBraM 代码是 **23 单极**，
16 双极是 BIOT 口径 → 我们按 16 双极（与论文报告值一致），并在报告里写清。

## 6. 冻结、变更与纪律

> 修订记录：**v1.1（2026-11-14，R7）** BCIC 分类器候选加入 RBF-SVM（依据 train-LOSO .3542 > .3337，test 未执行）。
> 修订记录：**v1.2（2026-11-14，R8）** Zyma 选型改为 train-LOSO（val 只有 5 被试，36% 会误选；test 未执行）。
> 修订记录：**v1.3（2026-11-14，R9）** Zyma 特征/模型网格扩到 25 组（多尺度切空间 dev +1.46 pp；test 未执行）。
> 修订记录：**v1.4（2026-11-14，R17）** BCIC 固定 CSP(8–30)+SVM，不做网格选择（嵌套 .3341 < 固定 .3800；test 未执行）。
> 修订记录：**v1.5（2026-11-14，R27）** TUEV 固定 morph224⊕morph2 等权投票，不用 OOF 网格权重（test 未执行）。

1. **本文件一经执行任何 test，即冻结**；后续任何改动都写成 v2 并**新的 run**，旧 test 使用不撤销、不覆盖；
2. 每份评估必须产出：`trial/window 预测` + `metrics.json`（BA/AUC/Kappa/wF1/逐类 recall/CI）+
   12 字段划分块 + `test-budget` 台账追加一行；
3. **一个数据集一个协议的 test 只用一次**；用完该数据集的同协议 gate 即关闭；
4. **transductive 变体单列**（BCIC 的 EA、HMC/SEED 的被试 z），不与零样本口径并列；
5. 旧数字（.5272/.5825、.9000、.5435、.6814、.7944）**原样保留**，对外表里注明「旧协议/开发估计」。
