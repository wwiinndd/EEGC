# TUSL 一次性 test 预注册：纵向双极 + 5 带 bandpower + SVM(C=3)（2026-11-17，**未执行，等批准**）

> 状态：**draft / 待用户批准**。本文件冻结协议；在用户明确批准前**不运行任何 test 评分**。
> 依据：`notes/tusl-bipolar-2026-11-17.md`（dev 结果）、`notes/tusl-split-2026-11-17.md`（留出 test 组）、
> `INV-035`（测试标签只在预测冻结后评分一次）、`docs/analagent/27-eval-standard.md` §8。
> 脚本（已实现、dev 已跑）：`tools/tusl_bip_dev.py`（bipolar 特征/分类器）；
> test 评分脚本需另行实现（`tools/tusl_bip_test_oneshot.py`），它必须**先冻结预测再读标签**。

## 0. 要回答的问题

在 TUSL-1 留出的 **8 患者 / 105 段** test 组上，冻结的 dev 最优 pipeline
（纵向双极 + 5 带 log bandpower + SVM-RBF）的一次性 BA 是多少？

## 1. 冻结的 pipeline（不再改）

| 项 | 冻结值 |
|---|---|
| 通道 | 本地 19 导 → **纵向双极 8 对**：Fp1–F3, F3–C3, C3–P3, P3–O1, Fp2–F4, F4–C4, C4–P4, P4–O2 |
| 采样/窗 | 256 Hz 原生；10 s 非重叠（按 `.tse` 的 start/stop） |
| 滤波 | **无**（0.1–75 Hz + 60 Hz 陷波在 dev 上无增益，不启用） |
| 参考 | 双极（不另做 CAR；CAR→双极与双极逐位相同） |
| 特征 | 5 频带（1–4/4–8/8–13/13–30/30–45 Hz）log10 bandpower，8 导 × 5 带 = 40 维；welch nperseg=512, noverlap=256 |
| 标准化 | `StandardScaler`，**只在 train 段上 fit** |
| 分类器 | `SVC(kernel='rbf', C=3.0, gamma='scale', class_weight='balanced')` |
| 训练数据 | TUSL-1 的 train 组（22 患者 / 111 段）**+ val 组（8 患者 / 83 段）合并训练**（见 §2 选择理由） |
| 决策 | argmax；无阈值调优、无校准、无集成替换 |

> **训练集口径的选择**：dev 阶段所有 CV 都用全部 38 个患者的 OOF 来评估，
> 因此 test 评分时把 train+val 合并训练（194 段）才与 dev 口径一致；
> 不采用"只用 train 训练"的变体（那会引入未评估过的口径差）。

## 2. 划分（TUSL-1 已冻结，seed 0，见 `runs/exp203-tusl-patient-split-20261117/tusl_split.json`）

| 组 | 患者数 | 段数 | 患者 |
|---|---:|---:|---|
| train | 22 | 111 | —（见 JSON `split_seed_main.train_patients`） |
| val | 8 | 83 | aaaaajns, aaaaamoa, aaaaamyc, aaaaajqo, aaaaaltw, aaaaaogd, aaaaaasy, aaaaabiw |
| **test** | **8** | **105** | **aaaaamhb, aaaaapks, aaaaaaju, aaaaaegi, aaaaaanrc, aaaaaogk, aaaaapas, aaaaajqb** |
| test 类别 | — | 105 | bckg 41 / slow 40 / seiz 24 |

> 注：上面 test 名单以 JSON 为准（本文件手抄可能有字符误差，执行脚本必须从 JSON 读取患者 id）。

## 3. 评分流程（一次性、不可重跑）

1. 从 `exp203` 的 JSON 读 test 患者名单与 train/val 名单；**不打印/不查看任何 test 标签**；
2. 用 train+val 段拟合 §1 的 pipeline；对 test 段算概率与 argmax；
3. **先**把预测（患者 id、段索引、概率、预测标签）写入 `predictions/tusl_bip_test/predictions.jsonl`
   并计算 sha256 冻结（写进 `freeze.json`），**再**在评分脚本里读 test 标签；
4. 评分：BA（主）、Kappa、weighted F1、逐类 recall、混淆矩阵；CI：
   - **患者级 bootstrap（n=8）作为主 CI**（评测单位是患者）；
   - 段级 bootstrap 仅作分析层，不单独引用；
5. 结果写入 `runs/exp220-tusl-bip-test-oneshot-<date>/`（run + `arm.json` + note），
   并在 `metrics/final_numbers.yaml` 记 `status: final`、`test_used: once`。

## 4. 预先声明：预期区间与接受标准

- dev 参考：**固定规则 .7438 ± .0136**（5 seed 重复 CV）；**嵌套（保守）.7234 ± .0287**；
- 一次性 test 只 105 段 / 8 患者 → **预期 CI 会非常宽**（±0.1 以上）；
- **不设"达标"门槛**：本预注册的目的不是挑选阈值，而是把 dev 冻结协议在一个未读过的 test 组上
  报一次。无论结果如何都按 §3 报告（若显著低于 .65，说明 dev 的 6:2:2/重复 CV 与这 8 患者差异大，
  需在笔记里解释，而不是换协议重跑）。

## 5. 成本与合规

| 项 | 值 |
|---|---|
| 消耗的 test 预算 | TUSL test 组 **1 次**（此前从未评分；`notes/test-budget-2026-11-14.md`） |
| 是否 transductive | 否（标准化只用 train+val 段） |
| 是否读 test 特征 | 是（评分必需）；**预测冻结之前不读标签** |
| 预注册哈希 | 协议块（§1–§4）与 `tools/tusl_bip_dev.py` 的 sha256 在执行前写入 run |
| 需要用户 | **一句明确批准 + 授权消耗这 1 次 test** |

## 6. 12 字段划分报告块（若执行，按此填）

```text
数据集与版本：TUSL（Epolepsy/TUSL/edf）；38 患者 / 299 段
任务与标签定义：3 类 bckg/slow/seiz；原生 .tse
原始规模：112 EDF；299 段（丢 <5 s 尾段）
我们的通道：19 导单极 → 纵向双极 8 对
我们的窗/epoch：10 s 非重叠；256 Hz；无滤波
划分单位：患者（folder）
划分来源：TUSL-1 冻结切分（patient-level stratified 6:2:2，seed 0）
规模：train 22 患者 111 段 + val 8 患者 83 段（合并训练）/ test 8 患者 105 段
选择方式：无（协议在 dev 冻结；test 只评一次）
test 使用状态：once（本次）
transductive：否
指标：段级 BA（主）/ Kappa / wF1 / 逐类 recall；患者级聚类 bootstrap CI
```

## 7. 待办（批准后）

- [ ] 写 `tools/tusl_bip_test_oneshot.py`（读 JSON 名单 → 冻结预测 → 再评分）
- [ ] 跑一次，产物落 `runs/exp220-*`，登记 runs/INDEX + experiments/INDEX + metrics（final）
- [ ] 更新 `docs/analagent/24` §2.1 的 TUSL 行（此时才允许写 final 数字）
- [ ] 重建图（fig02/03/04 的 TUSL 轴若采用该数字，需同步；当前 fig02 用旧 .5714，需决定是否替换）
