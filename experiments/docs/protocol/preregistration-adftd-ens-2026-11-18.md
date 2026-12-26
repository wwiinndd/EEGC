# 预注册：ADFTD 跨数据源固定集成一次性 test 评分（2026-11-18）

> **状态**：冻结（本文件在生成 test 预测**之前**写定）。
> **用户批准**：2026-11-18 明确允许调用 ADFTD test，条件为「**不使用 test 调整策略**」。
> **test 预算**：ADFTD 第 2 次 test 调用（第 1 次 = `EXP-128` 切空间 10 s/500 Hz，.5969，已用）。
> **规则**：本文件写定后，成员、特征、超参、聚合方式、评分口径一律不再改；评分结果无论好坏都照实登记，
> **不得据 test 结果改协议或重评**。

---

## 1. 评分对象（primary / secondary，均预先写死）

| 角色 | 模型 | 说明 |
|---|---|---|
| **primary** | `ensemble_cross` | 4 成员等权概率平均：logreg(raw base)、logreg(deriv zsubj)、kbest30(raw base)、pca40(raw base) |
| secondary | `logreg_raw` | raw base（zsubj⊕mean，190 维）+ logreg C=1 |
| secondary | `logreg_deriv` | deriva zsubj（95 维）+ logreg C=1 |
| secondary | `ensemble_raw` | 与 `EXP-186` 完全一致的 5 个 raw 成员（logreg / kbest30 / pca40 / LDA-shrink / 线性 SVM C=0.1）等权概率平均（不含 deriv） |

- 成员来自 `EXP-186/187`（2026-11-18 已在 dev 上固定，未因 test 结果改动）。
- 概率平均：等权算术平均；预测 = `argmax`。

## 2. 数据与预处理（写死）

```text
数据源：/home/argonaut/DataDisk/ADFTD
  raw：sub-XXX/eeg/sub-XXX_task-eyesclosed_eeg.set（19 导 @500 Hz）
  derivatives：derivatives/sub-XXX/eeg/...（0.5–45 Hz 带通 + A1-A2 重参考 + ASR + ICA 去眼/颌伪迹）
通道：Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2,F7,F8,T3,T4,T5,T6,Fz,Cz,Pz（19）
预处理：重采样 256 Hz；非重叠 1 s 段（≈599 段/人）
特征（每被试、被试级聚合）：
  raw base = zsubj(95) ⊕ mean(95)：
    zsubj = 每被试自身 (段×5带×19导) 的逐 (带,导) 均值/标准差归一后按段平均
    mean  = 5 带 log10 bandpower 按段平均
  deriv zsubj = derivatives 上同样计算的被试内 z（95 维）
分类器：StandardScaler + LogisticRegression(class_weight=balanced, C=1, max_iter=3000)（与 EXP-186/187 一致）
  kbest30：StandardScaler → SelectKBest(f_classif, k=30) → logreg（选择器仅在训练折内 fit）
  pca40：StandardScaler → PCA(n_components=40, random_state=0) → logreg
随机性：全部确定性（lbfgs + 固定 random_state）→ 重跑应逐位一致
```

- **转导声明**：`zsubj` / `deriv zsubj` 使用该被试自己的**无标签**段做被试内归一（`transductive: true`），
  不使用任何标签；test 被试也只用其无标签段。这一点与 dev 阶段完全一致。

## 3. 划分（写死）

- 与 `adftd_rf.py` 逐字相同的**确定性分层 70/30**：每组按 sid 排序取前 70% 训练；
- train 61 人（C20/A25/F16），**test 27 人（C9/A11/F7）**；
- test 名单写死于 `runs/exp236-adftd-test-oneshot-20261118/split_frozen.json`。

## 4. 评分流程（两阶段，代码级隔离）

1. **freeze**：只用 61 个训练被试的标签训练；对 27 个 test 被试输出各模型概率；
   预测写入 `predictions_frozen.json`，并对其字节算 **sha256** 写入 `freeze.json`。
   此阶段代码路径**不读取** test 标签（`load_test_labels` 只在 score 阶段调用）。
2. **score**：先重算 `predictions_frozen.json` 的 sha256 并与 `freeze.json` 比对；
   一致后**一次性**读取 27 个 test 标签，计算指标；写 `test_score.json`。

## 5. 指标与统计

- primary：被试级 **BA**；同时报 Kappa、weighted F1、逐类 recall（C/A/F）。
- 被试重抽 bootstrap 2000 次（seed=0）给 BA 95% CI（n=27，CI 会很宽，如实报）。
- secondary：同上；另给 `ensemble_cross − logreg_raw` 的配对 bootstrap Δ（描述性，不作主结论）。

## 6. 污染披露（必须与结果一起报告）

- **这 27 个 test 被试同时也是 dev LOSO(88) 的一部分**，且本轮 dev 报告里已经出现过 70/30 数字
  （如 `EXP-187` 的 70/30 .7157）。因此本次评分的正确定位是：
  **「固定 27 人切分上的确认性评分」**，不是盲测；不能宣称"未见过 test"。
- 能保证的是：**协议在评分前已冻结（`EXP-186/187`，2026-11-18），评分后不再改动**；
  本轮 dev 的模型选择只基于 LOSO/嵌套/置换，没有用 70/30 的 27 人标签做成员选择。
- 因此结果只进 `status: final` 的**本协议行**，不改变 `adftd-f-e2-final`（.5969，旧协议）与
  `adftd-f-e2-zsubj-mean-loso-dev`（.6601，dev 基座）的既有定位。

## 7. 判定规则（先写死，避免事后解释）

- 无论 primary 的 BA 落在哪个区间，都按实登记为**该冻结协议的 test 数字**；
- 若 primary 的 test BA 低于 dev LOSO 的 .7023，**只能解释为切分/样本波动或 dev 高估**，
  **不得**回头改成员、加校准、换特征后重评；
- 若需要新协议，必须写新的预注册并申请新的 test 预算。

---

## 8. 冻结记录（读取 test 标签之前写入）

```text
冻结时间：2026-11-18T12:06:28+0800
run：runs/exp236-adftd-test-oneshot-20261118/
split_frozen.json sha256：cd5f7956c2cec7304ab6eb4c072125d37d7660be16f08a35110940825c8b28fb
predictions_frozen.json sha256：a0a84aea16d1e3521795869be33be4ad011bae827a51bd4fe12b55114206227d
训练/测试：61 / 27（test = C9/A11/F7）
数据指纹 participants.tsv sha256：bd17cf02ec9733c9029d4a6d977b2918309b3c667ff9ceb1b5dce6e3cebccbc1
```

- 以上 hash 在**未读取 test 标签**的 `freeze` 阶段生成；`score` 阶段会先重算预测 hash 并比对，
  一致后才一次性读标签评分。
- 从此刻起协议冻结：评分后不得改成员/特征/超参/聚合，也不得重评。
