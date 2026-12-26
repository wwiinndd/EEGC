# 预注册：Zyma 逐被试校准复评（新协议 v1，2026-11-14 **先写后跑**）

> 依据用户 2026-11-14 授权（test 可继续读）+ 三条纪律：新协议先预注册、一个协议只评一次、
> 披露 test 历史次数、不用 test 选择/调参。
> 上游 dev：`exp196`（[`zyma-calib-dev-2026-11-14.md`](zyma-calib-dev-2026-11-14.md)）。

## 0. 为什么是新协议

- 旧 test 结果：`exp172` 的 **base 配置（无校准）窗级 .6241**（train 00–25）/ .6276（train+val）；
- 本次是**逐被试无标签校准**（per-subject centering）——从未在 31–35 上评过；
- 因此是「Zyma × 新协议 = 新的一次留出评估」，不覆盖旧数字。

## 1. 固定配置

| 项 | 值 |
|---|---|
| 数据 | PhysioNet eegmat 1.0.0；19 EEG；500 Hz；末 60 s → 200 Hz |
| 窗 | 4 s（hop 2 s，29 窗/文件）+ 2 s（hop 2 s，29）+ 相对功率 95；1,995 维 |
| 划分 | train **00–25**（52 文件 / 1,508 窗）/ **test 31–35**（10 文件 / 290 窗）；val 26–30 不用 |
| 校准（transductive） | 对**每个被试**的 58 个窗减该被试特征均值（尺度保留）；train 与 test 各自校准 |
| 分类器 | logreg(C=3, class_weight='balanced')，StandardScaler 在 train 上拟合 |
| secondary | `subj_z`：被试内 z（均值+标准差）后同分类器 |
| 随机性 | 无（logreg lbfgs 确定性） |

## 2. 指标与报告

- 主：**窗级 BA**（对齐 NeuroLM 的窗级单位）；
- 并列：窗级 AUC、文件级 BA/Kappa、逐被试 BA（5 人全列）；
- CI：窗级 bootstrap 2,000 次（seed 20261114）+ 被试级 bootstrap（5 人重采样，报范围）；
- **transductive 标注**：是（校准用 test 被试自身无标签窗）；
- 一次性：所有数字同一次运行产生，不做 test 侧阈值/正则调整。

## 3. 判定（跑之前写死）

- 若窗级 BA > **.6241**（旧 base 同协议）：记为「逐被试校准在 test 上有效」，与旧数字并列（协议不同）；
- 若 .58–.6241：校准无实质增益，写负结果；
- 若 < .58：校准不泛化，写负结果并关 Zyma 的 transductive 方向。
- 无论结果如何，都与「外部 DL 基线 .6172–.7069」并列时注明 transductive 设置不同。

## 4. test 使用史披露

| test 集合 | 历史读取 | 明细 | 本次 |
|---|---:|---|---|
| Zyma 31–35（10 文件 / 290 窗） | **2** | exp133 旧协议；exp172 NeuroLM 同协议（base 配置） | **第 3 次（新协议，transductive）** |

## 5. 执行与产物

```bash
.venv/bin/python tools/zyma_test_calib.py \
  --prereg runs/exp197-zyma-test-calib-20261114/prereg.json \
  --out runs/exp197-zyma-test-calib-20261114/zyma_test.json
```

结果写入新笔记 `notes/zyma-test-calib-2026-11-14.md`；旧数字原样保留。
