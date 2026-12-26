# 36 · 最终数字登记（metrics registry）

> 状态：**active**（2026-11-17 建立）。
> 最后更新：**2026-11-17**。
> 数据： [`metrics/final_numbers.yaml`](../../metrics/final_numbers.yaml)；
> 阅读版： [`metrics/final_numbers.md`](../../metrics/final_numbers.md)（自动生成，勿手改）；
> 生成器： [`tools/build_final_numbers.py`](../../tools/build_final_numbers.py)。

## 0. 一句话

**所有最终指标数字只登记在 `metrics/`**：一行 = 一个「数据集 × 方法（F/R/L/基线）× 评测层（E0–E4）」，
列覆盖项目原设定的指标组（BA/CI、accuracy、coverage、Kappa、wF1、macro-F1、AUC/AUPRC、逐类、校准、成本），
并强制写 `provenance`（run / experiment / source）与 test 状态。

## 1. 规则

1. **只收已核实、可溯源的数字**；未测/未记录就留空（渲染为 `—`），**不猜、不借**。
2. **主指标**是 `balanced_accuracy`（ITT）；同时报告 coverage、Kappa、wF1、macro-F1、AUC、逐类 recall（`12-metrics`）。
3. **层必须标**（`27-eval-standard`）：E0/E1/E2/E3；E4 已退役（`INV-035`），只允许 `retired_e4` 历史行。
4. **test 状态必须标**：`once` / `reused` / `dev_only` / `none`；`reused` 不得称 clean/held-out。
5. **transductive 必须标**：E3 不得与零样本并列；`feature_mean` 必须写聚合口径。
6. **final 行必须有 provenance**（`source` + `run|experiment`）；改数字必须同时改来源。
7. **E4 结果不进主表/主图/论文 claim**；见 [`notes/e4-retired-2026-11-17.md`](../../notes/e4-retired-2026-11-17.md)。
8. 论文/周报引用数字时，先查本登记，再查对应 run/笔记；冲突以 run/笔记为准并修本表。

## 2. 维护流程

```bash
# 新增/修改一行后
python3 tools/build_final_numbers.py          # 校验 + 重写 final_numbers.md
python3 tools/build_final_numbers.py --check  # 只校验
make verify-final-numbers                     # 门禁
```

### 2.1 同步义务（强制）

改数字**不是**只改 YAML 一行。一次完整的「数字更新」必须同时完成：

| 步骤 | 动作 | 门禁 |
|---|---|---|
| 1 | 证据落盘（run 目录 + 笔记，`notes/` 登记） | `make verify-notes` / `verify-runs` |
| 2 | 改 `metrics/final_numbers.yaml`（`provenance` 同步改） | `make verify-final-numbers` |
| 3 | 重新生成 `final_numbers.md` | `tools/build_final_numbers.py` |
| 4 | 更新文字表：`docs/analagent/24-pipeline-walkthrough.md` §2.1 / §2.1.1（dev 数字只能进 §2.1.1） | 人工审阅 |
| 5 | 重建图：`.venv/bin/python tools/figures_build.py`（INDEX/JSON/CSV 自动更新） | `make verify-figures` |
| 6 | 若进论文/周报 claim，同步 `paper/paper1/README.md` 与对应笔记 | 人工审阅 |

- **dev 数字**与**final/test 数字**分栏：§2.1 的 final 列只能放 `status: final` 的行；
  dev 数字放 §2.1.1，且不得与外部方法的 test 数字并排比较。
- `make verify-figures`（`tools/check_figures_sync.py`）检查：`figures/_build.json` 是否晚于
  `metrics/final_numbers.yaml` 与每张图 `source_data` 里的现存文件、`figures/INDEX.md` 是否由最近
  一次构建写出。失败就重建图。

## 3. 当前状态

- 九数据集 benchmark 的 F 最终行已建立；R/L/E1 的覆盖见 `metrics/README.md` §5；
- 缺 `accuracy/coverage/ECE/Brier` 的行是“未记录”，不是 0；补齐需要 per-trial predictions 或原始结果重算；
- 2026-11-14 后的一次性 test 多数没有 per-trial predictions（`24 §1.1`），
  因此这些指标短期内无法从现有产物补；新 run 必须同时落 `predictions.jsonl`。

## 4. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-17 | 新增 §2.1「同步义务」与 `make verify-figures` 门禁（数字→文档→图 一条链）；登记 46 行 |
| 2026-11-17 | 建立 `metrics/`：37 行初始登记（九数据集 F + 历史 T1/T2/SEED/Workload + E4 retired 行）；生成器/门禁；覆盖矩阵与缺失清单 |

## 附：与臂 D 台账的分工（2026-11-20）

`metrics/final_numbers.yaml` 只收**对外最终数字**；表示对照实验（冻结 CBraMod / LaBraM / 随机初始化 / 20× 重切）
的机读记录在 `metrics/arm_d_representation.yaml`，由 `tools/check_arm_d_metrics.py`
（`make verify-arm-d-metrics`）校验：

- 每个格子必须有 `provenance.run`（路径存在）；
- `split: test` 必须有 `test_authorization` 与非空的 `freeze_file`；
- 指标必须用明确键名（如 `balanced_accuracy`、`auc`、`delta_hand_minus_dl`），**禁止**「.6332 / .6756」这类斜杠写法
  ——除非在 `metrics` 里拆成两个键。

两本台账都**不猜数字**：未测的指标留空，不写估计值。
