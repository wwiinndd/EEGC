# EEG-Council 论文报告实验：严格子集包

**打包日期：** 2026-12-26  
**范围：** 只保留 **打包时论文快照 `paper/paper1-2col` 中报告的实验及其证据、复现材料和环境**。  
**前身：** `deliverables/experiment-package-20261223/`（保留为完整归档；本包是其严格子集，不替代旧包的历史记录）。  
**不是公开 release：** 原始 EEG、预训练权重、密钥、agent 完整 transcript 不在包内。

## 0. 快速校验

```bash
python3 scripts/verify_manifest.py
python3 scripts/verify_reported_numbers.py
```

期望：九个主结果逐一 PASS；`verify_manifest.py` 通过。

## 1. 保留内容

```text
README.md / EXPERIMENTS.md
scripts/                    # manifest 与九个报告值校验
results/
  paper-values.json         # 九个报告值 + 协议限定语
  nine/                     # 九个主结果：metrics、逐单元预测、概率/决策分数
  source-runs/              # 九个主结果对应的源 run 证据（已剔除未报告变体）
  ablation/                 # SEED/TUSL 消融（论文报告）
paper/
  paper1-2col/              # 打包时的论文源与图（2026-12-26 快照）
  paper1-figure-regen/      # 报告图数据与重绘脚本
docs/
  protocol/                 # 论文协议、指标、可比性、预注册
  audit/                    # 论文审计统计（63/21/5/13 等）
  environment/              # 数值环境与已知缺口
  agent/                    # DSH/analagent 环境与过程说明
data-provenance/            # 九个数据集来源、划分、许可提示
code/
  dsh-env/ plugins/         # 论文 agent 环境（角色、prompt、运行脚本）
  rules/ spaces/ schemas/   # 九个论文任务的规则、候选空间、契约
  experiments/task_cards/   # 仅九个论文任务 task card
  tools/ pipelines/         # 数值工具链/环境
  label_maps/               # SEED、BCIC 用到的映射
  release/environment/      # 公开环境清单草案
```

## 2. 相对 2026-12-23 包删除的内容

为了让“只保留论文报告的实验”可核查，以下内容未进入本包：

- `results/agent-runs/`：33 个带 `meta.json` 的 agent run 元数据（论文没有把 33 个作为报告实验；agent 环境代码仍在 `code/`，审计仍在 `docs/audit/`）；
- `results/metrics-registry/`：arm D/T 等未进入当前论文的 DL 表示实验登记；
- `results/runs-INDEX.md`：549-run 全量索引；
- `code/experiments/` 中除九个任务 task card 外的开发实验/items；
- `code/spaces/` 中 `deap`、`stew`、`hmc-sleep-5class-v1` 等未报告版本；
- `code/label_maps/` 中不属于九个报告数据集的映射；
- `results/source-runs/` 中未报告变体脚本（如 SEED/TUEV 的旧 full/OOF 变体、TUEV diagnostic/trainonly 脚本）；
- `code/dl-env/`（当前论文不报告 DL 结果）。

保留 `code/tools/` 是作为**数值工具链/环境**，不是把它当作报告实验记录；其中仍可能有历史开发工具，但所有未报告的实验结果、实验定义和结果目录已从 `results/`、`code/experiments/`、`code/spaces/` 中移除。

## 3. 论文报告实验 → 文件

| 论文内容 | 对应文件 |
|---|---|
| 九个主结果（Tables 1–3、统一指标、AUC/ECE） | `results/nine/<dataset>/`、`results/paper-values.json` |
| 九个主结果的源 run 证据 | `results/source-runs/`（只保留 TUAB/TUSL full、TUEV/SEED opt、TDBrain、ADFTD、BCIC、Workload、HMC 和 audit-replay） |
| SEED/TUSL 知识空间消融 | `results/ablation/` |
| 审计统计（21 errors / 63 records 等） | `docs/audit/` |
| ADFTD `.810` traceability（EXP-178） | `results/source-runs/exp219-adftd-spatial-20261117/` |
| 环境/agent 运行 | `code/dsh-env/`、`code/plugins/`、`docs/environment/`、`docs/agent/` |
| 图数据重绘 | `paper/paper1-figure-regen/` |

完整映射见 `EXPERIMENTS.md`。

## 4. 关键精度说明

九个值来自真实公开 EEG 数据，无合成数据；打包时的 `paper1-2col` 快照不包含 UBM 或 2026-12-24 后的新 heatmap 分析，因此本包也不包含它们；论文后续版本中的这些内容不在本归档范围。报告协议限定语（full OOF、dev、transductive、test 复用）必须随数字引用。

## 5. 不能据此声称

- 不能把九任务报告值说成“独立外部队列验证”；很多任务 test 已复用、部分 dev/transductive。
- 不能把去除的 33 个 agent run、DL 登记、开发变体算作论文报告结果。
- 不能把 `code/tools/` 中所有历史开发脚本都当作论文复现入口；论文报告值以 `results/nine/` 的预测与 `results/paper-values.json` 为准。
