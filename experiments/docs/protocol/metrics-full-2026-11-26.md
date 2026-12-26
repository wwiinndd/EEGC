# 九数据集统一指标补录（2026-11-26）

> 执行：独立 session（`/home/argonaut/WeeklyRepo`，`.venv/bin/python`）。
> 任务书：[`notes/task-metrics-supplement-2026-11-26.md`](task-metrics-supplement-2026-11-26.md)。
> 产物：`runs/exp-metrics-full-20261126/<dataset>/{predictions.jsonl, probabilities.npz?, metrics.json}`。
> **本表只用于补录 §4.3 的统一指标，不替换、不改写任何报告值、`metrics/final_numbers.yaml`、
> 图或论文。**

## 0. 一句话结论

九个报告值全部用与报告相同的管线/划分重跑或读取冻结预测，BA 与报告值的最大绝对差为
**4.95e-5**（HMC），全部 ≤ .001，**没有复现失败**。九个 `metrics.json` 的 §2 必填字段齐全；
只剩两处客观缺口：TUSL 的 ECE（管线只有 decision score、没有校准概率），以及聚类数 <10 的
两项（BCIC 2 被试、Zyma 5 被试）的聚类 CI；两项均写为 `null` 并注明原因。
其余可补的 AUC/ECE 已补齐（ADFTD 重跑落盘 logreg 概率，TUSL 落盘 SVC decision score 用于 AUC）。

## 1. 九行总表

评测单位、类别名与顺序见各 `metrics.json` 的 `evaluation_unit` / `class_order` /
`class_names`。BA 的取法：TUAB/TUEV/SEED 取 5 折折内 BA 的均值（与报告值定义一致），
其余取合并 OOF 的单个 BA（TUSL 为 LOSO 合并 OOF，TDBrain/ADFTD 为被试试次，BCIC/Zyma/HMC
为一次性 test）。

| 数据集 | 协议 | n | BA | 报告值 | Δ | κ | macro-F1 | 逐类 recall 范围 | 多数类占比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TUAB | 全量 5 折 OOF，记录级 | 2,990 | .8461 | .8461 | −.00004 | .6935 | .8461 | .778–.914 | .509 |
| TUEV | 全量 5 折 OOF，窗级 | 112,237 | .6737 | .6737 | +.00003 | .5920 | .5618 | .469–.896 | .654 |
| SEED | 全量 5 折，clip 级（feature_mean） | 675 | .7911 | .7911 | +.00001 | .6867 | .7921 | .724–.889 | .333 |
| TUSL | 全量 LOSO 合并 OOF，段级 | 299 | .7625 | .7625 | +.00003 | .6438 | .7594 | .640–.890 | .334 |
| TDBrain | test once，被试级（健康 vs 患者） | 147 | .8498 | .8498 | −.00004 | .7050 | .8525 | .796–.903 | .633 |
| ADFTD | 65 人二分类 LOSO，被试级 | 65 | .8099 | .8099 | −.00003 | .6239 | .8118 | .759–.861 | .554 |
| BCIC-IV-2a | test 预注册（转导），trial 级 | 1,152 | .5851 | .5851 | −.00003 | .4468 | .5850 | .469–.681 | .250 |
| Zyma | test 预注册（转导），窗级 | 290 | .7690 | .7690 | −.00003 | .5379 | .7689 | .759–.779 | .500 |
| HMC | test once，epoch 级 | 23,871 | .7334 | .7334 | −.00005 | .6645 | .7204 | .417–.884 | .370 |

- **多数类占比** = 真值标签中多数类的比例（任务书 §2 的 `majority_prediction_fraction`，
  按真值分布计算）；不是「预测为多数类的比例」。
- `report=0.6737` 的 TUEV 与 `metrics/final_numbers.yaml` 的 `.5546`（一次性 test）、
  `.6011`（train-only dev OOF）**不是同一个数**；本表按任务书取论文 `Ours` 的 `.6737`，
  即报告管线的全量 5 折 OOF。详见 §4.4。
- 本 session 未改任何报告值；TUAB `.8461` 与 `final_numbers.yaml` 的 final test `.8356`
  也不是同一个口径（见 §4.5）。

## 2. 概率类指标与 BA 聚类 CI

| 数据集 | BA 95% CI（聚类单位） | AUC | ECE | 概率已落盘 |
|---|---|---|---:|---:|---|
| TUAB | [.8320, .8590]（2,328 患者） | .9176 | .0357 | 是 |
| TUEV | [.6226, .7139]（370 组：290 患者前缀 + 80 recording） | .9115 | .0307 | 是 |
| SEED | [.7585, .8252]（15 被试） | .9251 | .1284 | 是 |
| TUSL | [.6755, .8261]（38 患者） | .8714¹ | —² | decision score |
| TDBrain | [.7897, .9092]（147 被试） | .8951 | .1039 | 是 |
| ADFTD | [.7133, .9016]（65 被试） | .8841 | .1432 | 是 |
| BCIC-IV-2a | —（2 个 test 被试，聚类数 <10） | .8177 | .1838 | 是 |
| Zyma | —（5 个 test 被试，聚类数 <10） | .8522 | .1205 | 是 |
| HMC | [.7055, .7602]（26 患者） | .9278 | .0356 | 是 |

- CI：按 `grouping_key` 聚类、2,000 次 percentile bootstrap、seed 20261126；
  BCIC/Zyma 因聚类数 <10 不计算（与 `final_numbers.yaml` 对 BCIC 的处理一致）。
  TUAB 的 CI 覆盖全量 2,328 患者，**不能**与 final test（253 患者）的 CI 互换。
- AUC：二分类为阳性类 ROC AUC；多分类为 one-vs-rest macro ROC AUC。
- ECE：top-label expected calibration error，15 个等宽 bin；**这是本轮统一新算的量，
  报告里原本没有**，只作补录，不与任何既有 ECE 比较。
- ¹ TUSL 的 SVC 是 `probability=False`，AUC 由 `decision_function` 的 one-vs-rest macro
  秩统计量计算（`roc_auc_ovr_macro_from_decision_function`），不是概率 AUC。
- ² TUSL 没有校准概率，ECE 记为 `not_available`，不猜；ADFTD 的 logreg 概率已在本轮重跑中
  落盘（BA 与预测不变），AUC/ECE 均为概率口径。

## 3. 逐数据集复现路径

| 数据集 | 报告值来源 | 本轮做法 | BA 一致 |
|---|---|---|---:|
| TUAB | `runs/exp-oof-full-20261125/tuab/results.json`（.8461 ±.0186） | 用同脚本同配置重跑（`run_tuab.py`），只增加逐 recording 预测落盘 | ✅ −.00004 |
| TUEV | `runs/exp-oof-full-20261125-opt/tuev_reported/results.json`（reported_morph224_plus_morph2 .6737） | 同脚本只跑报告主变体，落盘逐窗预测 | ✅ +.00003 |
| SEED | `runs/exp-oof-full-20261125-opt/seed_opt/results.json`（v1_fm_sessionz .7911） | 同配置（逐被试×session z + LDA）重跑，落盘逐 clip 预测 | ✅ +.00001 |
| TUSL | `runs/exp-oof-full-20261125/tusl/results_loso.json`（pooled OOF .7625） | 同脚本只跑 LOSO，落盘逐段预测 | ✅ +.00003 |
| TDBrain | `runs/exp109-tdbrain-models2-20261113/tdbrain_models2.json`（eval base .8498） | 从冻结的 `exp108` 切空间/bandpower 缓存重新执行同一次最终 eval（选中 plan 仍为 `tan5_bp_logreg05`），落盘 test 被试预测 | ✅ −.00004 |
| ADFTD | `runs/exp219-adftd-spatial-20261117/adftd_spatial.json`（two_class.ref.loso .8099） | 同脚本的 2 类 ref 分支重跑（65 人 LOSO），落盘逐被试预测 | ✅ −.00003 |
| BCIC-IV-2a | `runs/exp193-bcic2a-test-transductive-v1fix-20261114/bcic_test.json`（.5851） | **读取** `runs/audit-replay-20261117/bcic_transductive/` 的冻结预测；原 run 的 `aggregate_diff.json` 判定 replay 与原结果 `identical`（max_abs_diff 0.0） | ✅ −.00003 |
| Zyma | `runs/exp197-zyma-test-calib-20261114/zyma_test.json`（.7690） | **读取** `runs/audit-replay-20261117/zyma_calib/` 的冻结预测；`aggregate_diff` max_abs_diff 4.4e-16，`identical` | ✅ −.00003 |
| HMC | `runs/exp174-hmc-test-oneshot-20261114/hmc_test.json`（.7334） | **读取** `runs/audit-replay-20261117/hmc/` 的冻结预测；`aggregate_diff` max_abs_diff 0.0，`identical` | ✅ −.00005 |

固定量：TUAB/TUEV/SEED 的折划分 `random_state=20261125`，分类器内部种子沿用报告配置；
TDBrain/ADFTD 的 split 与原 run 完全一致；BCIC/Zyma/HMC 没有重新拟合，直接读冻结预测。

## 4. 无法精确复现 / 字段缺失 / 口径差异（逐条列，不猜）

1. **TUSL 的 ECE 缺、AUC 为 decision-score 口径**：原管线 `SVC(probability=False)` 没有校准
   概率；本轮落盘了 `decision_function` 以补 AUC（不改预测、不改模型），但 ECE 不可得，
   写 `null` + `not_available`。**ADFTD 已补**：同一 65 人 LOSO 重跑并保存 logreg
   `predict_proba`，预测与 BA 逐位不变，AUC/ECE 均由概率计算。
2. **BCIC、Zyma 的聚类 CI 缺**：test 分别只有 2、5 个被试，聚类 bootstrap 没有意义；
   写 `null` + `not_computed: n_groups<10`，与 `final_numbers.yaml` 对 BCIC 的既有处理一致。
3. **TUAB/TUEV/SEED 的 BA 是「折均值」，不是 pooled OOF**：三者报告值均为 5 折折均。
   `metrics.json` 里同时存了 `balanced_accuracy_pooled`（TUAB .8460、TUEV .6752、SEED .7911），
   与报告值的差都在 .001 内；不要混用两种口径。
4. **TUEV`.6737` 是跨口径数字**：它是报告管线（morph224⊕morph2 logreg）在**全部** TUEV 文件
   （train 286 + val 73 + test 158，112,237 窗）上的 5 折 CV，训练折会包含官方 val/test 域的窗；
   诚实的 held-out 数字仍是 `.5546`（一次性 test）/ `.6011`（train-only OOF）。
   本表只补指标，不主张 `.6737` 是 test 成绩。
5. **TUAB`.8461` ≠ `final_numbers.yaml` 的 `.8356`**：`.8461` 是 2026-11-25 全量 5 折 OOF
   （2,990 recordings / 2,328 患者），`.8356` 是 final test（276 recordings / 253 患者）。
   本表按任务书复现 `.8461`，没有替换 `.8356`。
6. **SEED`.7911` 的人群是 15 被试**（11 G-dev + 4 原 E-test），不是报告 `.7273` 的 11 被试
   G-dev；且 v1 的逐被试×session z 用了评估被试自己的无标签 session 统计量（转导），
   与 `final_numbers` 里 `seed-f-e3-fm-dev .7273` 不是同一数字。
7. **TUSL 有 9/38 个 LOSO 折是单类别 test 段集**，折内 BA 无定义；这些折不进折均值，
   但全部 299 段都在 pooled OOF 里，报告 `.7625` 正是 pooled OOF。
8. **TDBrain 是 dev 估计**：`exp109` 的固定 70/30 eval 在后续分析中已被复用，不是盲测；
   且 `.8498` 是「健康 vs 已就诊」轴，不是 MDD 特异（官方口径 C 为 `.5601`）。
9. **ADFTD 是 dev LOSO**：65 人 A/C 子集上没有 held-out test；`.8099` 不能与 held-out test 互换，
   也不能与 3 类 A/C/F 的数字混表。
10. **BCIC/Zyma/HMC 的预测来自 audit-replay 冻结文件**，不是本轮重新拟合；三个 run 的
    `aggregate_diff.json` 均判定 `identical`。若要求「全部重跑」，BCIC 约 2 min、Zyma/HMC 需读原始
    缓存，但会重新消耗一次 test 读取预算，故按任务书「已有预测则直接读取」处理。
11. **类别名/顺序**：TUEV 的原始标签是 `1..6`，按 `1=spsw, 2=gped, 3=pled, 4=eyem, 5=artf, 6=bckg`
    映射；SEED 为 `negative/neutral/positive`；HMC 为 `W/N1/N2/N3/R`；其余见各 `metrics.json`。
    没有遇到未知标签或字段缺失。
12. **ECE 是新增量**：报告与 `final_numbers.yaml` 原本没有 ECE，本轮统一用 top-label 15-bin
    定义计算；8 个有概率的数据集有值（TUSL 只有 decision score，仍为 `not_available`），
    不能与任何外部 ECE 数字横向比较。

## 5. 产物

| 文件 | 内容 |
|---|---|
| `runs/exp-metrics-full-20261126/<dataset>/predictions.jsonl` | 逐样本 `{trial_id, group, y_true, y_pred, score?, fold}`；`group` 即聚类单位 |
| `runs/exp-metrics-full-20261126/<dataset>/probabilities.npz` | 有概率的 8 个数据集：`prob(n×K)`、`y_true`、`y_pred`、`groups`、`classes` |
| `runs/exp-metrics-full-20261126/tusl/decision_scores.npz` | TUSL 的 SVC `decision_function`（只用于秩 AUC，不是概率） |
| `runs/exp-metrics-full-20261126/<dataset>/meta.json` | 生成时间、概率/decision score 是否保存、协议/来源/frozen 标记 |
| `runs/exp-metrics-full-20261126/<dataset>/metrics.json` | §2 全部字段 + 协议/来源/BA 差/是否在 .001 内 |
| `runs/exp-metrics-full-20261126/common.py` | 唯一的指标计算实现（含聚类 bootstrap、ECE） |
| `runs/exp-metrics-full-20261126/run_*.py` | TUAB/TUEV/SEED/TUSL/TDBrain/ADFTD 的重跑脚本 |
| `runs/exp-metrics-full-20261126/collect_frozen.py` | BCIC/Zyma/HMC 冻结预测的搬运与字段统一 |
| `runs/exp-metrics-full-20261126/build_metrics.py` | 九项 `metrics.json` 的统一生成 |
| `runs/exp-metrics-full-20261126/*_run.log` | 运行日志 |

## 6. 合规核对

- 本 session 的写操作**仅限** `runs/exp-metrics-full-20261126/` 与这份笔记；
  未修改 `paper/`、`metrics/`、`figures/`、`docs/` 中任何文件，未运行任何 paper/figure/metrics
  构建脚本。
- 观察到的非本 session 写入：`paper/paper1/build/`、`paper/paper1/zh/sections/` 的部分文件
  mtime 为 2026-11-26 10:58（外部进程，非本 session 命令）；`figures/` 下 `fig12-model-params.*`
  为 2026-11-25 22:20 的既有产物。`git status` 中这些目录的改动属于开工前基线，
  与本轮任务无关。
- 九个 BA 均与报告值一致（≤ .001），因此没有触发「停下报告差异」的验收分支；
  但 §4 列出的口径差异仍必须随表阅读，尤其是 §4.4/§4.5 的 TUEV/TUAB。
