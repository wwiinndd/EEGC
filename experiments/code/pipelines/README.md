# pipelines — 固定流水线与臂 F 参考实现

## `select_plan_all.py` / `run_f_plan_all.py`（2026-11-05，全折数值闭环）

- `select_plan_all.py`：遍历 `splits.json` 的所有 outer folds，生成
  `selection_report.fold-N.json`。
- `run_f_plan_all.py`：要求每个 fold 已有 `decode_plan.fold-N.json`，逐折执行并汇总
  `predictions.jsonl` / `metrics.json`。
- `tools/make_decode_plan.py`：**测试辅助**，按 rank 机械投影生成合法 plan；
  **不是 agent 选择器**，主实验不应拿它替 agent 做选择。

```bash
.venv-analysis/bin/python pipelines/select_plan_all.py \
  --manifest data/subsets/smoke-bnci2014-004-s3.json \
  --split runs/exp004-basic-f-ref-20261103-043244/pipeline/splits.json \
  --out-dir /tmp/fselect

for f in 1 2 3; do
  .venv/bin/python tools/make_decode_plan.py \
    --selection-report /tmp/fselect/selection_report.fold-$f.json \
    --out /tmp/fplans/decode_plan.fold-$f.json --rank 1
done

.venv-analysis/bin/python pipelines/run_f_plan_all.py \
  --manifest data/subsets/smoke-bnci2014-004-s3.json \
  --split runs/exp004-basic-f-ref-20261103-043244/pipeline/splits.json \
  --selection-dir /tmp/fselect --plans-dir /tmp/fplans --out /tmp/farm
```

S1 实测（rank-1 测试投影，不是 agent 选择）：3 folds / 1,200 predictions / BA **0.5708** /
coverage **1.0**；逐折 BA 0.6125 / 0.5350 / 0.5650，与 F-ref 一致。

## `run_f_plan.py`（2026-11-04，F 执行器）

读取 agent 写好的 `decode_plan/v1`，校验：

- `selection_mode=precomputed_report`、`selection_tool_calls=0`；
- `selection_report_sha256` 与文件一致；
- `chosen_rank` 对应 report 中的候选；
- `steps` 与该候选逐字一致；
- `candidate_space.hash` 与 `primitives.manifest.yaml` 一致；
- `split_manifest_hash` 一致。

然后只在训练被试上 fit，在测试被试上预测，写 `predictions.jsonl` + `metrics.json`。

```bash
.venv-analysis/bin/python pipelines/run_f_plan.py \
  --manifest data/subsets/smoke-bnci2014-004-s3.json \
  --split runs/exp004-basic-f-ref-20261103-043244/pipeline/splits.json \
  --selection-report /tmp/selection.fold1.json \
  --decode-plan /tmp/decode_plan.fold1.json \
  --out /tmp/fplan.out
```

S1 fold 1 实测：`plan=p05`，BA=0.6125，coverage=1.0，与 F-ref fold 1 一致。

## `ge_stage.py`（2026-11-05，G/E 阶段脚手架）

读 `task_suite.yaml`，按 phase 选任务，生成 `splits.json` 与 `stage.json`：

```bash
# G-dev
.venv-analysis/bin/python pipelines/ge_stage.py \
  --task-suite experiments/task_suite.yaml \
  --task dev-bnci004 --phase g-dev --out runs/<id>/stages/g-dev

# E-test（需要冻结资产；没有则 evaluation_allowed=false）
.venv-analysis/bin/python pipelines/ge_stage.py \
  --task-suite experiments/task_suite.yaml \
  --task eval-bnci004 --phase e-test --out runs/<id>/stages/e-test \
  --assets-manifest runs/<id>/assets/asset_bundle.yaml
```

校验：task role vs phase、subset/dataset、label_space、E-test 与 G-dev 被试不重叠。
E-test 没有冻结资产时 `blocked_reason=assets_not_frozen`，`evaluation_allowed=false`。
不做 AB-R 生成、R/L 或评测。

## `select_plan.py`（2026-11-04，F selection A）

臂 F 的 **A 方案**：对一个 outer fold，只在训练被试的 inner LOSO 上评估 18 个封闭 plan，
写 `selection_report/v1`。**不读测试折、不选 plan、不执行测试**；agent 读报告后写
`decode_plan/v1`。

```bash
.venv-analysis/bin/python pipelines/select_plan.py \
  --manifest data/subsets/smoke-bnci2014-004-s3.json \
  --split runs/exp004-basic-f-ref-20261103-043244/pipeline/splits.json \
  --outer-fold 1 \
  --out /tmp/selection.fold1.json
```

输出：

- `selection_report/v1`：18 个 plan 的 inner scores、mean BA、coverage、failures、rank；
- `candidate_space.hash` 与 `pipelines/primitives.manifest.yaml` 的 hash 一致；
- 不含 `test_subjects`，`test_used=false`。

契约：

- `schemas/selection_report.schema.json`
- `schemas/decode_plan.schema.json`
- `pipelines/primitives.manifest.yaml`（P 的冻结清单 + provenance + 独立性声明）

**B 方案（agent 调 selection 工具）** 仅作 `F-tool` 条件，不在本脚本中实现；主比较不走 B。

## \`arm_f_ref.py\`（2026-10-29）

S1 最小可运行冒烟：**臂 F 的确定性参考实现（F-ref）**，不是 agent 选 plan 的完整臂 F。

- 数据：\`data/subsets/smoke-bnci2014-004-s3.json\`（3 被试 / 1,200 trial / 3 通道 / 2 类）
- 外层：3 折 LOSO；内层：2 折（训练被试之间）
- 候选：3 band × 3 feature family × 2 classifier = 18 个封闭 plan
- 输出：\`splits.json\` / \`predictions.jsonl\` / \`metrics.json\` / \`report.json\` / \`meta.json\` / \`transcript.jsonl\`

### 环境

分析域独立于根 \`.venv\`：

\`\`\`bash
uv venv .venv-analysis --python 3.14
uv pip install --python .venv-analysis/bin/python 'numpy>=2.5' 'scipy>=1.18' 'scikit-learn>=1.9'
\`\`\`

### 运行

\`\`\`bash
.venv-analysis/bin/python pipelines/arm_f_ref.py --out runs/s1-f-ref-20261029
make verify-min RUN=runs/s1-f-ref-20261029
\`\`\`

或：

\`\`\`bash
make smoke-s1          # 自动生成带时间戳的新 run
\`\`\`

### 2026-10-29 首跑

| 项 | 值 |
|---|---|
| run | \`runs/s1-f-ref-20261029\` |
| n_trials | 1,200（每折 400；600/类） |
| balanced_accuracy（pooled） | **0.5708** |
| balanced_accuracy（被试均值） | **0.5708** |
| macro_f1 | 0.5686 |
| coverage | 1.0000 |
| fits / failures | 111 / **0** |
| wall clock | 4.56 s |
| gate | \`make verify-min\` **PASS** |

逐折 outer BA：sub-01 **0.6125** / sub-02 **0.5350** / sub-03 **0.5650**。
3 被试 < 20：**只报 directional，不做显著性主张**。

### 解释与边界

- 这是 **F-ref**：编排器用 inner-CV 网格选 plan；真正的臂 F 由 agent 在库内选 plan（后续）。
- 轨迹是 \`python_reference\` 最小事件，**没有 dsh session**，不是完整契约 trace。
- 跨被试 LOSO 在 3 通道 BNCI004 上偏弱；同被试内诊断（CSP+LDA，5 折）为
  sub-01 0.735 / sub-02 0.578 / sub-03 0.505，说明流水线能学到被试内结构，
  跨被试泛化是另一回事。冒烟只证明“链路通”，不证明“方法强”。
- 指标 \`balanced_accuracy\` 用 pooled 口径以匹配门禁；被试均值同值（每被试 400 trial、类别平衡）。

### 文件职责

| 文件 | 作用 |
|---|---|
| \`primitives.py\` | bandpass / bandpower / covariance / CSP / LDA / logreg |
| \`arm_f_ref.py\` | S1 加载、LOSO、inner-CV 选 plan、落盘、指标 |
| \`../runs/\` | 每次 run 的产物（splits/predictions/report/meta） |

### 不做什么

- 不写新特征/新数值逻辑；
- 不在测试折上 fit；
- 不把 F-ref 当作臂 F 的结论；
- 不把 3 被试冒烟写进主结果。
