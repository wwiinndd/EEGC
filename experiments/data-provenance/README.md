# data/ — 数据事实层

> 本文件是**导航**，不是规范。字段、断言与判定以
> [`docs/analagent/05-data-leakage.md`](../docs/analagent/05-data-leakage.md) §3 为准；
> 与 05 冲突时以 05 为准，并报告本文件的错误。

> **2026-11-17 更新**：九数据集 benchmark（TUAB/TUEV/BCIC/HMC/Zyma/TDBrain/ADFTD/TUSL/STEW）
> 的数据事实以 [`notes/dataset-cards-2026-11-14.md`](../notes/dataset-cards-2026-11-14.md) 与
> [`dataset_task_map.yaml`](dataset_task_map.yaml) 的 `benchmark_datasets` 索引为准；
> `registry.yaml` 仍是 r6 / UNVERIFIED，**登记 ≠ 可用**。§1 的“当前状态（2026-11-05）”是历史盘点，
> 新增数据集以 `data/inventory/` 与上述笔记为准。

## 0. 先读哪

| 你要做的事 | 读 |
|---|---|
| 登记数据集 / 查 registry 字段 | [05 §3](../docs/analagent/05-data-leakage.md) |
| 新增数据集（不改契约） | [15 §1.3](../docs/analagent/15-experiment-design.md)、[00 §3.3.4](../docs/analagent/00-scope.md) |
| 看数据怎么被读进来 | [17 §1](../docs/analagent/17-walkthrough.md) |
| 类别映射 | [`label_maps/`](../label_maps/) |

## 1. 当前状态（2026-11-05）

> **数据盘已重新分类**（2026-11-02）：从按数据集平铺改为按任务类别分目录。
> 实测目录、旧路径迁移与新数据集清单见 [`notes/data-layout-2026-11-02.md`](../notes/data-layout-2026-11-02.md)。
> 旧布局的盘点快照 [`inventory/inventory-2026-10-20.json`](inventory/inventory-2026-10-20.json) 保留作历史，**不再代表当前盘**。

- **registry 已做路径迁移**：[registry.yaml](registry.yaml)（`r6`，7520 条）的 `path` 已改到新类别目录：
  `Emotion/FACED`、`Epolepsy/TUSZ`、`Action/BNCI2014_002`、`Action/BNCI2014_004`。
  **内容、sha256、split、license、能力字段未变**；`registry_version` 仍 `r6`。
- **新数据集已登记到 inventory 层（2026-11-04）**：[`inventory-2026-11-04-new-datasets.json`](inventory/inventory-2026-11-04-new-datasets.json)
  记录了 DEAP / SEED / SEED-VII / SEED-VIG / TUAR / Workload_pBCI 的实测文件数、字节数、被试/记录线索与阻塞；
  **`registry.yaml` 仍是 r6**，未伪造 r7。逐记录映射、fingerprint、license、task_family/K 未全核实前不得进 `data_scope`。
- **待登记 / 待核实的数据集**（待 r7）：
  - `Emotion/DEAP`（22G；32 BDF；`metadata_csv/participant_ratings.csv`）
    - ⚠️ **2026-11-12 标签审计**：`data_preprocessed_python/*.dat` 的 valence/arousal 部分为 `9−x`；
      **只用 `.mat` 或 `participant_ratings.csv` 取标签**。见
      [`notes/deap-python-label-corruption-2026-11-12.md`](../notes/deap-python-label-corruption-2026-11-12.md)；
      `data/subsets/deap-*.json` 的标签因此失效（见 [`subsets/DEAP_LABELS_INVALID.md`](subsets/DEAP_LABELS_INVALID.md)）。
  - `Emotion/SEED dataset`（23G；45 个 `Preprocessed_EEG` `.mat`；15 被试 × 3 session）
  - `Emotion/SEED-VII`（289G；20 被试 / 64 `.cnt` / 62 导 / 7 类情绪）
  - `Alertness/Vigilance_SEED-VIG`（30G；`Raw_Data` 19 `.mat`；Readme 自报 23 实验）
  - `Artifact/TUAR`（1.1G；138 文件；3 个 montage 组）
  - `Mental load/Workload_pBCI`（2.9G；15 被试；245 文件）
  - **`Mental load/eeg-during-mental-arithmetic-tasks-1.0.0`（183.6 MB；36 被试 × 2 条件 × 19 EEG @500 Hz）**
    —— **Zyma et al. 2019（PhysioNet eegmat 1.0.0）**，即 Uni-NTFM/NeuroLM 所用的 “Workload” 数据集；
    EDF 21 信号 = 19 EEG + A2-A1 + ECG；task 62 s、rest 中位 182 s（sub-31 仅 80 s）；sha256 75/75 OK。
    已登记 `data/dataset_task_map.yaml`（`ds-zyma-workload`，2026-11-17 状态改为 `active`；
    协议见该文件的 `benchmark_protocol` 与 `benchmark_datasets` 索引）；
    核查与首次运行协议见 [`notes/zyma-workload-check-2026-11-13.md`](../notes/zyma-workload-check-2026-11-13.md)。
    ⚠️ 同目录 `nm000109-1.0.0_metadata_only/` 是 OpenNeuro BIDS 归档（只有 git-annex 指针，无 EDF 数据），**勿用**。
- 预留空目录：`Abnormal/`、`Listening/`、`Video/`（0 文件）。
- **登记 ≠ 可用**：`check_registry.py data/registry.yaml` = **UNVERIFIED（exit 1）**；`--main-analysis` = **FAIL**。原因仍是 `bids` / `import` / `channel_map` 未生成、FACED `license: UNVERIFIED`、TUSZ `min_trials_per_class=null`。
- 四个已登记数据集：FACED（123 人 / 32 导 / 9 类）、TUSZ v2.0.3（675 患者 / 2 类）、BNCI2014-002（14 人 / 15 导 / 2 类）、BNCI2014-004（9 人 / 3 导 / 2 类，仅前 3 session）。
- **DEAP 与 SEED 已重新到位**（都在 `Emotion/` 下）：DEAP 22G / 32 BDF + ratings；SEED 23G / 45 个预处理 `.mat`。`ds-deap` 仍处于撤回状态，SEED 尚未建 `ds-seed`；二者待 r7 重新登记。旧的「`SEED/` 实为 DEAP」历史见 [O-1 报告](../notes/O-1-data-inventory-2026-10-20.md) §2。
- 显式排除项：[registry.yaml.exclusions.json](registry.yaml.exclusions.json)（TUSZ 9 个 0 字节文件；BNCI2014-004 的 18 个 04E/05E session，共 2840 行）。
- **BIDS 试点已生成 1 条**（TUSZ `aaaaaaac/s001_2002/t000`）：`data/bids/`（gitignored）+ `data/imports/*.json`；其余 7355 条仍未导入。
- **冒烟子集 manifest**：[smoke-bnci2014-004-s3.json](subsets/smoke-bnci2014-004-s3.json)（3 被试 × 3 session × 全部 trial = 1,200 trial，600/类）。**2026-11-02 已把源路径改到 `Action/BNCI2014_004/`，sha256 与旧值一致**。
- **G-dev 子集**：[dev-bnci2014-004-s6.json](subsets/dev-bnci2014-004-s6.json)（6 被试 × 3 session = 2,440 trial，1,220/类）。
- **E-test 子集**：[eval-bnci2014-004-s3.json](subsets/eval-bnci2014-004-s3.json)（3 held-out 被试 × 3 session = 1,240 trial，620/类；同标签）。
- **T2 G-dev**：[dev-bnci2014-002-s10.json](subsets/dev-bnci2014-002-s10.json)（10 被试，1,600 trial；feet/right）。
- **T2 E-test**：[eval-bnci2014-002-s4.json](subsets/eval-bnci2014-002-s4.json)（4 held-out 被试，640 trial；feet/right）。
- **T2 全量参考**：[eval-bnci2014-002-s14.json](subsets/eval-bnci2014-002-s14.json)（14 被试，2,240 trial；不再直接当 E-test）。
- **task suite**：[experiments/task_suite.yaml](../experiments/task_suite.yaml)（T1 BNCI004 6/3；T2 BNCI002 10/4）。
- **数据使用规划**：[notes/data-use-plan-2026-11-05.md](../notes/data-use-plan-2026-11-05.md)、[dataset_task_map.yaml](dataset_task_map.yaml)。
- **通道顺序审计**：[notes/data-info-audit-2026-11-06.md](../notes/data-info-audit-2026-11-06.md)：`/home/argonaut/DataDisk/DataInfo.txt` 给出 BNCI2014-002 的 15 导名称（curated；MOABB 默认 EEG1..15）；BNCI2014-004 的 DataInfo 行与数据冲突（以实测为准）。
- `derivatives/` 尚未生成；导入与派生流程见 05 §10 / §13。
- [`registry.example.yaml`](registry.example.yaml) 保留为字段形状示例，**不是 registry**。

## 2. 校验（只读）

```bash
# 真实 registry：结构检查（预期 UNVERIFIED / exit 1；登记 ≠ 可用）
uv run python tools/check_registry.py data/registry.yaml

# 主分析门（预期 FAIL / exit 1；四个数据集都还缺入口产物）
uv run python tools/check_registry.py data/registry.yaml --main-analysis \
  --observed-min-trials '{"ds-bnci2014-002": 80, "ds-bnci2014-004": 60}' \
  --observed-n-subjects '{"ds-faced":123,"ds-tusz":675,"ds-bnci2014-002":14,"ds-bnci2014-004":9}'

# 示例 registry（字段形状演示；预期 UNVERIFIED / FAIL）
uv run python tools/check_registry.py data/registry.example.yaml

# 校验器自测：预期 24/24 PASS / exit 0
uv run python tools/check_registry.py --self-test

# 单元测试
uv run pytest tests/test_check_registry.py -q

# 重跑盘点与生成（只读；--hash 约 12 分钟）
python3 tools/inventory_datasets.py \
  --data-root /home/argonaut/DataDisk \
  --out data/inventory/inventory-2026-10-20.json --hash
python3 tools/build_registry.py \
  --inventory data/inventory/inventory-2026-10-20.json \
  --out data/registry.yaml --version r6 --imports-dir data/imports
```

## 3. 本目录放什么 / 不放什么

| 放 | 不放 |
|---|---|
| `registry.yaml`：逐被试、逐记录的数据事实 | 规范正文（在 [`docs/analagent/05`](../docs/analagent/05-data-leakage.md)） |
| `inventory/`：只读盘点产物（逐文件事实；可复跑） | 数据本体大文件（位置以 registry 的 `path` 为准） |
| `registry.yaml.exclusions.json`：显式排除项（禁止静默丢弃） | 规范正文 / 分析文档 |
| `imports/*.json`：每次 BIDS 导入的 bids/import/channel_map 证据 | BIDS 数据本体（`data/bids/`，gitignored） |
| `subsets/*.json`：可复现子集 manifest（行号 + 源 hash） | 子集数据本体（按 manifest 取行，不复制） |
| `bids/`：导入生成的 BIDS 投影 | 数据本体大文件（位置以 registry 的 `path` 为准；受许可限制的数据不随仓库分发） |
| `derivatives/`：run 前生成的发布派生层 | 周报 / 分析文档（在 `261008/` 等周文件夹） |
| `README.md`：本导航 | 资产（独立冻结域 `armory/`） |
