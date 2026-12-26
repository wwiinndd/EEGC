# tools/ · 实验工具

## `cutoff_probe.py` — 知识截止探针

确定某端点的**参数化知识边界**，用于 Old/New 数据切分。
依据 [`../docs/analagent/13-cutoff-probe.md`](../docs/analagent/13-cutoff-probe.md) 与 [`../docs/analagent/05-data-leakage.md`](../docs/analagent/05-data-leakage.md) §2.5.5。

**只用标准库**（`urllib`），无需 pip 安装。

### 三步用法

```bash
# 0) 出题
python3 cutoff_probe.py init-items --out items.jsonl

# 1) 跑（凭证走环境变量，本工具不存）
export PROBE_KEY='sk-...'
python3 cutoff_probe.py run --items items.jsonl \
    --endpoint https://api.deepseek.com/v1/chat/completions \
    --model deepseek-v4-flash \
    --reasoning both --reps 3 --out responses.jsonl

# 2) 判分表（人工填末两列）
python3 cutoff_probe.py score-sheet --responses responses.jsonl --out verdicts.csv
#    然后汇总
python3 cutoff_probe.py report --responses responses.jsonl --verdicts verdicts.csv
```

### 三个设计决策（为什么这不是一个普通脚本）

**① 推理模式是自变量，不是噪声。**
`--reasoning both` 对同一批题跑 `off` 与 `high` 两遍，量化"推理是否改变答案"。
报告 `[4]` 给出两模式答案一致率并列出被改变的题——**这些题不能只按一种模式判读**。

**② 一次回答分两个维度判分。**
`verdict`（对不对）+ `mode`（怎么得到的：`recall` / `derived` / `guess` / `refuse`）。
**只有 `(correct, recall)` 才算"知道"的强证据**——"蒙对/推对"不算参数化知识。

**③ 不丢样本。**
调用失败、解析失败、限流都写成**显式错误行**并计入失败率（`[1]`），绝不静默跳过（对齐 `INV-015`）。

### 2026-10-16 四项改动

| # | 改动 | 为什么 |
|---|---|---|
| 1 | **`--user-id-mode per-rep`（新默认）** | DeepSeek 的 KV 缓存按前缀生效；不给每次重复不同 `user_id`，"重复一致率"量的可能是缓存。官方文档明确 `user_id` 用于 KVCache Isolation |
| 2 | **默认推理强度 `high` → `low`** | `--reasoning both` 现在是 `none` + `low`。本任务不复杂（单次事实问答），`high` 的 14k 字符推理属过度 |
| 3 | **自动判分 `auto_verdict` / `auto_reason`** | regex 规则预填 `verdict`，人工只需复核。**`report --auto` 才采信机器判分**，不牺牲可核性 |
| 4 | **缓存命中统计（报告 `[4bis]`）** | 直接回答"缓存是否影响实验" |

### ⚠️ 自动判分的边界（务必知道）

机器只能判**字符串模式**：拒答（可靠）· 概念命中（较可靠）· 数字命中（可靠）。
**它判断不了 `mode`**（`recall` vs `derived` vs `guess`）——那必须读推理链，**仍需人工**。

因此 CSV 里 `auto_*` 与人工 `verdict` **并列**：机器预填，人来定稿。
`--auto` 只是让你能在复核前先看一眼汇总，**不是替代复核**。

### 三个坑（脚本已内置提醒）

| 坑 | 说明 |
|---|---|
| **`rep` 类型** | `responses.jsonl` 里 `rep` 是 int，CSV 读回是 str——键不对齐会让**所有判决落进"未判"**。脚本已归一化。**这个 bug 在开发时实测踩到过。** |
| **端点绑定** | 结论只能绑定到**实际端点**。同模型 id 在不同端点可能返回不同权重；换端点重跑 = 另一个实验，**不得合并**。 |
| **缓存字段位置** | 实测：`prompt_cache_hit_tokens` 在 `usage` **顶层**，不在 `usage.prompt_tokens_details` 里（那里只有 `cached_tokens`）。脚本已兼容两种形状。 |

### 输出文件

| 文件 | 内容 |
|---|---|
| `items.jsonl` | 题面 + `first_public_availability` + `key`（判分依据） |
| `responses.jsonl` | 逐次请求的**原始回答与推理全文** + 启发式预标注 + 用量 / 延迟 |
| `verdicts.csv` | 人工判分的两列（`verdict` / `mode`） |

### 已验证路径（开发时实测）

| 路径 | 结果 |
|---|---|
| `init-items` | ✅ 9 题写出 |
| `run`（含 `--reasoning both`） | ✅ 18 请求 = 9 题 × 2 模式 |
| `run` 遇连接失败 | ✅ 记为显式 `error`，不中断 |
| `score-sheet` → `report` | ✅ 全指标正常 |
| **推理改变答案的检测** | ✅ 假端点模拟后正确抓出被改变的题 |

---

## `check_token_gates.py` — token 三道闸检查（A1 / A2 / A3）

按 [`../docs/analagent/15a-protocol-spec.md`](../docs/analagent/15a-protocol-spec.md) §5 / §7 实现：
输入**一组 run 目录**（三臂 = 三个），输出**逐条 PASS / FAIL / N/A** 与退出码。

```bash
uv run python tools/check_token_gates.py \
    --run-dir runs/<R> --run-dir runs/<F> --run-dir runs/<L> \
    [--registry data/registry.yaml] [--json] [--strict]

# 或按批次目录收集（读每个子目录的 meta.arm.id）
uv run python tools/check_token_gates.py --batch-dir runs/batch-001
```

### 判什么

| 断言 | 内容 | 典型失败码 |
|---|---|---|
| `P1`–`P4` | 前置：同一 tokenizer / 同一模板版本且共同块逐字相同 / `signals_in_prompt_allowed=false` / 预算已预注册 | `tokenizer_mismatch` `template_mismatch` `raw_signals_in_prompt` `budget_missing` |
| **`A1`** | 三臂 `visible_entry_ids` 规范化后哈希相同；每份 ledger 的共同层派生集合必须等于它 | `common_supply_mismatch` `supply_ledger_mismatch` |
| **`A1.content`** | **内容级配对**：同一 `common:<id>` 源的 `block_sha256` 跨臂逐块相同、同臂内不得两种哈希、`common:` 源必须已声明（堵"同 id、同 token 数、改一个字节"） | `common_supply_content_mismatch` `common_block_hash_missing` `common_block_hash_inconsistent` `undeclared_common_block` |
| **`A2`** | `measured_prompt_tokens ≤ token_budget`（且 declared 必须等于 meter）、单次调用上限、run 总上限 | `budget_prompt_exceeded` `budget_per_call_exceeded` `budget_total_exceeded` |
| **`A3.a`** | 仅在**共享同一 `call_class`** 的两臂间求值：`|ΔP − ΔX| ≤ τ_A3`；调用数不等记 **N/A**（不是 PASS） | `a3_inexplicable_delta` `tolerance_above_cap` |
| **`A3′.1`** | prompt manifest 闭合：`|meter − Σ blocks| ≤ τ_closure` | `manifest_not_closed` |
| **`A3′.2`** | ledger ↔ manifest 双向（虚报 / 隐藏都抓） | `manifest_source_unresolved` `declared_but_never_injected` |
| **`A3′.3`** | 未注入 ref 必须声明且不可达（2026-10-17 t14 重写）：**读白名单**（`tool_read` 只许 `roles/`、`artifacts/`、`review_view/`；path/hash 必须绑定；token ≥ `bytes/8`）+ 整文件哈希 + **32-gram 内容兜底**（两侧规范化、覆盖率 ≥10%；**不抗同义改写/base64**）+ **输入完整性**（ref↔ledger 双向对账、`ref.path` 必须可解析、`roles/` 必须存在、臂来源↔`content_class`） | `noninjected_ref_reachable` |
| **`A3′.4`** | 非 LLM 决策臂（R/F）的 `decision` 调用必须为 0；`llm_direct` 必须 >0（双向防塌缩）。⚠️ **判的是申报的 `call_class`**，把 per-trial 调用申报成 `planning` 即可绕过 | `arm_collapsed_into_llm` |
| **`A3′.5`** | **判定重放**（臂 R/F；t14 起含 R 的 `rules_replay/v1`）：`replay.json` 必须存在、来源三键一致、`replay_sha256` 自洽、`trials[]` 与 `predictions.jsonl` 逐 trial 相同。**完全不看 `call_class`** | `replay_missing` `replay_provenance_mismatch` `replay_self_inconsistent` `replay_mismatch` |
| **`P2.repr`** | 共享调用类上 `representation` 块的多重集必须跨臂相同（**空也算取值**；t14 补） | `representation_asymmetry` |
| **`A4.3`** | 示范来源 + **数据行级绑定**（`source_trial_id` ∈ `groups.picked`、`features_digest == splits.input_digest`、行数 == Σlen(picked)；t14 补） | `demo_leak` `demo_row_content_mismatch` |
| `A4` | few-shot：`three_arm_main ⇒ n_shot=0`；臂 L 恒零样本；示范只来自训练折且可重放；示范不得进臂 R | `fewshot_in_three_arm` `arm_L_not_zero_shot` `demo_leak` `demo_sampling_unreproducible` |
| `A5` | `predictions` 永不为 prompt：视图 schema 白名单 / 角色 cwd / transcript `tool_call.args` / **`prompt_manifest.blocks[].source`（t14 补）** / `tool_read` 审计 / 附件计量 + 指针可解析 | `predictions_reachable` |
| `A6` | 摘要计数与**抽样可重算**（`sample_sha256` 重放不一致即失败） | `summary_mismatch` `summary_missing` |

### `INV-034`（提案）自检：断言注册表

本工具的断言集登记在 [`assertion_registry.json`](assertion_registry.json)（每条断言：`kind` / `codes` / `paired_with`）。
`kind=declaration` 的断言**必须**配对一条 `content` 或 `unreachability` 断言——否则守的只是"申报自洽"。

```bash
uv run python tools/check_token_gates.py --check-assertion-registry   # 0 = 合规；1 = 违规
```

**正常检查前会自动跑这一步**：注册表不合规 ⇒ 退出 2、**不判 PASS**（"不可验证"不得当作"通过"）。
反例由 `test_inv034_violating_registry_detected` 注入（把 `A1` 的配对清空 → 必须报错）。

**复核三态（15a §5.7.7）**：`ownership.status ∈ {pending_independent_review, reviewed, reviewed_with_known_gap}`。
`reviewed` **不得**带 `known_gaps`（否则就是声称全面满足）；`reviewed_with_known_gap` **必须**带 `known_gaps`，
且每次运行都会把未闭合项打进输出——**结构合规 ≠ 每格都闭合**。当前：`reviewed_with_known_gap by captain (2026-10-17)`，
未闭合 `TODO-15a-10`（臂 R 无重放）/ `TODO-15a-8`（重放与块哈希的产地）/ `TODO-15a-9`（责任分离不可机检）。

**责任分离（15a §5.7.7）**：注册表带 `ownership{kind_owner, kind_reviewed_by, rule}`。
`kind` 标注与断言实现应由**不同责任方**产出（或由他人在 review 时复核 kind）——否则配对表退化为自证。
`kind_reviewed_by` 为空时，`--check-assertion-registry` **恒打印 NOTE"配对表尚属自证状态"**：
PASS 可以给，但**不得**声称"内容级已闭合"。这条是**流程控制，不可机械验证**，工具只负责记录与显示。

### 退出码

| 码 | 含义 |
|---|---|
| `0` | 全部 PASS（`N/A` 附 reason 不阻断；`--strict` 下 NA 也算失败） |
| `1` | 任一 FAIL |
| `2` | 输入不合法（缺 `meta.json`/`transcript.jsonl`、scope 冲突、三臂不齐）**或契约未登记**（`knowledge_supply/v1`） |

### ⚠️ 两个必须知道的边界

1. **登记状态**：`knowledge_supply/v2`、`call_class`、`prompt_manifest`、`meta.condition.*` 四键、
   `budget.{max_llm_tokens_total,max_prompt_tokens_per_call,review_prompt_cap}` 目前是**提案**（15a F7 / 任务 t11）。
   在 `03`/`02` 登记前，本工具的 PASS **只代表实现自检通过，不构成合规判定**；
   对仍停在 `knowledge_supply` **v1** 的 run，本工具**一律退出码 2、禁判 PASS**（15a §9 迁移规则）——**不要**为凑 PASS 把 v1 当 v2。
2. **本工具不拼任何 prompt**：它只读文件做校验。仓库里唯一把 `predictions.jsonl` 读进内存的地方是 `A6` 的**重算**，
   该数据**不进任何角色上下文**；编排器在拼 reviewer prompt 前必须调用
   `assert_view_has_no_predictions(view)`（15a §12-R8）。

### 已验证路径（开发时实测）

| 路径 | 结果 |
|---|---|
| 合法三臂（`n_shot=0`，供给对齐、容差合规、预算内） | ✅ 全 PASS，退出 0；`A3` 在 `plan_selection` 上 `ΔP=ΔX=±120`、残差 0 |
| 供给不对齐（某臂多一条 `visible_entry_ids`） | ✅ `A1` FAIL + `A1.ledger` FAIL，退出 1 |
| 超预算 / 单次超限 / 总超限 | ✅ 三个不同失败码各自命中 |
| **差额无法解释**（注入 1020，ledger 只声明 120） | ✅ `A3.a` FAIL（残差 900）；同时 `A3′.1` 与 `A2.1` 仍 PASS——说明是 A3 抓的 |
| 容差滥用（`a3_tokens=5000` / `closure_tokens=500`） | ✅ `tolerance_above_cap`，退出 1 |
| 隐藏供给三种变体（整文件复制 / 粘进新文件 / **粘进已申报 `tool_read` 文件**） | ✅ 均由 `A3′.3` 三层判定抓住 |
| 臂 F 出现 `decision` 调用 / 臂 L 无 `decision` 调用 | ✅ `arm_collapsed_into_llm`（双向） |
| `predictions` 进视图 / 进角色 cwd / 被 `tool_call` 读 | ✅ `predictions_reachable` |
| 抽样被篡改（`sample_sha256` / counts） | ✅ `summary_mismatch` |
| **同 id 集合、同 token 数、共同块改一个字节** | ✅ `A1`/`P2`/`A3` 全 PASS，**只有 `A1.content` FAIL**（`common_supply_content_mismatch`），退出 1 |
| 删掉某块的 `block_sha256` | ✅ `SCHEMA.calls`（`llm_call_schema_violation`）+ `A1.content`（`common_block_hash_missing`）同时报 |
| 断言注册表被改坏（申报型断言无内容配对） | ✅ `--check-assertion-registry` 退出 1；正常检查直接退出 2 |
| **把 per-trial LLM 调用申报成 `planning`**（E5） | ✅ `A3′.4` 仍 PASS（申报闸的固有弱点）；**`A3′.5` FAIL**（`replay_mismatch`）——判定来源由重放绑定 |
| 重放与落盘 predictions 不一致 / 缺 `replay.json` / 来源键不符 | ✅ `replay_mismatch` / `replay_missing` / `replay_provenance_mismatch` |
| `knowledge_supply/v1` | ✅ 降级：`not_registered`，退出 2 |


---

## `metrics_ops.py` — 三层指标算子（结果 / 行为 / 成本）

依据 [`../docs/analagent/12a-metrics-impl-spec.md`](../docs/analagent/12a-metrics-impl-spec.md)（可执行规格）
与 [`../docs/analagent/12-metrics.md`](../docs/analagent/12-metrics.md)（公式唯一定义处）。
**只用标准库**（不依赖 numpy/scipy/sklearn；`tests/test_metrics_ops.py::test_no_science_imports` 断言这一点）。

### 它能算什么

| 层 | 指标 |
|---|---|
| 结果层 | `balanced_accuracy`（ITT 主口径 + `decided` 诊断）、`cohen_kappa`、`macro_f1`（禁 micro 代替）、`auc` / `auc_macro`（秩和 + tie 半分）、`auprc` / `auprc_macro`（step-AP；**chance = π，不是 0.5**）、`accuracy`、`majority_baseline`、`per_class_recall` |
| 行为层（单 run） | `coverage`（失败 ≠ 弃权）、`undecided_*`、`ece_equal_width` / `ece_equal_count`（空箱不除零；`decided<200` 不可报）、`brier_score`、`overconfidence_gap`、`confidence_auroc`、`confidently_wrong_rate`（两个分母两个名字） |
| 行为层（跨 run，`analysis.json`） | `prediction_flip_rate`（成对定义）、`B0_band`（95% **预测区间**，不是 SEM）、`dissent_rate`、`severity_drift` |
| 成本层 | `tokens_per_run`（失败调用也计入）、`prompt_tokens_by_role`（五角色求和等式）、`tokens_per_correct_trial`（**跨 run**；零正确 → null + 排名末位） |
| 统计 | 组键聚类 bootstrap（整组抽）、组内置换（E≤T 时精确枚举）、配对 bootstrap / 符号翻转、Holm / BH、`cohen_d_paired` / `rank_biserial` |
| MDE | `mde_table`（σ_d/ρ/FWER/主张等级）、`mde_paired`、`mde_vs_chance`（见下） |

### 用法

```bash
# 单 run 指标（CI 与置换次数按需；计入结果的 run 用 ≥10000）
python3 tools/metrics_ops.py --predictions runs/<id>/predictions.jsonl --K 2 \
    --seed 20261016 --bootstrap 10000 --permutations 10000 --out /tmp/metrics.json

# 成本层（可选）：--calls 传入 [{role,prompt_tokens,completion_tokens,failed}]
# 跨 run（可选）：--repeat-predictions 额外 run 的 predictions.jsonl；--review 评审轮次 JSON
```

### 三条必须知道的纪律

1. **聚类单位是组键**（`group_key`，由 `splits.json` 的 `split_unit` 派生）。整组抽、重复组重复计入；
   逐 trial 重抽会把 CI 算窄约 **2.5 倍**（`test_counterexample_trial_level_bootstrap_ci_is_too_narrow` 专抓此错）。
2. **一切随机性由 `--seed` 派生**（sha256→uint32，每（用途, 指标）一条流）；同一 seed 完全可复现，
   新增一个指标不会改变其它指标已有的 CI。
3. **跨 run 指标不写单 run 产物**（`03 §5.1bis`）：`prediction_flip_rate` / `B0_*` / `dissent_rate` /
   `severity_drift` / `tokens_per_correct_trial` 归 `experiments/<exp>/analysis/analysis.json`；
   CLI 把它们放在输出 JSON 的 `analysis_only` 段并显式标注。

## `mde_table.py` — MDE 表生成器（输入被试数与 K）

```bash
python3 tools/mde_table.py --subjects 9,15,123 --K 2            # 设计期（σ_d=20pp 保守）
python3 tools/mde_table.py --subjects 10:200:10 --K 3           # 数据增长
python3 tools/mde_table.py --subjects 20,40 --K 2 \
    --sigma-d 9.5 --sigma-source pilot_measured                 # 有 pilot 实测后
```

**必须记住**：MDE **不是客观量**，它随 σ_d 线性变化（σ_d=8pp 与 20pp 差 2.5 倍）。因此表头强制打印
`σ_d / σ_BA / ρ / sigma_source`；引用 MDE 时三项缺一不可。**被试数 < 20 时不得做三臂显著性主张**
（只能报效应量 + CI + 明确「功效不足」）。

### 已验证路径（开发时实测）

| 路径 | 结果 |
|---|---|
| `uv run pytest` | ✅ **245 passed**（2026-10-29，数据盘经稳定 symlink 挂载；未挂载时相关 source 检查会 skip） |
| 组键误用回退实验 | ✅ 把 bootstrap 改成逐 trial 重抽后，`test_f16_*` 与 `test_counterexample_*` **立即变红**；还原后通过 |
| σ_d=20pp 的 MDE 表 | ✅ 逐行复现 `15 §6.4`：G=9 → 18.68pp、G=15 → 14.47pp、G=123 → 5.05pp |
| `auprc` 随机水平 | ✅ 二类不平衡数据上 `chance_level = π = 0.2`（不是 0.5） |
| 三种 few-shot 边界 | ✅ 单 trial 类除零 / CI 退化（G=1、G<5、零方差）/ macro 少数类主导（LOO Δ）各有显式测试 |

## `inventory_datasets.py` / `build_registry.py` — 数据盘盘点与 registry 生成（O-1，2026-10-20；2026-11-02 适配新分类）

**只读盘点 → 事实 JSON → 05 §3 形状的 registry**。两个脚本都不碰数据本体，也不写数据目录。

> **2026-11-02**：数据盘改为按 `Action / Alertness / Artifact / Emotion / Epolepsy / Mental load`
> 分类；本工具已适配旧 4 个数据集的路径。**新增 SEED-VII / SEED-VIG / TUAR / Workload_pBCI
> 尚未实现 inventory 解析器**，需在 r7 前补上（见 [`notes/data-layout-2026-11-02.md`](../notes/data-layout-2026-11-02.md)）。

```bash
# 1) 盘点（--hash 逐文件 sha256；本机 120 GB 约 12 分钟）
python3 tools/inventory_datasets.py \
  --data-root /home/argonaut/DataDisk \
  --out data/inventory/inventory-2026-10-20.json --hash

# 2) 生成 registry（没有 sha256 的清单会被拒绝）
python3 tools/build_registry.py \
  --inventory data/inventory/inventory-2026-10-20.json \
  --out data/registry.yaml --version r6 --imports-dir data/imports
```

**三个设计决策（为什么不是一个"`ls` 一下就完事"的脚本）**

1. **EDF/BDF 头按实测排布解析**：本盘文件的 16 字节 label 块是连续存放的（字段块排布），
   与"每信号 256 字节块"不同。工具先试字段块、失败再试信号块，两者都不合法即**显式失败**。
2. **失败必须可见**：0 字节文件 / 头解析失败 / 清单缺 sha256 都进 `failures` 或直接拒绝生成；
   **禁止静默跳过**（INV-015）。本机实测抓到 TUSZ 9 个 0 字节文件。
3. **登记决策与机械转换分离**：许可、K、`min_trials_per_class`、排除规则集中在
   `build_registry.py` 的 `CURATED` 表；清单只提供事实。改决策改表，重跑即可。

**已验证路径（2026-10-20 实测）**

| 路径 | 结果 |
|---|---|
| 全盘盘点 | ✅ 4 个已登记数据集 / 7520 条记录；DEAP 副本已弃用、等待重新下载（r5 撤回；r6 加入 1 条 BIDS 试点） |
| TUSZ 大小一致性 | ✅ 7356 个可读 EDF 的「头声明大小 = 实际大小」，**0 mismatch**（`data/inventory/tusz_size_check.json`） |
| registry 结构检查 | ✅ `check_registry.py data/registry.yaml` = UNVERIFIED（exit 1，errors=0）；**登记 ≠ 可用** |
| 主分析门 | ✅ 预期 FAIL（缺 `bids/import/channel_map` 等；见 `notes/O-1-data-inventory-2026-10-20.md`） |

## `check_tool_mode.py` — 工具呈现模式审计（native / PTC，2026-10-21）

**为什么需要**：PTC（`run_code`）把 N 次工具调用包进 1 个程序。会话日志里有 `tool/ptc-dispatch*` 子事件，但 `dsh headless --json` **只投影外层** `tool/call` / `tool/result`；因此从 `--json` 重建的 `transcript.jsonl` 会丢失全部内层调用，过程层指标失真。规则见 [`04 §3.1.2`](../docs/analagent/04-orchestration.md)、[`03 §4`](../docs/analagent/03-trace.md)、[`07 §3.4`](../docs/analagent/07-sandbox.md)。

```bash
# 审计一个 run（目录或 session 日志；支持 .jsonl / .jsonl.zstd）
python3 tools/check_tool_mode.py runs/<run_id>/
python3 tools/check_tool_mode.py --json path/to/session.v4.jsonl.zstd
```

判据：出现 `tool/ptc-dispatch` / `tool/ptc-dispatch-start` 或名为 `run_code` 的 `tool/call` ⇒ **FAIL（exit 1）**；输入错误 exit 2。

**结论**：实验 run 必须 native；PTC 只用于不产生 run 记录的建设/运维会话。若将来要把 PTC 作为实验条件，先走 L3（`tool_mode` / `program_call_id` / 子事件读取）。

**已验证（2026-10-21）**：

| 路径 | 结果 |
|---|---|
| 本机 PTC 会话日志 | ✅ 正确判 FAIL（`ptc_dispatch>0`, `run_code>0`） |
| 合成 native 会话 | ✅ PASS |
| `pytest tests/test_check_tool_mode.py -q` | ✅ 5 passed |

## `make_subset.py` — 可复现子集 manifest（2026-10-23）

从已登记的 epoch 数据集生成**行号 manifest**，不复制数据；分析域按 `row_start..row_end`
从原 `X.npy` 取数。选择规则与开销见 [`notes/smoke-test-plan-2026-10-23.md`](../notes/smoke-test-plan-2026-10-23.md)。

```bash
python3 tools/make_subset.py \
  --inventory data/inventory/inventory-2026-10-20.json \
  --dataset-id ds-bnci2014-004 \
  --subjects sub-01,sub-02,sub-03 \
  --out data/subsets/smoke-bnci2014-004-s3.json
```

当前支持 `ds-bnci2014-004`（首个冒烟数据集）；manifest 记录源 X/labels/meta 的 sha256、
每被试每 session 的行号范围、逐类计数、float32/float64 体积。**测试集不抽样**；
抽样单位是被试（`INV-030`），split 须 run 前冻结（`INV-031`）。

已验证（2026-10-23）：

| 路径 | 结果 |
|---|---|
| S1 子集 | ✅ 1,200 trial / 3 被试 / 600 每类 / float32 16.2 MB |
| `pytest tests/test_make_subset.py -q` | ✅ 2 passed |

## `check_min_gate.py` / `make verify-min` — 冒烟前最小门禁（2026-10-23）

只查三件冒烟阶段会踩的事，**不是**完整 `make verify`（后者见 T-006）：

1. 子集 manifest 与源数据是否仍一致（sha256 / 行号 / 逐类计数）；
2. run 的 session 日志是否 native（PTC 会让 `--json` 丢内层调用）；
3. 若已有 `predictions.jsonl`，`balanced_accuracy` / `coverage` 能否重算并与 `report.json` 对账。

```bash
make verify-min
make verify-min RUN=runs/<run_id>
python3 tools/check_min_gate.py --subset data/subsets/smoke-bnci2014-004-s3.json --run runs/<id>
```

没有 run 产物时记 **SKIP**，不记 PASS；`--strict` 下 SKIP 也算失败。当前 S1 子集检查：

```text
[PASS] smoke-bnci2014-004-s3.json: 1200 trials / 3 subjects / {'left_hand': 600, 'right_hand': 600}
[SKIP] 未给 --run：tool_mode / predictions 未检查
SUMMARY: PASS（1 skip）
```

## `analagent/spawn.py` — 角色会话最小封装（T-075 runner）

固定三件事：`dsh --profile headless --json -`、任务走 stdin、**强制 `DSH_TOOLS_MODE=native`**；
解析 NDJSON 取 `session_id` / `final` / `tool_call`；发现 `run_code` 直接抛 `SpawnError`。
这是 T-020 的起点，不是完整 orchestrator。

```python
from analagent.spawn import spawn_role, write_record
r = spawn_role("读 goal 并产出 plan", cwd="runs/ab12/roles/captain")
write_record(r, "runs/ab12/roles/captain/spawn.json")
```

测试：`pytest tests/test_analagent_spawn.py -q`（3 passed）。

## `check_notes_index.py` / `make verify-notes` — notes 分类目录检查（2026-10-29）

`notes/` 采用**平铺文件 + 分类索引**（[`notes/INDEX.md`](../notes/INDEX.md)）：
不物理迁移历史文件（避免断掉跨文档链接），但每份笔记必须在索引里登记。

```bash
make verify-notes
python3 tools/check_notes_index.py --notes-dir notes --index notes/INDEX.md
```

- 退出码 0 = 全部登记；1 = 有笔记未登记；2 = 输入错误；
- 新增笔记流程：定类型 → 按前缀命名 → 在 `notes/INDEX.md` 加一行 → 跑 `make verify-notes`。
- 测试：`pytest tests/test_check_notes_index.py -q`（2 passed）。

## `build_corpus_index.py` — 原始知识库离线索引（2026-11-02）

为 `corpus/raw/*.pdf` 建可离线检索的文本块索引（G 阶段 `AB-A0` 用；不联网）：

```bash
make corpus-index
# 或 python3 tools/build_corpus_index.py --corpus corpus --out corpus/index
```

输出 `corpus/index/chunks.jsonl`（每块 1200 字符 / overlap 200，带 `doc_id`/`page`/`sha256`）
与 `index_meta.json`（记录 `manifest_sha256`）。两者均 gitignored；manifest 变更后重建。
依赖 `pdftotext` 与 `pyyaml`。

## `query_corpus.py` — 离线语料检索（2026-11-02）

在 `corpus/index/chunks.jsonl` 上做纯词法检索（无网络、无模型），用于验证 `AB-A0` 可查询：

```bash
python3 tools/query_corpus.py --query "ERD ERS event-related desynchronization" --top-k 3
```

输出 top-k 的 `doc_id` / 页码 / 标题 / 片段。不是生产级 RAG；G 阶段由 agent 决定如何检索。

## `cost_report.py` — run 成本汇总（2026-11-02）

读取 `runs/*/meta.json` + `metrics.json`，输出墙钟、预测数、失败数、LLM 调用/token、预算与
`stopped_by`；失败/超支 run 也列出。

```bash
make cost
python3 tools/cost_report.py --runs runs --json
```

## `run_timing.py` — run 墙钟与时间线（`run_timing/v1`，2026-11-19）

为每个 `runs/<rid>/` 写自包含的 `timing.json`：开始/结束时间、墙钟耗时、按时间排序的
里程碑；来源优先级 meta > 产物 `elapsed_s` > 文件系统；质量标 `measured`/`mixed`/`derived`。
规范 [`docs/analagent/37-run-timing.md`](../docs/analagent/37-run-timing.md)。

```bash
make run-timings                 # 回填缺 timing.json 的 run + 重写 runs/TIMINGS.md
make verify-run-timings          # 门禁（2026-11-20 起的新 run 必须精确计时）
make timed RUN=runs/<id> CMD="..."   # 新 run 唯一入口：自动 start/finish + run.log
make install-hooks               # 启用 githooks/pre-commit（提交前自动跑门禁）
python3 tools/run_timing.py exec --run runs/<rid> -- <命令>   # 等价于 make timed
```

## `resolve_state.py` — asset_bundle/v1 hash 与校验（T-081，2026-11-03）

```bash
make verify-assets
python3 tools/resolve_state.py bundle   --manifest <bundle.yaml>
python3 tools/resolve_state.py validate --manifest <bundle.yaml> --strict
python3 tools/resolve_state.py state    --components <components.yaml>
```

- `bundle`：按 canonical JSON 算 `sha256:` hash（不含 id/时间/notes/reviewer）；
- `validate`：schema + 路径 + sha256；`--strict` 追加 approved、父链 hash、entrypoint；
- `state`：对 components YAML 算 `state_hash`。
- 退出码：0 通过 / 1 校验失败 / 2 输入错误；schema 在 `schemas/asset_bundle.v1.schema.json`。

## `mount_data_disk.sh` — 数据盘挂载恢复（2026-11-04）

系统更新/重启后 `sda2` 可能没有自动挂载，`/home/argonaut/DataDisk` 的 symlink 目标就消失。
本脚本按 UUID 找分区并 `udisksctl mount`，然后调用 `link_data_disk.sh`：

```bash
tools/mount_data_disk.sh
DATA_DISK_UUID=<uuid> tools/mount_data_disk.sh   # 盘 UUID 变了时
```

已验证：2026-11-04 恢复后 `make verify-min` PASS。

## `link_data_disk.sh` — 数据盘稳定入口（2026-10-29，2026-11-02 适配新分类）

系统更新/重新挂载会把数据盘挂到 `/media/...` 或 `/run/media/...`。registry 里存绝对路径，
不应跟着挂载点变。本脚本在当前挂载点中找一个含 `Action/BNCI2014_004/X.npy` 与
`Epolepsy/TUSZ/` 的根目录，把 `/home/argonaut/DataDisk` 指向它：

```bash
tools/link_data_disk.sh                 # 默认 /home/argonaut/DataDisk
tools/link_data_disk.sh /path/to/link   # 自定义稳定入口
readlink -f /home/argonaut/DataDisk     # 核对
```

registry / subset / imports / inventory 的路径都指向这个稳定入口；挂载变化后只需重跑本脚本。

## `check_plugin_run.py` — 插件版 run 契约校验（2026-11-03）

校验 `@analagent/core` 产出的 `runs/<run_id>/` 最小契约，**不判科学指标**：

```bash
make verify-plugin-run RUN=runs/<run_id>
python3 tools/check_plugin_run.py --run runs/<run_id> --strict
```

检查项：

- `meta.json` 必填字段、`schema=analagent/plugin-run/v1`、`run_id` 与目录名一致；
- `transcript.jsonl` 的 `seq` 从 0 连续递增、非空，且与 `meta.n_events` 一致；
- 每个 role 的 `session_id`、`usage`（6 个计数）、`tools_mode=native`、`permission_mode=workspace-write`；
  无 role 的 command-only run（数值流水线/门禁）合法；
- 可选 `meta.arm`（id/decision_rule_source）与 `meta.inputs`（spec_sha256/files）结构；
- 可选 `meta.vote`：`schema=analagent/vote/v1`、`reviewers_invoked`、`verdict_files` 存在、
  `report_digest` 与 `report_file` 一致、`metrics.n_vote_steps` / `vote_passed` 对账；
- 可选 `meta.revision` / `meta.gate`：`max_revision_rounds`、`rounds`、`findings` 文件存在、
  `exhausted` 与 `metrics.n_revision_rounds` / `revision_exhausted` / `gate_passed` 对账；
- 可选 `meta.plan` / `meta.report` / `meta.report_signed`（正式流程 run；历史 plugin-run 不做 verdict schema）：goal/plan/report 过
  `schemas/{goal,plan,report}.schema.json`，report digest 与签名一致，投票通过必须签发；
- 每个 role 的 `review_view_path` 过 `schemas/review_view.v1.schema.json`。
- `prompt_sha256` 与落盘 prompt 一致；`response.final` 非空、`stopped_by=completed`；
- `meta.usage`、各 role usage、`metrics.tokens` 三方一致；`n_steps` / `n_failures` 一致。

`--strict` 额外要求 session 日志文件存在、`dsh_version` 已记录、行为 completed。
退出码：0 通过 / 1 失败 / 2 输入错误。

本轮用它验证了 [`EXP-003`](../experiments/EXP-003-plugin-env-smoke/README.md)；
9 条单测在 `tests/test_check_plugin_run.py`（含 vote/revision 门）。

## `build_real_report.py` — 从 F-ref 产物生成真实 report.v2（2026-11-04）

把已冻结的 `pipeline/{predictions.jsonl,splits.json,report.json}` 投影成 `report.v2`：
1,200 条逐 trial predictions、`metrics_ops.py` 重算的指标、条件标签置换的
`null_distribution.json`，并写 run 根的 `predictions.jsonl` / `splits.json`。

```bash
.venv/bin/python tools/build_real_report.py   --pipeline runs/exp004-basic-f-ref-20261103-043244/pipeline   --run-id <new_run_id> --goal experiments/EXP-006-real-f-ref/items/goal.yaml   --out runs/<new_run_id>/report.json   --null-out runs/<new_run_id>/null_distribution.json   --permutations 1000 --bootstrap 200
```

边界：只做投影/统计，不训练、不改预测；结果仍是 F-ref directional，不是臂 F。

## `check_plugin_env.py` — 插件环境清单校验（2026-11-03）

把 [`dsh-env/manifest.yaml`](../dsh-env/manifest.yaml) 与仓库/本机实际状态对账，
保证“换 checkout 一条命令重建”不是口头承诺：

```bash
make verify-plugin-env
python3 tools/check_plugin_env.py --skip-runtime          # 不查本机 dsh/node
python3 tools/check_plugin_env.py --require-profile       # 要求已 bootstrap
```

检查项：

- `manifest.schema=dsh_env/v1`、dsh/Node 版本与本机一致；
- `profile.patch` / `bundle_patch` / 每个角色 prompt 的 sha256；
- 4 个插件包存在、`package.json.name` 正确、`@deepseek-ai/dsh-tools` peer 版本与 manifest 一致；
- `plugins/pnpm-lock.yaml` 存在；
- 若 `.dsh-home` 已 bootstrap：profile 内有 4 条插件行、`deepseek-flash` 与 `workspace-write` 默认。

退出码：0 通过 / 1 失败 / 2 输入错误。4 条单测在 `tests/test_check_plugin_env.py`。


## `session_metrics.py` — 会话遥测（session_metrics/v1，2026-11-12）

把 DSH 聊天 / 角色 / 子智能体会话聚合成过程性能数据，口径见
[`../docs/analagent/33-session-telemetry.md`](../docs/analagent/33-session-telemetry.md) §6。

```bash
make session-traces                     # → data/session_traces/{manifest,metrics}.jsonl
make verify-session-traces              # hash/大小/覆盖一致性门禁
python3 tools/session_metrics.py --dry-run
python3 tools/session_metrics.py --since 2026-11-01
```

- 只写路径 + sha256，**不复制原文**；原始会话仍用 `tools/session_view.py` 看；
- 指标含 turn/step/tool 错误率/后台任务失败/token/wall/step 分位/压缩/状态；
- `n_handoffs`、`n_retries` 是启发式，不作统计检验因变量；
- 输出排序与 JSON key 固定，同一批会话重新生成逐字节一致；`*.jsonl` 已 gitignore（绑本机路径）；
- 当前活跃会话（`DSH_SESSION_ID`）默认排除，否则快照 hash 会立刻漂移；`--include-live` 仅调试用。


## DEAP 标签审计与 EXP-060（2026-11-12）

`data_preprocessed_python/*.dat` 的 valence/arousal 标签有一部分被写成 `9−x`；
`.mat` 与官方 CSV 一致。**新代码不得再用 `.dat` labels**。证据与影响：
[`../notes/deap-python-label-corruption-2026-11-12.md`](../notes/deap-python-label-corruption-2026-11-12.md)。

| 工具 | 用途 |
|---|---|
| `deap_trial_feats_fixed.py` | 修正标签（`.mat`）的 trial 级 G-dev 诊断（s01–s24） |
| `deap_emotion_loso.py` | EXP-060 预注册执行器：32 被试 LOSO，先校验冻结 hash |
| `deap_emotion_labels.py` | 冻结标签/聚合口径（纯标准库，单测在 `tests/`） |

```bash
.venv-analysis/bin/python tools/deap_emotion_loso.py --check
# 正式跑法见 docs/analagent/34-deap-valence-prereg.md §8（尚未运行）
```


## `tuab_baseline.py` — TUAB 2 类异常检测基线（EXP-063，2026-11-12）

```bash
NEED_GB=4 tools/heavy.sh .venv-analysis/bin/python tools/tuab_baseline.py \
  --out runs/exp063-tuab-20261112-2010 --workers 8
```

- 数据：`/home/argonaut/DataDisk/Abnormal/TUAB/edf`（官方 train 2,717 / eval 276）；
- 协议：23 导、250 Hz、每 recording 6×10 s、Welch 5 频带 log power（115 维）+
  logreg(balanced)；recording 级 = 窗概率均值；
- 结果（EXP-063）：recording BA **.7619** / AUC .8554；window .7233/.8025；
- 依赖 `edfio`（已装在 `.venv-analysis`）；与 Uni-NTFM 的协议不完全相同，只作同数据集锚点。

## `tuab_rf.py` — TUAB 的 R / F 两臂（EXP-064，2026-11-12）

```bash
# 先缓存逐窗特征（也产出 B baseline）
NEED_GB=4 tools/heavy.sh .venv-analysis/bin/python tools/tuab_baseline.py \
  --out runs/exp064-tuab-rf-20261112-2040 --workers 8 \
  --cache runs/exp064-tuab-rf-20261112-2040/features.npz --cache-only
# R + F
.venv-analysis/bin/python tools/tuab_rf.py \
  --cache runs/exp064-tuab-rf-20261112-2040/features.npz \
  --out runs/exp064-tuab-rf-20261112-2040
```

- R：4 条临床先验规则（慢化/alpha 衰减/慢波不对称/alpha 不对称）+ train 内 vote 阈值校准；
- F：8 个知识约束 plans（特征族 × logreg/LDA），train 内按病人分组 5 折选 1，eval 只跑一次；
- 结果：R .6451（弱）；F 选中 `bp115_rules_logreg`，eval .7811 / AUC .8597；
- **注意**：TUAB eval 已被 B/E3 使用过，F 是开发估计，不是干净确认。

## `cost_live.py` — L 运行时 tokens / 费用估算

```bash
make cost-live RUN=runs/<run_id>
make cost-live RUN=runs/<run_id> PEAK=1
```

读取 `l-arm/live_usage.jsonl`；没有 live 文件时回退 `l-arm/metrics.json`。默认按 DeepSeek off-peak 价，`PEAK=1` 按 peak 价。价格来源与估算见 [`../notes/cost-model-2026-11-05.md`](../notes/cost-model-2026-11-05.md)。
