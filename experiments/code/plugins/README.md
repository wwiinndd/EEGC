# `plugins/` — ANALAgent DSH 插件套件（v0）

> 目标：把「整体实验」从 repo 脚本迁移成可安装的 DSH bundle。
> 设计依据：`notes/plugin-suite-adr-2026-11-03.md`、`notes/t020-t081-draft-2026-11-03.md`。
> 状态：**P1 + 五角色内置 + 最小多角色 working**（2026-11-17）。隔离环境、真实角色会话、最小团队 DAG + 投票已跑通
> （[`EXP-003`](../experiments/EXP-003-plugin-env-smoke/README.md)、[`EXP-005`](../experiments/EXP-005-mini-team/README.md)）；
> `captain` / `carpenter` / `sailor0` / `sailor1` / `sailor2` 的 prompt 已随 `@analagent/core` 发布，
> Carpenter 资产由 `kind: asset` gate 机械校验。bundle 发布自动选中仍未做。

## 包

| 包 | 作用 | 状态 |
|---|---|---|
| `@analagent/core` | experiment spec → run 目录 → `command`/`role`/`plan`/`report`/`vote`/`asset` step + `depends_on` DAG + `max_revision_rounds` 返工 → transcript/meta/usage；内置五角色 prompt；提供 `analagent` CLI 与 `analagent_roles` 工具 | 单角色 + 最小多角色 DAG/投票/返工 + Carpenter asset gate 已验 |
| `@analagent/assets` | `asset_bundle/v1` canonical hash + 文件/sha256 校验 | 与 T-081 Python fixture hash 一致 |
| `@analagent/corpus` | `corpus/index/chunks.jsonl` 离线查询（路径锚定实验根） | 真实角色会话调用成功 |
| `@analagent/eval` | 调 `check_min_gate.py`（绝对 run 路径） | 工具已注册，集成待做 |
| `@analagent/bundle` | `dsh.bundle.patch`，安装单元 | patch 可被 `--dump-config` 组合 |

## 已验证（2026-11-17）

- `pnpm test`：**37 tests pass**（assets hash parity、NDJSON/usage 解析、core runner、输入指纹/变量展开、失败分类、DAG 拓扑、double-reviewer vote、返工/超限、corpus query、plugin apply、内置角色 prompt、Carpenter asset gate）；
- `dsh-env/bootstrap.sh`：隔离 `.dsh-home` 中 link 4 包 + 合并 bundle patch，`--dump-config` 出现 4 行 `analagent-*`；
- **真实角色会话**（`deepseek-flash`）跑通：6 次工具调用、6 次 LLM 调用、session 日志落 `.dsh-home/sessions/`；
- `make verify-plugin-env`：dsh `0.2.1-rc.5` / Node `v24.21.0` / patch+prompt hash / 4 包 / lockfile 一致；
- `tools/check_plugin_run.py`（`make verify-plugin-run RUN=...`；本机 `STRICT=1` 也 PASS）PASS；
- **基本实验**：插件容器跑 F-ref + `check_min_gate.py` → [`EXP-004`](../experiments/EXP-004-basic-f-ref/README.md)（BA 0.5708 / coverage 1.0 / gate PASS）；
- **最小多角色团队**：`depends_on` 拓扑 + `plan`/`report` step + `review_view` + 双 reviewer + `kind: vote` + 返工 → [`EXP-005`](../experiments/EXP-005-mini-team/README.md)（499.8 s / 63 LLM calls；round 1 阻断 → 返工 → round 2 PASS → report.v2 签发）；
- **真实 F-ref 报告**：从冻结 F-ref 产物生成 1,200 predictions / 16 metrics / 1,000 次置换的 report.v2，双 reviewer PASS 并签发 → [`EXP-006`](../experiments/EXP-006-real-f-ref/README.md)（237.4 s / 34 LLM calls）；
- **五角色 prompt 内置**：`@analagent/core` 的 `prompts/{captain,carpenter,sailor0,sailor1,sailor2}.md`；spec 的 role step 可省略 `role_prompt_file`；
- **Carpenter asset gate**：`kind: asset` step 校验 `tool.yaml` / 测试文件 / provenance / license，可选 `run_test: true` 执行测试命令；
- **真实 Carpenter smoke**：`plugins/examples/carpenter-smoke.yaml` → run `exp-carpenter-smoke-20261117-1600`（23.4 s / 6 LLM calls / 9 tool calls；生成 `bp_ratio` 五件套并 gate PASS；`check_plugin_run` PASS）；
- **DSH 工具调用**：在 `analagent` profile 中真实调用 `analagent_roles` 与 `analagent_run(dry_run=true)` 成功；
- 未做：bundle 发布/自动选中（`T-093`）、正式 plan/verdict schema、`visible_to` 投影、`on_exhausted` 的 Captain 仲裁、`agent-preset`（`preset_commit=null`）。

## 开发

```bash
cd plugins
pnpm install --ignore-scripts
pnpm test
```

## 安装到 DSH profile（一条命令）

```bash
cd /home/argonaut/WeeklyRepo
DSH_HOME=$PWD/.dsh-home ./dsh-env/bootstrap.sh
# 只要 profile、不要插件：--without-plugins

# 先核对环境清单（版本/patch/prompt/包 hash）
make verify-plugin-env

DSH_HOME=$PWD/.dsh-home dsh --profile analagent --dump-config | grep -A2 analagent
```

`bootstrap.sh` 做的事：建 `analagent` profile（headless 模板）→ 装 `dsh-env/profile.patch.yml`
（模型 + 权限）→ `pnpm link` 4 个包 → 把 `analagent-bundle/cordis.patch.yml` 以幂等方式合并进
profile patch。**不复制凭据**。

> `dsh plugin add` 只装依赖；**选中 bundle** 要改 profile `package.json` 的
> `dsh.profile.bundles`（或用 Web plugin_manager）。bootstrap 的自动安装 + 发布是 `T-093`。

## 跑一次实验

```bash
# 隔离 DSH_HOME + 读凭据 + 调 core CLI（不打印 key）
./dsh-env/run-experiment.sh run \
  --spec experiments/EXP-003-plugin-env-smoke/items/spec.yaml

# 校验 run 契约
make verify-plugin-run RUN=runs/<run_id>

# 等价 CLI（已设 DSH_HOME / DEEPSEEK_API_KEY 时）
node plugins/packages/analagent-core/bin/analagent.js run --spec <spec> --json
node plugins/packages/analagent-core/bin/analagent.js status --run-id <id>
node plugins/packages/analagent-core/bin/analagent.js report --run-id <id>
node plugins/packages/analagent-core/bin/analagent.js roles --json
node plugins/packages/analagent-core/bin/analagent.js cost
```

## 内置角色（随 `@analagent/core` 发布）

| 角色 | prompt | 职责 |
|---|---|---|
| `captain` | [`prompts/captain.md`](packages/analagent-core/prompts/captain.md) | 拆目标、产出/校验 `plan.json` |
| `carpenter` | [`prompts/carpenter.md`](packages/analagent-core/prompts/carpenter.md) | 生成可测试、带 provenance/license 的资产 |
| `sailor0` | [`prompts/sailor0.md`](packages/analagent-core/prompts/sailor0.md) | 执行分析，产出候选报告与证据指针 |
| `sailor1` | [`prompts/sailor1.md`](packages/analagent-core/prompts/sailor1.md) | 独立评审（证据视角） |
| `sailor2` | [`prompts/sailor2.md`](packages/analagent-core/prompts/sailor2.md) | 独立评审（方法视角） |

- role step 不写 `role_prompt_file` 时，runner 解析 `prompts/<role>.md`；
- 需要固定其它 prompt 时仍可写 `role_prompt_file`；
- `meta.roles[]` 记录 `role_prompt_source` / `role_prompt_sha256`（实际投喂文本）/ `role_prompt_file_sha256`（与 manifest 对齐）；
- 查看内置角色与 hash：

```bash
node plugins/packages/analagent-core/bin/analagent.js roles --json
# 或 DSH 工具
analagent_roles
```

Carpenter 资产 gate（测试 / provenance / license）：

```yaml
steps:
  - id: carpenter
    kind: role
    role: carpenter
    task_file: plugins/examples/tasks/carpenter-task.md
    timeout_ms: 900000
  - id: carpenter-gate
    kind: asset
    depends_on: [carpenter]
    source: ${RUN_DIR}/roles/carpenter/asset
    run_test: true              # 执行 tool.yaml 的 test 命令
    require: [tests, provenance, license]
    output: ${RUN_DIR}/asset-gate.json
```

## experiment spec（v0）

```yaml
schema: analagent/experiment/v1
id: exp-example
goal_id: EXP-NNN
task_type: smoke
arm:
  id: F-ref
  decision_rule_source: frozen_primitives
inputs:                       # 进 meta.inputs：sha256 + bytes
  subset: data/subsets/smoke-bnci2014-004-s3.json
  registry: data/registry.yaml
budget:
  max_tool_calls: 12
steps:
  - id: f-ref
    kind: command
    command: .venv-analysis/bin/python
    args: ["pipelines/arm_f_ref.py", "--out", "${RUN_DIR}/pipeline"]
  - id: gate
    kind: command
    command: python3
    args: ["tools/check_min_gate.py", "--run", "${RUN_DIR}/pipeline"]
  - id: r1
    kind: role
    role: sailor0            # 省略 role_prompt_file → 用插件内置 prompt
    task_file: experiments/EXP-NNN-.../items/task.md
    timeout_ms: 900000
```

多角色最小版（`EXP-005` 的骨架）：

```yaml
budget:
  max_tool_calls: 12
  max_revision_rounds: 2       # 最多 2 次返工；总评审轮数上限 3
steps:
  - id: captain
    kind: role
    role: captain
    task_file: experiments/EXP-005-mini-team/items/captain-task.md
    expect_files: [plan.json]
  - id: sailor0
    kind: role
    role: sailor0
    depends_on: [captain]
    task_file: experiments/EXP-005-mini-team/items/sailor0-task.md
    context_files: ["${RUN_DIR}/roles/captain/plan.json"]
    expect_files: [candidate_report.json]
  - id: review1
    kind: role
    role: sailor1
    depends_on: [sailor0]
    task_file: experiments/EXP-005-mini-team/items/reviewer-task.md
    context_files: ["${RUN_DIR}/roles/sailor0/candidate_report.json"]
    expect_files: [verdict.json]
  - id: review2
    kind: role
    role: sailor2
    depends_on: [sailor0]
    task_file: experiments/EXP-005-mini-team/items/reviewer-task.md
    context_files: ["${RUN_DIR}/roles/sailor0/candidate_report.json"]
    expect_files: [verdict.json]
  - id: vote
    kind: vote
    depends_on: [review1, review2]
    reviewers: [sailor1, sailor2]
    rule: quorum
    quorum: 2
    min_severity_to_block: medium
    producer: sailor0                              # 阻断后重派谁
    rework_task_file: experiments/.../sailor0-rework-task.md
    on_exhausted: fail_with_dissent_log            # 目前只记录，不做 Captain 仲裁
    report_file: ${RUN_DIR}/roles/sailor0/candidate_report.json
```

- `inputs`：spec 里列出的输入文件会被 hash 后写进 `meta.inputs`（含 `spec_sha256`、git commit/dirty）；
- 变量：command 的 `command/args/cwd/env` 与 role 的 `task_file/role_prompt_file/env` 支持
  `${RUN_DIR}` / `${RUN_ID}` / `${ROOT}` / `${RUNS_ROOT}` / `${PROFILE}`；
- command-only 实验（无 role）合法，用于数值流水线/门禁；
- `analagent report` 读取容器 meta + `pipeline/` 的 report/metrics + gate 日志 + vote 摘要。
- `depends_on`：step 级依赖；runner 按拓扑序执行（依赖先于被依赖者）。
- `context_files`（role）：列出的文件必须存在，其 sha256 写入 `meta.roles[]`，路径注入 prompt 的 Run context。
- `expect_files`（role）：相对角色 cwd 的产物；缺失即 `missing_expected_file`，不静默通过。
- `kind: vote`：reviewers 必须已返回；读取 `roles/<reviewer>/verdict.json`，补 `report_id`/`report_digest`/`reviewer`/`round`，落 `verdicts/round-<round>/` 并聚合。
- 返工：投票阻断且 `round < max_revision_rounds + 1` 时，写 `findings/round-<N>.json`，带 findings 重派 `producer`，`round += 1` 后重跑 reviewer 与 vote；每轮产物快照到 `rounds/round-<N>/`。超限写 `revision.exhausted=true`，**不伪造 pass**。

- `kind: command` 在 `root` 下跑子进程，stdout/stderr 落 `steps/<id>.*.log`；
- `kind: role` spawn `dsh --profile <profile> --json -`，cwd = `runs/<run_id>/roles/<role>/`；
  prompt = 角色 prompt + `---` + task，三者 sha256 写入 `meta.roles[]`；
- env 强制 `DSH_TOOLS_MODE=native`、`DSH_PERMISSION_MODE=workspace-write`、`ANALAGENT_ROOT`；
- 失败分类：`timeout` / `spawn_error` / `dsh_error` / `missing_session` / `nonzero_exit` /
  `missing_final` / `budget_exceeded` / `command_nonzero_exit` / `missing_context_file` /
  `missing_expected_file` / `missing_verdict` / `invalid_verdict` / `verdict_report_mismatch` /
  `reviewer_not_invoked` / `missing_role_prompt` / `prompt_error` / `missing_asset_source` /
  `asset_gate_failed` / `asset_gate_error` / `internal_error`；失败也写 meta/metrics。

## run 产物

```
runs/<run_id>/
  meta.json              run 条件、arm、inputs 指纹、roles、usage、failures
  transcript.jsonl       逐行 seq，只追加（step + dsh NDJSON 事件）
  metrics.json           步数/LLM 调用/工具调用/tokens/墙钟/失败
  prompts/<role>/turn-N.txt
  responses/<role>/turn-N.json
  roles/<role>/          角色 cwd（角色写的文件在这里）
    <role>-turn-N.stdout.ndjson / .stderr.log
  verdicts/round-<N>/    reviewer.json + vote.json（有 vote step 时）
  findings/round-<N>.json 阻断轮 findings（返工输入）
  rounds/round-<N>/<role>/ 每轮角色产物快照
  steps/<id>.stdout.log / .stderr.log
  asset-gate.json        可选：kind: asset 的校验结果（schema: analagent/asset-gate/v1）
  pipeline/              可选：数值流水线自己的 splits/predictions/metrics/report
```

## 安全

- 插件是 Host 代码，不是沙箱；只装锁定/审过的包。
- 角色不写 `data/`、`armory/`、`primitives/`、registry；cwd 外只读。
- Python 分析仍走现有工具；v0 不重写数值代码。
- 不把凭据/session 日志提交；`.dsh-home/` 已在 `.gitignore`。
