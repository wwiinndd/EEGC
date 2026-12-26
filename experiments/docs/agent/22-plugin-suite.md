# 22 · ANALAgent 插件套件

> 状态：**working**（2026-11-05）　最后更新：**2026-11-05**　上游：[`20-initial-state.md`](20-initial-state.md)、[`21-asset-lineage.md`](21-asset-lineage.md)、[`04-orchestration.md`](04-orchestration.md)
> 已验证：隔离环境 + 真实角色会话跑通（[`EXP-003`](../../experiments/EXP-003-plugin-env-smoke/README.md)）
> 实现： [`plugins/`](../../plugins/README.md)；ADR：[`notes/plugin-suite-adr-2026-11-03.md`](../../notes/plugin-suite-adr-2026-11-03.md)

---

## 1. 目标

把「一次完整实验」做成**可安装的 DSH bundle**，而不是 repo 里的一次性脚本：

- 用户安装 `@analagent/bundle` 后，用 YAML 实验声明 + 工具/命令运行；
- 实验生命周期、角色会话、资产 hash、语料查询、成本、评测由插件负责；
- 数值分析仍由 Python 工具承担，插件只编排；
- 实验产物仍落 `runs/<run_id>/`，遵守 `03-trace.md`。

## 2. 包划分

| 包 | 职责 | 不做什么 |
|---|---|---|
| `@analagent/core` | spec → run 目录；command/role/plan/report/vote/asset step；内置五角色 prompt；transcript/meta/cost；服务 `analagent` | 不写数值分析 |
| `@analagent/assets` | `asset_bundle/v1` canonical hash + 基础校验 | 不决定实验设计 |
| `@analagent/corpus` | `corpus/index/chunks.jsonl` 查询 | 不联网、不生成资产 |
| `@analagent/eval` | 调用现有 `check_min_gate.py`/指标 | 不重写指标 |
| `@analagent/bundle` | `dsh.bundle.patch` 安装单元 | 不含业务逻辑 |

## 3. 硬约束

1. **角色会话独立**：`core` 用 `dsh headless --json` 子进程，cwd = `runs/<run_id>/roles/<role>/`；**禁止**用 in-process subagent 替代（会改变实验条件）。
2. **权限**：角色 env 强制 `DSH_TOOLS_MODE=native`、`DSH_PERMISSION_MODE=workspace-write`；数据/资产在 cwd 外只读。
3. **资产 hash**：TS 实现必须与 `tools/resolve_state.py` 的测试向量一致；不一致即失败。
4. **模型/角色固定**：所有角色同模型/温度/工具；唯一差异是 prompt。
5. **插件是 Host 代码，不是沙箱**：只装锁定版本；不在 patch 里放开 `danger-full-access`。
6. **无预算上限（MVE）**：只记实际消耗；正式比较不得声称预算对齐（`INV-008`）。

## 4. 安装与运行（开发期）

```bash
cd plugins && pnpm install --ignore-scripts && pnpm test

# 隔离 DSH_HOME：profile + 4 包 link + bundle patch（一条命令）
DSH_HOME=$PWD/.dsh-home ./dsh-env/bootstrap.sh

# 跑一次实验（真实角色会话；凭据只读注入）
./dsh-env/run-experiment.sh run \
  --spec experiments/EXP-003-plugin-env-smoke/items/spec.yaml

# 环境清单（版本/hash/包）与 run 契约
make verify-plugin-env
make verify-plugin-run RUN=runs/<run_id>
```

> `run-experiment.sh` 默认使用 `<repo>/.dsh-home`，不继承 ambient `DSH_HOME`；
> 插件用 `pnpm link` 安装，发布/tarball 自动选中仍属 `T-093`。

## 4bis. 已验证边界（2026-11-03）

| 项 | 状态 | 证据 |
|---|---|---|
| 当前 DSH / Node | ✅ | `0.2.2-rc.1` / `v24.21.0`；兼容范围 `>=0.2.1-rc.5 <0.3.0`（`make verify-plugin-env`） |
| 4 插件被 profile 组合 | ✅ | `--dump-config` 4 行；`bootstrap.sh` 校验 |
| 真实 `dsh headless` 单角色会话 | ✅ | `EXP-003`：6 LLM / 6 tool calls，19.1 s |
| 插件工具在角色会话内可用 | ✅ | `analagent_corpus_query` 返回 `C-010` |
| usage 计量 | ✅ | 来自 `status/step_end`；65,085 tokens（input 4,143 + output 2,702 + cache read 58,240） |
| session 日志可追溯 | ✅ | `meta.roles[].session_log_path` 存在 |
| 环境清单可核 | ✅ | `make verify-plugin-env`：dsh/node 版本、profile/bundle/prompt sha256、包与 lockfile |
| 多角色 DAG（`depends_on` 拓扑） | ✅ 最小版 | `EXP-005`：`captain → sailor0 → review1/2 → vote` |
| 双 reviewer + 投票聚合 | ✅ 最小版 | `EXP-005`：两人都返回后聚合；`meta.reviewers_invoked` / `verdicts/round-1/` |
| 返工循环（`max_revision_rounds` + findings 回灌 + round） | ✅ 最小版 | `EXP-005`；单测覆盖 round 2 通过 / 超限 exhausted |
| goal / plan / report schema 校验 | ✅ smoke | `schemas/{goal,plan,report}.schema.json`；`make verify-plugin-run` |
| `review_view/v1` 评审投影 | ✅ smoke | `EXP-005`：reviewer 只读投影，无 predictions |
| `report.v2` smoke 签发 | ✅ | 投票通过写 `report.md` / `report.signature.json`，`meta.report_signed` |
| 真实 F-ref 报告（predictions/metrics/chance） | ✅ | `EXP-006`：1,200 predictions / 16 metrics / 1,000 次置换；schema PASS |
| 非 F-ref 的 agent 解码（臂 F/R/L）、Captain 仲裁、通用 `visible_to` | ❌ | `T-020` P3 / `T-044`；R/L 仍待 K0/D1/D2 |
| **五角色 prompt 内置** | ✅ | `captain` / `carpenter` / `sailor0` / `sailor1` / `sailor2` 在 `packages/analagent-core/prompts/`；spec 可省略 `role_prompt_file` |
| **Carpenter asset gate** | ✅ | `kind: asset` 校验测试 / provenance / license，可选 `run_test`；单测覆盖通过/失败 |
| `agent-preset` / `preset_commit` | ❌ | 当前 `null`；prompt 内嵌角色说明 |
| `state_id` / `asset_bundle_id` | ❌ | `AB-R` 未生成（`T-081`/`T-083`） |
| bundle 发布/自动选中 | ❌ | `T-093` |
| **基本实验闭环**：插件容器跑 F-ref + 门禁 + 输入指纹 | ✅ | `EXP-004`：BA 0.5708 / coverage 1.0 / gate PASS |
| 数值流水线嵌入插件 run（`pipeline/` 子目录） | ✅ | `${RUN_DIR}` 变量展开；容器 meta 不被覆盖 |
| R / L 臂 | ❌ | K0 未冻结；D1/D2 未拍板 |

## 5. 与现有任务的关系

- `T-020`：插件版的 core 取代 Python orchestrator 作为长期入口；Python 版保留为参考/测试。
  P1（单角色冷会话）与 P3（多角色最小 DAG + vote + 返工 + smoke report.v2 签发）已由 `EXP-003` / `EXP-005` 验证；warm 续跑、正式 preset、非 smoke 指标与 Captain 仲裁未做。
- `T-081`：Python `resolve_state.py` 是哈希参考；`@analagent/assets` 必须 parity。
- `T-082`：G/E 两阶段由 core 的 phase + eval 插件实现；MVE 先做单角色。
- `T-083`：插件版 MVE 是 `T-092`。

## 6. 变更记录

| 日期 | 变更 | 级别 |
|---|---|---|
| 2026-11-03 | 初版：插件套件划分、硬约束、安装方式；P0/P1 骨架已落 | draft |
| 2026-11-03 | P1 working：隔离环境 + 真实角色会话（`EXP-003`）；core CLI/usage 解析/失败分类/run 契约校验落地；登记已验证/未验证边界 | L2 |
| 2026-11-03 | 基本实验闭环（`EXP-004`）：core 支持 spec `inputs` 输入指纹、`${RUN_DIR}` 变量、可选 `arm`；`analagent report` 汇总 pipeline/gate；F-ref 在插件容器内跑通 | L2 |
| 2026-11-03 | 文档同步：实测数字改为 19.1 s / 65,085 tokens；新增 `make verify-plugin-env`；修复 `plugins/` 相对链接 | L2 |
| 2026-11-03 | 最小多角色团队：`depends_on` 拓扑、`context_files`/`expect_files`、双 reviewer + `kind: vote`（`EXP-005`）；plan/verdict 完整 schema、`visible_to` 仍未做 | L2 |
| 2026-11-03 | 返工循环：`max_revision_rounds=2`、`findings/round-N.json`、round 快照、`gate/revision` 字段；单测覆盖 round 2 通过 + 超限 exhausted | L2 |
| 2026-11-03 | smoke 全流程：goal/plan/report schema、review_view/v1、report.v2 签发（report.md + signature）；仍不含非 smoke 指标 | L2 |
| 2026-11-04 | 真实 F-ref 报告：1,200 predictions + metrics + 1,000 次置换 + schema 校验 + 签发（`EXP-006`） | L2 |
| 2026-11-05 | DSH 实验版动态兼容：manifest 增加 `dsh_version_range`，插件 peer 改为范围；当前 0.2.2-rc.1 通过 `verify-plugin-env` | L2 |
| 2026-11-17 | **五角色内置 + Carpenter gate**：`@analagent/core/prompts/` 收拢 captain/carpenter/sailor0-2；role step 可省略 `role_prompt_file`；新增 `kind: asset` gate（测试/provenance/license）；`analagent_roles` 工具与 `analagent roles` CLI | L2 |
