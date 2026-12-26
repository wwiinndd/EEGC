# 04 · 执行与编排规范
> **本文编号全拼**：L1`/`L2`/`L3` = **L**ayer（信息三层：规划/执行/评审）。**注意：与 `05` 的泄漏断言 `L1`–`L27` 无关。**


> 文档类别：实现规范（agent 可读写）
> 状态：draft
> 最后更新：**2026-11-04**
> 上游依据：[`261008/phase1-implementation-plan.md`](../../261008/phase1-implementation-plan.md) v2 §2.1 / §3 / §5；[`261008/design-analysis.md`](../../261008/design-analysis.md) `D-004` / `D-018` / `D-023`
> 变更协议：见 [`README.md`](README.md)

---

## 1. 范围、权威边界与本机事实

本文件规定 **ANALAgent 如何驱动 dsh 执行一次 run**：边界、调用契约、控制环、投票聚合、返工仲裁、预算、失败处理。
**不**重复定义字段：schema 权威在 [`02-core-contract.md`](02-core-contract.md)（+ `schemas/{goal,report,verdict,plan}.schema.json`），trace 字段（`meta.json` / `transcript.jsonl` / `metrics.json`）权威在 [`03-trace.md`](03-trace.md)（INV-018），数据边界与 C1/C2 在 [`05-data-leakage.md`](05-data-leakage.md)，沙箱三层与验证命令在 [`07-sandbox.md`](07-sandbox.md)；**谁能被调用、看到什么、结果怎么聚合、何时停**归本文件。冲突时以被引文件为准，并按 [`README.md`](README.md) §3.2 同步，**禁止**各自漂移。

**本机已核对事实**（`dsh 0.2.1-rc.4`，2026-10-29 重核配置/CLI；标注“行为”的行仍是 2026-10-13 在 `0.2.0-rc.2` 的记录，未逐条重跑）：

> **版本现状（2026-11-03）**：当前 `dsh-env` 固定 **`0.2.1-rc.5`**（`node v24.21.0`）。
> 下表的 rc.4 记录是**历史证据**，不是“当前版本已逐条验证”；rc.5 上的能力/行为重跑见 `TODO-021`。

| 事实 | 值 / 形态 | 核对命令 |
|---|---|---|
| dsh 版本 | `0.2.1-rc.4`（2026-10-29） | `dsh --version` |
| 一次性执行与 stdin | `dsh headless --json "task"` → stdout 输出 NDJSON 运行事件后退出；task 为 `-` 时读 stdin | `dsh headless --help` |
| 续跑 | `--session-id <id>` 采纳已持久化会话；未知 id 是错误 | `dsh headless --help` |
| 退出码与 stderr | 0 = 任务完成；1 = 中止或出错；诊断走 stderr（`dsh: <code>: <message>`） | `dsh-headless` README |
| 常驻通道与已装 profile | `dsh --profile sdk` = stdio JSON-RPC 服务；已装 profile：`headless` / `sdk` / `web` | `dsh --profile sdk --help`、`~/.dsh/profiles` |
| headless 边界与 token 计量 | 直连核心 Agent/Session 执行器，**无 Host / HTTP / 浏览器层**；`dsh-token-meter` 已挂载 | `dsh-headless` 说明、`dsh --profile headless --dump-config` |
| **可写边界 = 会话 cwd 子树** | `mode: env DSH_PERMISSION_MODE ?? 'workspace-write'`；`workspaceRoot: process.cwd()`；Linux 上 `bwrap --ro-bind / /` ⇒ **cwd 之外整盘只读**（`/tmp` 为会话内 tmpfs） | `dsh --profile headless --dump-config \| sed -n '/id: sandbox-policy/,+4p'`；[`07-sandbox.md`](07-sandbox.md) §2.4 E1–E3 |
| **提权在 headless fail-closed** | `sandbox_permissions` 请求需要审批通道；headless 只挂 `dsh-user-approval`（seam，**无 answerer**）⇒ `requires approval, but no approval channel is available` | 嵌套会话实测 + `dsh --profile headless --dump-config \| grep approval`（[`07-sandbox.md`](07-sandbox.md) §2.4 E4/E14） |
| **有效模式可审计** | 会话日志（`~/.dsh/sessions/<cwd-slug>/<session>/session.v4.jsonl.zstd`，zstd 压缩 NDJSON）含 `permission/preset` / `sandbox/mode` / `approval/policy` 事件 | `zstdcat <log> \| grep -E 'sandbox/mode\|approval/policy'`（[`07-sandbox.md`](07-sandbox.md) §3.8） |
| **文件沙箱拦不住 agent 自写的代码** | 在 cwd 内写并执行 `scratch_fit.py` 成功（`FIT_RAN`）⇒「禁止写拟合代码」**必须**由编排器执行边界保证（§3.4），不能靠沙箱 | [`07-sandbox.md`](07-sandbox.md) §2.4 E10 |

---

## 2. 边界决策：ANALAgent 是编排器（D-004）

> **2026-11-03 实现更新**：长期入口已由 [`@analagent/core`](22-plugin-suite.md)（DSH 插件，Node/TypeScript）承担；
> Python [`analagent/`](../../analagent/) 保留为参考实现。**D-004 的职责边界不变**——
> dsh 只执行「一个角色一次 invocation」，ANALAgent 负责「谁在什么条件下被调用、看到什么、结果怎么聚合、何时停」——
> 但“Python 侧”不再是唯一实现语言。正式 run 契约未变（插件版当前是实验性 `plugin-run/v1` 旁路，见 `03` §3.0a）。
> 插件版已实现**最小多角色 DAG + 双 reviewer 投票 + `max_revision_rounds` 返工 + smoke `report.v2` 签发**（`EXP-005`）：
> goal/plan/report 通过 JSON Schema；reviewer 通过 `review_view/v1` 读取；投票通过后写 `report.md` 与签名。
> 也已完成 **真实 F-ref 报告**（`EXP-006`：1,200 predictions / 16 metrics / 1,000 次置换）。
> 仍缺：`on_exhausted` 的 Captain 仲裁、通用 `visible_to` 投影、由 agent 选择 plan 的臂 F/R/L 解码。

**决策：ANALAgent 是编排器；每一次角色调用 = 一个 `dsh headless --json` 会话（或用 `sdk` profile 的 JSON-RPC 调用）。** 职责切分**必须**如此，**禁止**越界：**dsh** 只负责「一个角色一次 invocation 的模型 + 工具执行」；**ANALAgent**（在本仓库、版本控制内）负责「谁在什么条件下被调用、看到什么、结果怎么聚合、何时停」。

### 2.1 四条推论（写进代码，不是口号）

1. **每角色上下文隔离。** dsh 的 session 边界就是隔离边界：前一角色看不到后一角色的历史——这正是"不把 Sailor0 的推理链给 reviewer"的语义（D-006 / INV-010），reviewer 视图由 `visible_to` 投影导出。
2. **实验逻辑留在版本控制的 Python 里。** 投票聚合规则、`max_revision_rounds`、verdict schema、run trace 字段**全是被测变量**；**禁止**下沉到 dsh 的团队运行时（`dsh-experimental-tool-agent-team` 标 experimental，且无法在每个 run 上打补丁）。这也是 [`00-scope.md`](00-scope.md) §3.2 "重建 harness" 非目标的一条。

> **2026-10-29 注**：dsh 的 task board/team-run 已退役（旧卡片可能仍带 `teamRun` 历史字段）；本项目本来就用独立 headless 会话（形态 C），不受影响。**不要**因此改用 dsh 的团队运行时。
3. **批量与可复现。** headless 是一次性、无 Host/无 HTTP/无浏览器的直连执行器，天然适合当子进程调用；`--session-id` 可续跑、`--json` 给机器读；每个 run 一个 run 目录 + 一份固定版本的 `meta.json`。
4. **交接走文件（D-005）。** 角色之间**禁止**隐式通信：一切交接以 `runs/<run_id>/` 内的文件为准；dsh session log 是**输入之一，不是唯一事实源**，禁止用"读上一个角色的会话历史"当接口。

### 2.2 会话层次 vs 子智能体层次（为什么必须是"独立会话"，不是 subagent）

本节回答一个会被反复问到的问题：**同样 5 个角色，用 dsh 的 subagent 实现不行吗？** 结论是：**在你这条流水线上不行**——原因不是风格，而是 `OpenSandbox → ClosedSandbox` 的切换本身要求会话边界。

#### 2.2.1 三层形态（实测，`dsh 0.2.0-rc.2`；`0.2.1-rc.4` 重核可续跑能力仍在）

`dsh-subagent` 不是"一种子智能体"，而是**一个可插不同后端的委派缝**：

| 形态 | 后端 / 接口 | 是否独立会话 | 是否独立沙箱模式 |
|---|---|---|---|
| **A. 会话内 subagent** | `dsh-subagent-spawn-in-process`（在 `ctx.agents` 上跑全新子 agent）、`dsh-subagent-fork-in-process`（用父日志前缀播种子 agent） | ❌ 进程内、绑定父会话 | ❌ **继承父会话的沙箱覆盖** |
| **B. 外部 provider 子会话** | SDK / ACP / Codex / Claude Code（"runs a separate child runtime"） | ✅ 独立 | ✅（且**不继承**父的审批策略——"does not inherit Auto"） |
| **C. 独立会话（本项目的选择）** | `dsh headless --json` = "run one **fresh persisted session** … and exit"；或 `sdk` profile JSON-RPC | ✅ 独立 | ✅ 独立 |

**核对命令**：`dsh --profile headless --dump-config | grep -E 'dsh-subagent|dsh-tool-subagent'`（headless 与 web **都**已挂载 A 的两个后端与委派工具；B 类 provider **未挂载**，要自己组合 profile）。

#### 2.2.2 决定性约束：沙箱模式是会话级，而子智能体继承父会话的沙箱

两条实测事实：

| # | 事实 | 来源 |
|---|---|---|
| 1 | 沙箱模式是**会话级**且**各会话互不可见**："each session keeps its own mode — **two sessions never see each other's state**" | `dsh-sandbox-policy` README |
| 2 | 子智能体**继承**父会话的沙箱覆盖："the existing **sandbox override** and approval-policy pin continue to apply" | `dsh-subagent` README |

**推论（本项目据此定案）**：

> 若 Captain / Carpenter / Sailor0 / Sailor1 / Sailor2 全部实现为**同一会话内的子智能体**，它们**全部被锁在同一个沙箱模式里**。
> 而 Fig.2 要求同一条流水线从 `OpenSandbox`（可写、可联网）切到 `ClosedSandbox`（只读、断网、armory 冻结）——
> **形态 A 物理上无法表达这个切换**；只有会话级（形态 B / C）能表达（"a session's mode can be switched at runtime … the switch survives restart through replay"）。

因此：**M2–M4 一律使用形态 C（`dsh headless --json`，每角色一次独立会话）**，理由三条：

1. **沙箱切换要求会话边界**（above）；
2. **批量实验要进程隔离与可复现**，而不是延迟——每个角色一个进程，崩溃不互相污染，且每次调用的启动状态干净；
3. **形态 B 未挂载**，需要自己组合 profile，不应在 M0–M2 引入这个变数。

#### 2.2.3 形态 A 做得到的与做不到的

> 🔴 **本节已于 2026-10-13 更正**（原表首行结论为**假**）。
> 初审稿写"跨轮次存续的角色身份：**不可能**——子智能体活不过父 turn"。**该断言不成立。**
>
> **实测依据**（`@deepseek-ai/dsh` **0.2.0-rc.2** 安装树；2026-10-29 在 `0.2.1-rc.4` 重核 `prepareContinuable` 仍存在；核对命令见下）：
> - `dsh-subagent-spawn-in-process/lib/index.js:37` 实现 **`prepareContinuable()`** — `grep -n prepareContinuable`;
> - `dsh-tool-subagent/README.md:49`：`backgroundMode` 默认 `one-shot`，而 **`continuable` "requires the provider's `prepareContinuable` capability"** → 该后端**满足**；
> - `dsh-subagent/README.md:59`："**Continuable children keep a durable session and accept later messages in order**"；
> - `dsh-subagent/README.md:63`："**only a direct child can be cold-resumed**"；
>   同 README `:111`（§"Continuable flow" 首句）："The manager reserves a child identity, resolves the durable descriptor, **creates (or cold-resumes) the child Agent, installs it in an Activation**, and submits the prompt"。
>   > ⚠️ **2026-10-13 勘误**：本节初稿在此引作 "An absent direct-child Activation **cold-resumes from the persisted session**"，
>   > **该句在 `dsh-subagent/README.md` 中不存在**——是 captain 拼接出的**伪引文**（`grep "cold-resumes from the persisted session"` 唯一命中即 `:111` 的 "(or cold-resumes)" 片段）。
>   > 结论不受影响，但按 **INV-028（引文须逐字）** 已改为上述逐字引文。`t6` 第二轮 **U-04** 记录此事。
> - `dsh-subagent-fork-in-process/README.md:87,146`：base bundle 用 `one-shot`，而 **CLI presets 选 `continuable`** — 可续跑的 in-process 子是**已发布配置**，非纸面能力。
>
> **错因（记录以警示）**：原断言的依据是 `maxActiveSubagents` 那段"共享不间断 continuable 父链的活子"的**文档描述**，
> 而它描述的是**默认 `one-shot` 模式的行为**，**不是 in-process 架构的能力边界**。
> 从"一段文档"推出"一个架构性质"——与本项目 `R-07`（由标题误判占位）属**同一类错误**。

| 能力 | 形态 A（会话内 subagent） | 形态 C（独立会话） |
|---|---|---|
| 跨轮次**存续**的角色身份 | ⚠️ **可做到，但有四条限制**：须用 `continuable` 子；**父须保持存活**（无持久父邮箱）；**只有直接子**可冷恢复；Activation **进程内驻留** | ✅ 天然（`--session-id` 续跑 / 冷恢复），**无父存活要求** |
| 委派深度 | `maxDepth` 默认 **1**（只允许直接子） | 无此限制 |
| 并发上限 | 默认 **8**，满了**拒绝而不排队**（`ACTIVATION_LIMIT_REACHED`） | 由 ANALAgent 在 Python 侧控 |
| 崩溃隔离 | 进程内（"children are isolated" 指**不污染父日志**，不是进程隔离） | **进程级** |
| 通信拓扑 | **仅父子边**：`sendMessage()` 只对直接 continuable 子/父成立，且"only a direct child can be cold-resumed" | 由我们的消息总线决定 |

**⚠️ 形态 A 的四条真实限制**（这些才可以拿来论证），均出自 `dsh-subagent` README：

| # | 限制 | 原文位置 |
|---|---|---|
| 1 | **无持久父邮箱，父须存活** | `:190` "A direct parent **must remain live** for child-to-parent delivery — the service has no durable parent mailbox" |
| 2 | **仅直接子可冷恢复** | `:63` "only a direct child can be cold-resumed" |
| 3 | **深度默认 1** | `:47` `maxDepth` defaults to `1` |
| 4 | **进程内驻留** | `:82`/`:55` Activation 与 slots 是 **process-local**，不跨 harness 进程 |

**两条结论（按更正后的依据）**：

1. **"需要持久角色身份"不再是选形态 C 的理由**——形态 A 用 `continuable` 子也能承载跨轮身份（代价：父会话须驻留、深度受限、进程内）。
   选形态 C 的理由改为：**§2.2.2 的沙箱论证（决定性）** + 进程级崩溃隔离 + 无父存活要求 + 深度与并发不受限。
2. **通信只能是父子边，没有 peer mesh**（此条不受更正影响）。想做 Phase 3 的"ANALAgents 互相通信"，只有两条路：
   - **会话级 coordinator**：一个 ANALAgent 会话把两个 ANALAgent 会话当 continuable 子——这是**树**，不是网状；
   - **消息总线留在 Python 侧**（**本项目选择**）：orchestrator 把角色消息落成 `runs/<run_id>/` 内文件，下次调用时按 `visible_to` 注入。
     完全符合 D-005"交接走文件"，且实验逻辑留在可 diff 的 Python 里。

#### 2.2.4 冷 / 暖 reviewer：会话生命期是一个**实验因子**，不是实现细节

`session_id` 因此**不只是重试用的句柄，而是角色身份**。而"角色身份是否跨轮存续"会**改变实验 1 测到的机制**：

| | **冷 reviewer**（每次新会话） | **暖 reviewer**（同一会话续跑） |
|---|---|---|
| reviewer 看到什么 | 产物 + rubric + **我们注入**的上下文 | 上述内容 **+ 它自己上一轮的 verdict 与历史** |
| 漂移来源 | 我们注入的内容（可精确操纵，见 [`03-trace.md`](03-trace.md) §4.4 的 `context_distance`） | **它自己的会话状态** |
| 现象性质 | 顺序效应（信息影响判断） | **状态效应（自我一致性 / 从众压力）** |

**这是两个不同的机制，必须分开测**：

- **顺序效应**（架构无关）：严格冷会话，精确操纵 `context_distance`；
- **状态效应**（只有会话级能做）：同一 reviewer 会话跨轮续跑，看它自己的立场如何漂移。

> ⚠️ **不要混淆**：在只跑冷会话的条件下，"异议率下降"有一部分是**我们注入函数**的性质，而不是 agent 的性质。
> 这是实验 1 提出之初最容易犯的错。详见 [`09-research-program.md`](09-research-program.md)。

**由此新增的消融臂（会话边界本身是不是一种结构）**：同样 5 个角色、同样 prompt、同样模型、同样预算，只换调用方式——

| 臂 | 角色实现 | 被检验的假设 |
|---|---|---|
| **A 臂** | 5 个角色 = 5 个会话内子智能体（共享父会话，上下文连续） | "团队"是否只是"一个会话里的连续思考" |
| **B 臂** | 5 个角色 = 5 个独立会话（每次全新鲜、上下文隔离） | 会话边界是否**本身**构成一种结构 |

> 该臂**不阻塞 M2–M4**：等控制环稳定、标定集就绪后再加（任务见 [`01-task-board.md`](01-task-board.md) `T-023` 之后）。
> 它成本低（同一套 prompt 与角色，只换调用方式），但理论回报高。

**实现纪律**：会话生命期必须被记录（[`03-trace.md`](03-trace.md) §3 的 `session_lifespan`），
且**同一对比臂内所有角色的会话生命期必须一致**（[`INVARIANTS.md`](INVARIANTS.md) INV-025）——否则又是一个静默变量。

---

## 3. 单次角色调用的契约

### 3.1 传入（ANALAgent → 角色）

| 传入项 | 来源 / 形态 | 必须满足 |
|---|---|---|
| 接入方式 | `dsh headless --json`（首选）或 `sdk` profile | 实际用的 profile 名**必须**记入 `meta.json.profile`；一次 run 内保持同一种接入方式 |
| agent preset | 源文件 `armory/agent_presets/{captain,carpenter,sailor0,sailor1,sailor2}.yaml`（**一角色一份，可 diff、可消融**：system prompt + 工具白名单 + 上下文预算 + 模型档位）；投递机制见 §3.1.1（**未实现，阻塞 M2**） | 源文件与投递机制**必须**分离：前者是实验条件与版本化对象，后者是 dsh 侧实现细节 |
| role | `Captain` / `Carpenter` / `Sailor0` / `Sailor1` / `Sailor2` | 决定 preset、工具白名单、以及该角色允许产出的 schema |
| goal 子集 | `goals/<goal_id>.yaml` | 至少含 `goal_id` / `task` / `deliverable`；按角色投影，**禁止**整份 goal 无差别投喂 |
| 任务正文 | ANALAgent 生成，经 stdin 投喂（task 用 `-`） | 长 prompt **必须**走 stdin，避免 shell 转义；正文先落 run 目录再投喂 |
| 允许工具与沙箱 | preset 挂载的插件集合；会话级文件策略 `read-only` / `workspace-write` / `danger-full-access`（由 `pipelines/sandbox_open.yaml` / `sandbox_closed.yaml` 决定） | 未授权工具**必须不可见**（INV-019），不是"调用了才报错"；隔离验证命令见 [`07-sandbox.md`](07-sandbox.md)（INV-020） |
| **工作目录（cwd）= 该角色的唯一可写根** | `runs/<run_id>/roles/<role>/`；启动时 `cd` 到该目录并设 `DSH_PERMISSION_MODE=workspace-write` | **必须**：`NewData` / `armory/` / 原语库 / `data/registry.yaml` 全在该目录**之外**（这是"只读"的物理实现，[`07-sandbox.md`](07-sandbox.md) §3.2 方案 0）；cwd 与有效模式**必须**记入 `meta.json` |
| **冻结原语库** | 独立 commit 域（`primitives_commit`）；只读挂载、**不在** cwd 内 | **必须**在执行前校验冻结清单（§3.4）；`C1`/`C2` 同规，`C2` **不放宽**（[`07-sandbox.md`](07-sandbox.md) §3.3.1） |
| 本次调用预算 | 从 `goal.budget` 派生的 token / 调用数 / 墙钟上限 | ANALAgent **自己计数**并在超限时终止子进程（§7） |
| session id（**角色会话**） | ANALAgent 生成并记录；语义见 [`03-trace.md`](03-trace.md) §4 | 只用于**同一角色**的重试/续跑；**禁止**跨角色使用。⚠️ 与**数据侧** `recording_id` 无关（[`05-data-leakage.md`](05-data-leakage.md) §2 的 `V-01` 裁定） |

### 3.1.1 ⚠️ 未决：角色 preset 怎么投递进 headless profile（阻塞 M2）

**实测**：`headless` profile 里 `agent-preset` 出现 **0** 次（`web` profile 为 **9** 次，`dsh --profile <name> --dump-config` 可核对；2026-10-29 在 `0.2.1-rc.4` 重核仍为 0）；该插件**没有** CLI 参数或环境变量开关（其 `lib/` 内搜不到 argv/env 入口）。preset 是**在 profile 组合里声明的 Cordis 插件条目**：

```yaml
- id: agent-preset-registry
  name: '@deepseek-ai/dsh-agent-preset-registry'
  config: { default: standard }
- id: preset-standard
  name: '@deepseek-ai/dsh-agent-preset'
  config: { id: standard, plugins: [] }   # plugins = 该 preset 的子插件条目
```

**必须按此实现（不得假设存在"preset 目录自动发现"）**：

1. `armory/agent_presets/*.yaml` **不是** dsh 会自动读取的文件，它只是**我们的源文件**（人可读、可 diff、可版本化的实验条件）。
2. 让 headless 认到 preset 只有两条路：**方案 A（推荐）**——在 `headless` profile 的 patch 层（`~/.dsh/profiles/headless/cordis.patch.yml`，当前为空 `[]`）挂载 registry + 各 preset 条目；**方案 B**——把 `armory/agent_presets/*.yaml` 当**构建期源文件**，由脚本生成/校验对应的 Cordis 条目。
3. 无论哪个方案，`preset_commit` **必须**取**实际生效的那份定义**的哈希（不是源文件哈希），否则实验条件与 run 对不上（INV-016）。
4. **禁止**在解决本条之前把"一角色一份 preset 文件"写成已实现能力。

> 这是"计划假设 dsh 已有能力、实测发现没有"的第二例（第一例见 [`07-sandbox.md`](07-sandbox.md) §2）。换 dsh 版本后本条**必须**重核。

### 3.1.2 工具呈现模式：实验 run 必须 native（2026-10-21）

DSH 有两种工具呈现：`native`（每个工具一份 schema，模型逐次调用）与 `ptc`（模型只直接调 `run_code`，其余工具由程序内 SDK 调用）。切换由进程级 `DSH_TOOLS_MODE`（当前 seam）或 preset 的 `@deepseek-ai/dsh-agent-tool-presentation` 决定。

**实测（2026-10-21，DSH 0.2.0-rc.2；2026-10-29 在 0.2.1-rc.4 重核）**：PTC 的内层调用在 session 日志里是 `tool/ptc-dispatch*` 事件；但 `dsh headless --json` **只投影外层的 `tool/call` / `tool/result`**（0.2.1-rc.4 的 `dsh-headless` 源码仍只映射这两个事件）。因此从 `--json` 重建的 `transcript.jsonl` 会丢掉全部内层工具调用——§3.2 的"工具调用与完整参数"、`INV-017` 的参数级埋点、`tool_calls` 计数全部失真。

**硬规则**：

1. 任何要落 `meta.json` / `transcript.jsonl` / `metrics.json` 的 run（含 M0 冒烟、M1、M2、M3–M6）**必须** `native`。
2. `ptc` 只允许用于**不产生 run 记录**的建设/运维会话（数据盘清、批处理、校验脚本、实验代码开发）。
3. ANALAgent 启动角色会话时**必须显式设** `DSH_TOOLS_MODE=native`，不得继承环境里可能出现的 `ptc`；run 启动日志必须记录该值。最小参考实现：[`analagent/spawn.py`](../../analagent/spawn.py)（强制 native、拒绝 `run_code`）。
4. 审计命令：`python3 tools/check_tool_mode.py runs/<run_id>/`；出现 `tool/ptc-dispatch` 或 `run_code` 调用即 run 失败（`tool_mode_ptc`）。
5. PTC 里用代码写 JSON 文件**不算** §3.3 的结构化输出；结构化产出仍必须由 schema 校验的工具调用产生。
6. 若将来确实要把 PTC 作为实验条件，必须先走 L3：给 [`03-trace.md`](03-trace.md) 增加 `tool_mode` / `program_call_id` / 内层 `tool_call` 映射，并给 `--json` 或 ANALAgent 增加子事件读取；在此之前**禁止**用 PTC 跑任何被测 run。

### 3.2 读回（角色 → ANALAgent）

| 读回项 | 形态 | 用途 / 约束 |
|---|---|---|
| 退出码 | 0 = 完成；1 = 中止或出错（诊断走 stderr，失败时截尾存入 `kind: error` 条目，§9） | 第一判据；非 0 **必须**走 §9，**禁止**当作空结果 |
| 运行事件流 | `--json` 的 NDJSON（stdout） | 工具调用与**完整参数**、token 计量、session id → 按 [`03-trace.md`](03-trace.md) §4 落 `transcript.jsonl` |
| 最终消息 | **必须从 NDJSON 事件流中取**（`--json` 时 stdout 不再是纯文本最终消息） | 只作诊断；**禁止**作为结构化事实源 |
| 结构化产物 | run 目录文件：`plan.json` / `report.json` / `verdicts/…` | 过对应 schema 后才允许进入下一步 |

### 3.3 结构化产出的强制与校验

1. 每个角色的产出**必须**绑定 `schemas/{goal,report,verdict,plan}.schema.json` 之一；无 schema 的产出不得进入控制流。结构化输出**必须**由 JSON schema 或 dsh 原生 tool calling 产生，**禁止**自由文本 + 正则解析。
2. 校验失败**必须**变成显式错误状态 + 重试（`schema_violation` / `parse_failure`，见 [`03-trace.md`](03-trace.md) §4.5），**禁止**"尽力解析"后继续。
3. `verdict` 为 `needs_revision` / `reject` 时**必须**带 findings，每条含 `severity` / `problem` / `required_fix`；缺则校验**必须**拒绝该 verdict（INV-006）。
4. `severity` 只允许 `blocker` / `high` / `medium` / `low` 四级；**禁止**新增等级或使用别名（INV-006）。
5. `report.claims[*].evidence` **禁止**为空数组；无法给指针的断言只能降级为 `open_questions`（INV-005）。
6. `report.claims[*].correctness` 在生成阶段**必须**是 `not_yet_judged`，由评测阶段回填；**禁止**生成角色自评。
7. 每次校验**必须**留痕：schema 名、输入文件 hash、通过/失败、失败原因。

### 3.4 冻结原语库与 `decode_plan`（`D-023`，agent 选、但不写）

`D-023` 的落地形态只有一句话：**agent 产出声明（`decode_plan`），编排器执行冻结库。**

| 项 | 要求 |
|---|---|
| 库的形态 | 独立 commit 域的**参数化不可自我改写**组件：特征提取 / 带通 / 重参考 / 加窗 / CSP / LDA 等低容量判别器 / 超参搜索 / 通道名归一化表 / 指标（清单与接口契约见 [`07-sandbox.md`](07-sandbox.md) §3.6） |
| agent 可做 | 选原语、在 `params_schema` 范围内选超参、给组合与顺序、写 `decode_plan` |
| agent **禁止** | 写拟合 / 训练 / 阈值搜索代码；把 `runs/` 下自写脚本当解码入口；改库文件（`C1`/`C2` 都只读） |
| 执行者 | **编排器**（Python 侧，`D-004`）按 `decode_plan` 调库；解码**不在** agent 会话内执行 |
| 为什么必须这样 | 实测（[`07-sandbox.md`](07-sandbox.md) §2.4 E10）：agent 在**自己 cwd 里**能写并执行任意代码（`FIT_RAN`）。文件沙箱只保证"cwd 之外不可写"，**不保证**"cwd 之内不写拟合代码"。所以"不得写拟合代码"只能靠**执行边界**，不能靠沙箱 |
| 计划文件 | `runs/<run_id>/decode_plan.json`：`{steps: [{primitive_id, params}], selection: {...}}`，**必须**封闭校验（`primitive_id` 用枚举、参数用 `params_schema`、`additionalProperties: false`）；schema 归属见 `TODO-04-9`（`02` 协同） |
| 冻结校验 | run 前：校验 `primitives_commit` + `primitives_manifest_hash` + `primitives_ctime_manifest_hash` + 工作树干净；run 后：**六条**校验（[`07-sandbox.md`](07-sandbox.md) §3.3.3 的 R1.1–R1.4 + R2.1/R2.2）。**`C2` 同样执行**（`C2` 只放开 `armory/**` 的资产部分） |
| 单次使用边界 | 一次 run 内，`decode_plan` 的**语义**冻结（参数在选型后被引用）；plan 的多版本按 `round` 保留（append-only，同 §8 第 4 条对 `plan.json` 的要求） |
| 验证 | ① 入口 ⊆ 冻结清单（A1/A2）；② 越界参数必须被拒（A6）；③ 负向自检：把 `primitive_id` 换成候选池 id → **必须**失败（[`07-sandbox.md`](07-sandbox.md) §3.7 B4） |

> **与 `C1`/`C2` 的关系**：`C2` 允许 Carpenter 写 `armory/**` 的**资产**（Skills/Tools/Knowledge/Memory/presets），
> **但原语库仍然只读**——否则 `C2` 就把"写拟合代码"这条路放开了，正是 `D-023` 要堵的那个洞。
> `C2` 期间 Carpenter 想要新算法，**只能**走 [`07-sandbox.md`](07-sandbox.md) §3.7 的候选提案 + 人工审核（开发期入库），**禁止**在 run 内写库。

> **与 `armory` 冻结的关系**：原语库是**第二个冻结域**（[`07-sandbox.md`](07-sandbox.md) §3.3.1），
> 有独立 commit 与独立门禁；**禁止**用 `armory_commit` 代表它的版本，也**禁止**用 `C1`/`C2` 的臂名隐式推得它是否冻结。

---

## 4. 控制环

### 4.1 主循环（实现级步骤）

1. **读 goal**：加载 `goals/<goal_id>.yaml` 并用 `goal.schema.json` 校验。失败 → 立即判 fail（配置错误），不得进入循环。
2. **查 preset**：确认五个角色的 preset 齐备，计算哈希 → `meta.json.preset_commit`（哈希对象的定义见 §3.1.1 第 3 条）。缺失 → fail fast。
3. **冻结本次条件**：`dsh_version` / `profile` / `armory_commit` / `armory_freeze_manifest_hash` / `armory_ctime_manifest_hash` / `primitives_commit` + `primitives_manifest_hash` + `primitives_ctime_manifest_hash` / `data_fingerprint` / `rubric_version` / `model` / `temperature` / `seed` / `condition` / **`evaluation`（含 `split_manifest_hash`）**（§8）；缺 `seed` 即 run 失败。
   > `splits.json` **必须**在**任何模型拟合 / 预测之前**落盘并把 `split_manifest_hash` 写进 `meta.json.evaluation`，此后 run 期间**禁止**改写（`INV-031`，**已生效**；机械断言见 [`05-data-leakage.md`](05-data-leakage.md) `L20`）。
4. **规划**：调用 **Captain**（`round = 1`）产出 `runs/<run_id>/plan.json`，**必须**过 `plan.schema.json`；校验失败按 §9 处理，**禁止**带着未校验的 plan 分派。`data_scope` 是本次允许访问的数据集上界。
5. **分派**：按 `plan.steps` 的依赖（`uses` / `produces`）顺序调用 `owner`：`Carpenter` → 造资产，**必须**自带测试 + provenance + `license` 字段，缺一不算产出（INV-014）；`Sailor0` → 分析执行，写**候选报告**。交接一律落 run 目录文件；ANALAgent **禁止**向角色转述别的角色的自然语言总结。
6. **评审门**：**同轮内完整调用 Sailor1 与 Sailor2**（§5.3），各产出一份 `verdicts/round-<round>/<reviewer>.json` 并过 `verdict.schema.json`。评审输入是 reviewer 视图（产物 + rubric，无作者推理链），由 `visible_to` 投影导出（INV-010）。
7. **聚合**：**两名 reviewer 都返回之后**，按 `goal.vote.rule` 算本轮结果（§5）。
8. **分支**：`pass` → **签发**（写 `report.json` 与 `report.md`，冻结本轮）；阻断且 `round < max_revision_rounds + 1` → `round += 1`，带 findings 重派 Sailor0，回步骤 6；阻断且已达上限 → 交 Captain 仲裁（§6.2）。
9. **收尾**：把轮数 / 调用数 / token / 墙钟 / 失败数写 `metrics.json`，run 目录封存。
10. **冻结与隔离收尾（run 失败判定点，缺一不可）**：① 校验 `armory` 与**冻结原语库**两个域的**六条**（R1.1–R1.4 + R2.1/R2.2，[`07-sandbox.md`](07-sandbox.md) §3.3.3）；② 读回**每角色**的有效模式，写入 `roles[].cwd` / `roles[].sandbox_mode` / `roles[].permission_preset` / `roles[].approval_policy`（[`07-sandbox.md`](07-sandbox.md) §3.8）；③ 校验 `decode_plan` 用到的原语 ⊆ 冻结清单、且**不含**任何候选池 id（§3.4、[`07-sandbox.md`](07-sandbox.md) §3.7）；④ **交叉断言**：由 `data_fingerprint.files[]` + `report.dataset_ref.data_ids[]` 解析出的记录集合 **⊆** `goals/<goal_id>.yaml` 的 `data_scope` 上界，越界即失败；⑤ 扫 run 目录是否出现拟合代码（A5，闭测 run 判失败）。任一不满足 ⇒ **该 run 判失败**（记 `stopped_by`，结果不进汇总）。

> 步骤 3 的补充（2026-10-13）：冻结本次条件时，除 `armory_commit` 外**必须**同时冻结 `armory_freeze_manifest_hash` + `armory_ctime_manifest_hash` 与 `primitives_commit` + `primitives_manifest_hash` + `primitives_ctime_manifest_hash`（键名权威见 [`03-trace.md`](03-trace.md) §3），
> 并为**每个角色**创建独立 cwd `runs/<run_id>/roles/<role>/`、设定 `DSH_PERMISSION_MODE=workspace-write`（[`07-sandbox.md`](07-sandbox.md) §3.2 方案 0）。
> `C2` 下 `armory_commit` 允许变化，但 `primitives_commit` **不允许**（§3.4）。

### 4.2 控制环的硬性约束

1. **无 `ANALAgent → Report` 边（INV-004）。** Report 的唯一入边是投票门的 `pass`；ANALAgent / Captain / Sailor0 只产出"候选报告 + verdict"。
2. `pass` 之后报告**冻结**；任何修改**必须**开新一轮（新的 `round`），否则 trace 与产物对不上。
3. ANALAgent **有终止权**（预算 / 超时），**无否决权**：禁止把 `needs_revision` 手工改成 `pass`。
4. 判断"是否继续"只能看**聚合结果与轮号**，**禁止**采信角色的自然语言自述（"我觉得已经可以了"）。
5. run 的入口是 `make run`；`make verify` 的 schema 校验与隔离验证（INV-012 / INV-019）是 run 的前置门，未过不启动。
6. schema 校验**必须**按 [`02-core-contract.md`](02-core-contract.md) §6.2 的顺序执行（goal → plan → 候选 report → verdict → 聚合签发），**禁止**本文重复定义一套；上游未过校验，下游**禁止**开工。

### 4.3 轮号

- 控制环用 `round`：出现在 `plan.json.round` 与 `verdict.round`。语义：`round = 1` 是首轮评审；`goal.budget.max_revision_rounds = N` 表示最多 N 次返工，**总评审轮数上限 `N + 1`**。
- trace 侧同义字段是 `transcript.jsonl.turn`（权威定义见 [`03-trace.md`](03-trace.md) §4）；两者不一致即视为 trace 损坏，该 run 判失败。
- `round` **只能**由"阻断"分支驱动递增；禁止因重试（§9）而递增轮号（重试用 `retry_of` 标记）。

---

## 5. verdict 聚合

### 5.1 配置（唯一来源：`goal.vote`）

```yaml
vote:
  rule: quorum                 # or: all | any | score_threshold
  quorum: 2
  min_severity_to_block: medium
  on_disagreement: escalate_to_captain
  on_exhausted: captain_arbitrate
  invoke_all_reviewers: true
```

聚合函数**必须**实现在版本控制的 Python 里（D-004），且只从这一处读配置。

### 5.2 规则

| `rule` | 通过条件（2 名 reviewer） | 备注 |
|---|---|---|
| `all` | 两份 verdict 均为 `pass` | 等价 `quorum: 2` |
| `quorum` | `pass` 数 ≥ `quorum` | `quorum: 2` 即 AND；`quorum: 1` 即 any |
| `any` | 至少一份 `pass` | 原 `Vote:OR` 臂；**仅作为消融臂**，不建议当默认 |
| `score_threshold` | 见 [`02-core-contract.md`](02-core-contract.md) `TODO-02-6` | `goal.vote` 里没有阈值键，**禁止**自行发明；补齐前**禁止**进实验臂 |

1. `min_severity_to_block`：任一份 verdict 里出现 `status: fail` 且 `severity ≥ min_severity_to_block` 时，本轮**禁止签发**（该 reviewer 的 `pass` 无效）；低于阈值的 findings 只记录（`low` 不阻断）。
2. `on_disagreement: escalate_to_captain`：两份 verdict 不一致（结论不同或严重度判定不同）时**禁止静默取 OR**；**必须** (a) 两份原文留在 `verdicts/`，(b) 写一条 `kind: aggregate` 条目并记"是否触发升级"与分歧原文指针，(c) 计入 `metrics.json.disagreement_rounds`。升级后 Captain 的默认动作未定，见 `TODO-04-6`。
3. `invoke_all_reviewers` 在 `goal.schema.json` 里是 `const: true`（[`02-core-contract.md`](02-core-contract.md) §2）：写 `false` 会**直接校验失败**。**禁止**放宽该 schema——它把 §5.3 做成了机械防线。
4. `reviewers_invoked` **必须**写入 `meta.json`，记**实际被调用且返回**的 reviewer（不是"计划调用的"）；缺该字段的 run 不进分析（INV-007 / INV-016）。
5. 臂间一致性：同一条轴上的臂**必须**共享同一份 `vote` 配置与 `budget`（INV-008 / INV-009）。
6. reviewer 视图**必须**由 `visible_to` 导出（INV-010）；建议给 Sailor1 / Sailor2 **不同 rubric 侧重**（一个查"证据是否支撑 claim"，一个查"方法是否适用 / 统计是否正确"）；rubric 一改动即新条件，该 reviewer **必须**重新标定（D-011，标定集见 [`08-eval.md`](08-eval.md)）。

### 5.3 禁止短路（本规范最重要的一条）

> ⚠️ **全部投票臂——包括 `rule: any`（原 `Vote:OR`）臂——必须把 Sailor1 与 Sailor2 各自完整跑完，聚合只在事后做（INV-007 / D-006）。**
> `Vote:OR` 的自然写法是"Sailor1 通过就不再调 Sailor2"；一旦 OR 臂短路而 quorum 臂必须两人都跑，两臂的**调用数、成本、以及 Sailor2 的样本量**就都不同——消融测到的是**开销差，不是决策规则差**。
> 实现上：聚合函数的入参**必须**是"两份已完成的 verdict"构成的列表，**禁止**写成"边调用边判断、凑够就 break"的短路循环；**`reviewers_invoked` 必须记入 `meta.json`。**

---

## 6. 返工与 Captain 仲裁

`max_revision_rounds` **只**在 `goal.budget` 定义（D-007）；`vote` 段**禁止**重复定义同名键，两处同时出现即为配置错误，**必须** fail，禁止取其一或取较小值。

### 6.1 返工路径

1. 聚合为阻断且未超限 → 把本轮 findings **原文**附给 Sailor0 重派，`round += 1`，回到 §4.1 步骤 6。
2. 重派**必须**保持 preset 与 rubric 不变（INV-009：一次只动一个变量）；换模型即新条件，必须写入 `meta.json.model`。
3. findings **必须**能落回具体 claim / criterion（逐条）；**禁止**把"整体再改改"当返工输入。

### 6.2 超限：Captain 从分派者升级为仲裁者（D-008）

`round` 达到上限后，Captain 按 `goal.vote.on_exhausted` 二选一：

| `on_exhausted` | Captain 的动作 | 必须记什么 |
|---|---|---|
| `captain_arbitrate`（建议默认） | ①换更强模型重派 Sailor0（消耗一次额外预算）；②降级签发：Report 带 `open_questions` + 未修 findings 一起交付；③直接判 fail | `arbitration: {decision, reason, extra_rounds}` |
| `fail_with_dissent_log` | 直接判 fail | 保留两份 verdict 的分歧原文 |

1. 两种取值都**必须**把**分歧原文**留在 `verdicts/`，**禁止**只留聚合结果——否则"评审门为什么没拦住"永远查不出来。
2. 降级签发**必须**在 `arbitration.decision` 与 `meta.json` 中**显式标注**；**禁止**伪装成普通 `pass`（否则假通过率被污染）。
3. 动作①的额外预算**必须**计入 `metrics.json`，且不得绕过 §7 的硬上限；越限即停并记 `stopped_by`。
4. `pass` 边仍是 Report 的唯一入边（INV-004）：降级签发是这条边的**显式降级标记**，不是新增一条边。
5. `arbitration.decision` 的取值集合见 `TODO-04-2`；角色升级**必须**留痕——Captain 在 Fig.1 里只是分派者，`arbitration` 字段就是这次升级的落盘证据。

---

## 7. 预算

1. **两级上限**：`goal` 级（跨该 goal 的所有 run 累计）与 `run` 级（单 run 内累计），任一触发即停，**禁止静默继续**。字段：`goal.budget.max_revision_rounds` / `max_tool_calls` / `max_wall_clock_min`（`goal.schema.json` 的 `budget` 是 `additionalProperties: false`，新增 token 字段属 **L3 变更**）；token 硬上限见 `TODO-04-3`。
2. **本次生效的上限必须写 `meta.json.budget`**（调用数 / 轮数 / 墙钟 / token），四类都要有值——缺项就无法判断"预算对齐"（INV-008）。
3. 计数来源：`tool_calls` 与 token 从 `--json` 事件流累计（`dsh-token-meter` 已在 headless profile 中，核对命令见 §1）；墙钟由 ANALAgent 用自己的单调钟测；LLM 等待与工具执行的切分见 [`03-trace.md`](03-trace.md) `TODO-03-4`。
4. **停止时必须记录**：`stopped_by`（取"预算"或"超时"）、当前 `round`、已消耗 token / 调用数 / 墙钟、`error_class: budget_exceeded`、以及停止时已有的 verdict 原文；停止的 run **记为失败**，**禁止**记为阴性结果（INV-015）。
5. 成本**必须**按系统级统计：端到端墙钟 + 总 token + 费用，**禁止**把单次调用时延当系统成本（EEGAgent 的教训；**该数字经二手转述，来源不在工作区，见 `R-08`**，只作动机，禁止作定量比较）。成本-召回是**外部参数**不是提示词里的一句话：工具粒度上限 / 最大调用数 / 是否穷举**必须**落在配置里，可扫曲线。

---

## 8. 可复现：有效 run 的最低要求

字段语义的权威定义见 [`03-trace.md`](03-trace.md) §3；本节只列**编排侧的额外要求**。**缺任何一项即判定该 run 失败**（INV-016）。

| # | 要求 | 违反后果 |
|---|---|---|
| 1 | `model` **按角色分别记录**：角色分级模型（Captain 规划用强模型、Sailor 执行用便宜模型）本身是实验条件 | 条件丢失，无法归因 |
| 2 | `preset_commit` 取**实际生效定义**的哈希（§3.1.1）；换 dsh 版本 → §1 的能力核对要重做，版本变化前后的 run 视为不同条件 | 实验条件不明 |
| 3 | `rubric_version` 变更 = 新条件：该 reviewer 必须重新标定 | 标定失效，"假通过率"不成立 |
| 4 | `plan.json` **必须**冻结并版本化，`plan_commit` 记其哈希；同 run 内多份 plan 按 `round` 区分且全部保留（append-only） | "agent 为什么这么做"查不出来 |
| 5 | `armory_commit` 跑前写入 + 跑后校验工作树无 diff，有 diff 判该 run 失败（INV-013） | 测试期造资产 = 对评测集做模型选择 |
| 6 | `condition` 记臂名 + `C1`/`C2`；C2 必须记 run 前固定并带指纹的 held-out 切片 | 直接过拟合 |
| 7 | 汇总数字**必须**由 `make report` 从 `runs/` 重算，**禁止**手写；不同 `preset_commit` / `rubric_version` / `trace_version` 的 run **禁止**直接汇总或比较 | 论文数字与日志不一致、前后半批不可比 |
| 8 | **冻结原语库**三元组（`primitives_commit` + `primitives_manifest_hash` + `primitives_ctime_manifest_hash`）+ `decode_plan` 及其校验结果 | 无法回答"解码用的哪版库"；`D-023` 的"不得写拟合代码"失去凭据 |
| 9 | **每角色**的 `roles[].cwd` 与有效模式三元组 `roles[].sandbox_mode` / `roles[].permission_preset` / `roles[].approval_policy`（**无** `session_cwd` 这类标量字段：cwd 是每角色的） | 隔离条件不明；R0 的保护是否成立无法判定（`L18`） |
| 10 | 候选池隔离凭据：`primitives_used[]` 与冻结清单的包含关系、候选集合的交集为空 | "未审核候选被使用"不可发现 |

> 第 8/9/10 条的**字段名**由 [`03-trace.md`](03-trace.md) 定义（`INV-018`，已定名：§3 的 `primitives_*` / `armory_*` / `roles[]` / `primitives_used[]`）；本文只要求"必须记录什么"。

---

## 9. 失败处理（INV-015）

1. **三类失败必须区分**：进程非 0 退出、墙钟超时、产物不可校验 / 不可解析。`error_class` 的取值集合由 [`03-trace.md`](03-trace.md) §4.5 规定（`api_timeout` / `api_auth` / `api_error` / `parse_failure` / `tool_error` / `budget_exceeded` / `schema_violation` / `sandbox_denied`）；**禁止**在本文件另立近义取值，新增取值走 [`README.md`](README.md) §3.2。
2. 每次失败**必须**落一条 `kind: error` 条目，含 `scope`（角色 / 阶段）、`error_class`、`recoverable`、`action_taken`（重试 / 跳过 / 中止 run，**必须显式**）。
3. **禁止把失败当结果**：调用失败 / 超时 / 解析失败**绝不能**被当成 `pass`、`needs_revision`、空报告或阴性结果（EEGAgent 的 4.2% API 异常被当成"空预测"计入；**EEGAgent 的数字经二手转述，来源不在工作区，见 `R-08`**，只作动机，**禁止**作事实性断言或定量比较）。
4. **重试策略**：同输入有界重试（次数见 `TODO-04-4`），重试条目用 `retry_of` 指向原条目；重试**禁止**改变实验条件（换模型 / 换 preset / 改 rubric，那必须作为新条件重新记录），**禁止**递增 `round`（§4.3）；耗尽 → `recoverable: false` + 显式动作（中止 run 或交 Captain 仲裁）并记 `stopped_by`，**禁止**静默跳过。
5. 失败样本**进统计**（记为错），不许剔除；剔除必须有显式规则与计数。`failed_tasks`、`error_class_counts`、`parse_failures` **必须**出现在 `metrics.json`。
6. **禁止**用"另一个角色替它写"来掩盖失败（例如让 Captain 代写报告）——那会破坏角色边界与可归因性。

---

## 10. TODO(待定)

| id | 待定问题 | 阻塞什么 |
|---|---|---|
| `TODO-04-1` | 与 [`02-core-contract.md`](02-core-contract.md) `TODO-02-6` 同一问题（`score_threshold` 的阈值／打分字段）：**闭环以那份为准，本文件不再重复登记** | `score_threshold` 臂无法配置 |
| `TODO-04-2` | `arbitration.decision` 的取值集合命名（重派 / 降级签发 / fail 三种动作）；定稿后并入 [`02-core-contract.md`](02-core-contract.md) | 仲裁结论不可机械统计 |
| `TODO-04-3` | `goal.budget` 的 token 硬上限字段名与口径（输入+输出？含缓存？） | §7 的 token 上限无法配置 |
| `TODO-04-4` | 角色调用的默认重试次数；`recoverable` 的判定规则（哪类 `error_class` 可重试） | §9 的重试策略无默认值 |
| `TODO-04-5` | 角色 preset 的投递机制未定（**详见 §3.1.1**：headless 未挂载 `dsh-agent-preset`，方案 A/B 二选一） | "一角色一份 preset"目前没有确定机制，**阻塞 M2** |
| `TODO-04-6` | 分歧升级（`on_disagreement`）后 Captain 的默认动作：§5d 只定义了**超限**时的三种动作 | 分歧路径的处置悬空 |
| `TODO-04-7` | 角色会话 cwd 的构造与清理：`runs/<run_id>/roles/<role>/` 的命名、是否按 `round` 再分子目录、run 结束后是否保留 | 决定 R0 保护的范围与 run 目录体量 |
| `TODO-04-8` | 有效模式审计的落点：`L18` 的读回在 `make leakcheck` 里做还是 ANALAgent 收尾时做（两者都要能失败） | 决定"模式是否真的合规"由谁判定 |
| `TODO-04-9` | `decode_plan` 与 `plan.json` 的关系：作为 `plan.steps` 的一类，还是独立文件 + 独立 schema | 影响 §3.3 的校验链与 A1/A6 断言的入口 |
| `TODO-04-10` | 需要 `03-trace.md` 新增的字段清单（原语库三元组、`decode_plan` 哈希与校验结果、每角色 cwd、有效模式三元组、候选隔离凭据）——**命名与语义归 `03`**（`INV-018`） | 第 8/9/10 条的最低要求无法记录 |

---

## 11. 变更记录

| 日期 | 变更 | 级别 |
|---|---|---|
| 2026-11-03 | §2 边界决策补实现更新：长期入口为 `@analagent/core`（DSH 插件），Python 编排器保留参考；职责边界与正式 run 契约不变 | L2 |
| 2026-11-03 | 插件版最小多角色 DAG + 双 reviewer 投票（`EXP-005`）已落；正式 plan/verdict schema、visible_to 仍按本文件待做 | L2 |
| 2026-11-03 | 插件版返工循环：`max_revision_rounds=2`、findings 回灌、round 快照、超限 `exhausted`；Captain 仲裁仍未做 | L2 |
| 2026-11-03 | 插件版 smoke 全流程：`goal_file` + plan/report step + `review_view/v1` + report.v2 + `report.md`/签名；schema 校验通过；仍非正式解码 run | L2 |
| 2026-11-04 | 真实 F-ref 报告：predictions/metrics/chance 进 report.v2 并签发（`EXP-006`） | L2 |
| 2026-10-12 | 初版建立（边界决策、调用契约、控制环、聚合、仲裁、预算、可复现、失败处理） | — |
| 2026-10-12 | 与 [`02-core-contract.md`](02-core-contract.md) 对齐：`invoke_all_reviewers` 为 `const: true`、校验顺序引用 §6.2、`score_threshold` 归 `TODO-02-6`、token 上限属 L3；新增 §3.1.1（preset 投递未决，阻塞 M2） | L2 |
| 2026-10-13 | ① §1 事实表新增四条**本机实测**能力（cwd 可写边界、提权 fail-closed、会话日志模式可审计、文件沙箱拦不住自写代码）。② §3.1 传入表新增「工作目录 = 唯一可写根」「冻结原语库」两行，并澄清角色会话 `session_id` 与数据侧 `recording_id` 无关（`V-01`）。③ 新增 **§3.4 冻结原语库与 `decode_plan`**（`D-023`：agent 选、不写；执行者 = 编排器）。④ §4.1 新增强制收尾步骤 10（双域冻结校验 + 有效模式读回 + 候选隔离 + 拟合代码扫描）。⑤ §8 新增第 8/9/10 条最低要求。⑥ §9 两处 EEGAgent 引用补「经二手转述、来源不在工作区、见 `R-08`」标注（`V-02`）。⑦ 新增 `TODO-04-7`…`TODO-04-10` | L3（新增必填记录要求与执行边界） |
| 2026-10-13 | **收尾轮（`U-03` / `U-06` / `U-07`）**：① §3.4 与 §4.1 步骤 10 的冻结校验统一为**六条**（`R1.1`–`R1.4` + `R2.1`/`R2.2`，[`07-sandbox.md`](07-sandbox.md) §3.3.3）；② §4.1 步骤 10 新增 ④ **交叉断言**：由 `data_fingerprint.files[]` + `report.dataset_ref.data_ids[]` 解析出的记录集合 **⊆** `goals/<goal_id>.yaml` 的 `data_scope` 上界，越界即 run 失败（`U-07`/F-10）；③ §3.4 / §4.1 / §8 改用 `03` 定名：`armory_freeze_manifest_hash` / `armory_ctime_manifest_hash` / `primitives_manifest_hash` / `primitives_ctime_manifest_hash`、`roles[].cwd` / `roles[].sandbox_mode` / `roles[].permission_preset` / `roles[].approval_policy`（**无** `session_cwd` 字段） | L2（措辞与编号对齐；无新语义） |
