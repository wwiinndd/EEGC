# dsh-env/roles.md — 角色固定约定

> 2026-11-03 决定：**所有角色固定**同一模型、温度、工具与上下文；角色之间**唯一允许的差异是 prompt**。
> MVE 阶段不使用 `agent-preset` 的多插件组合；先把“同环境、不同 prompt”跑通。

> **命名约定（2026-11-17）**：本文件与代码继续用历史 id；**论文正文**改用功能性名称
> （Coordinator / Asset Builder / Analyst / Evidence Auditor / Method Auditor），映射见
> [`paper/paper1/notes/role-naming.md`](../paper/paper1/notes/role-naming.md)。**禁止**为了论文改名本地 id。

## 共同固定项

| 项 | 值 |
|---|---|
| provider / model | `deepseek-official` / `deepseek-flash`（DeepSeek-V4.1-Flash；“1017”是 Web 标签，不是 CLI id） |
| temperature | 模型默认（不显式覆盖） |
| 工具 | 与 headless profile 相同；`DSH_TOOLS_MODE=native` |
| 上下文 | 模型默认；不额外设小上限 |
| 预算 | 不设上限；ANALAgent 只记实际消耗 |
| 权限 | `workspace-write`；角色 cwd = `runs/<run_id>/roles/<role>/` |
| 会话 | 每角色独立冷会话（MVE）；后续才讨论 warm |

## 角色与 prompt 差异

| 角色 | prompt 只负责 |
|---|---|
| `captain` | 拆解目标、产出/校验 `plan.json`、决定调用顺序 |
| `carpenter` | 生成资产（skill/tool/knowledge），必须带测试/provenance/license |
| `sailor0` | 执行分析，产出候选报告与证据指针 |
| `sailor1` | 独立评审（证据视角），产出 `verdict.json` |
| `sailor2` | 独立评审（方法视角），产出 `verdict.json` |

> 五个角色的 prompt 现在都随插件发布，权威副本在
> [`plugins/packages/analagent-core/prompts/`](../plugins/packages/analagent-core/prompts/)：
> `captain` / `carpenter` / `sailor0` / `sailor1` / `sailor2`。
> spec 的 role step **可以省略 `role_prompt_file`**，runner 会按 `role` 取内置 prompt；
> `meta.roles[]` 记 `role_prompt_source`（`builtin:<role>` 或显式路径）、`role_prompt_sha256` 与 `role_prompt_file_sha256`（后者与 manifest 的 `*_sha256` 对齐）。
> `dsh-env/prompts/` 只保留 L 臂直连 API 的任务模板（不是角色 prompt）。
> Carpenter 的“测试/provenance/license”由插件 `kind: asset` gate 机械校验；
> captain/sailor0-2 的现有链路见 EXP-005。本文件只固定“差异只在 prompt”。

## 禁止

- 给不同角色不同模型/温度/工具集（会引入额外自变量）；
- 给角色 cwd 指向 `data/`、`armory/`、`primitives/`、registry；
- 在 E 阶段联网或写生成资产。
