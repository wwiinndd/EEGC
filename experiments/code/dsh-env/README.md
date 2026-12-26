# dsh-env — 可移植的 ANALAgent 运行环境

> 状态：**working**（2026-11-03，P1）。目标：把「DSH 版本 + profile 覆盖层 + 模型 + 角色约定 + 插件 + 校验」装进一个目录，
> 换机器/换 checkout 后一条命令重建，而不是依赖某台机器上手工改过的 `~/.dsh`。
> **当前实验的主执行环境就是这里**：插件容器负责生命周期/角色会话/落盘；Python 只承担数值分析与指标。
> **已验证**：隔离 `.dsh-home` + 4 个 `@analagent/*` 插件 + 真实角色会话 → [`EXP-003`](../experiments/EXP-003-plugin-env-smoke/README.md)；
> 基本实验闭环 → [`EXP-004`](../experiments/EXP-004-basic-f-ref/README.md)。
> **这不是安全沙箱**：DSH 的 preset/plugin 可以执行 Host 代码；只装可信、锁版本的插件。

## 1. 组成

```
dsh-env/
  README.md               ← 本文件
  manifest.yaml           ← dsh/node/model/profile 版本与 hash
  profile.patch.yml       ← 覆盖层：模型、权限、默认 preset（不设预算上限）
  bootstrap.sh            ← 建 profile + 安装覆盖层 + link 4 个插件 + 合并 bundle patch
  run-experiment.sh       ← 一条命令跑插件版实验（可读凭据、隔离 DSH_HOME）
  prompts/l-*.md          ← L 臂直连 API 的任务模板（不是角色 prompt）
  roles.md                ← 所有角色固定的配置与唯一允许的差异（prompt）
  .gitignore              ← .dsh-home/、credentials
```

## 2. 固定配置（2026-11-03 决定）

| 项 | 值 | 说明 |
|---|---|---|
| 模型 | `deepseek-official` / `deepseek-flash` | DSH 暴露的 route；对应 DeepSeek-V4.1-Flash。“1017”是 Web 端模型标签，不是 CLI model id |
| 预算 | **不设上限** | DSH 侧不写 budget；ANALAgent 只记实际消耗。**实验比较时不能声称预算对齐**（INV-008） |
| 上下文 | **模型默认** | 不额外设小上限；不主动 compaction 阈值。模型硬窗口仍生效 |
| 角色 | 全部固定 | 同模型、同温度、同工具；**唯一差异 = 角色 prompt** |
| 工具模式 | `native` | 禁止 PTC；`spawn.py` 已强制 |
| 权限 | `workspace-write` | 每个角色 cwd = `runs/<run_id>/roles/<role>/`；数据/资产在 cwd 外只读 |

## 3. 快速开始

```bash
# 1) 建隔离 DSH_HOME + profile + link 4 个插件 + 合并 bundle patch
DSH_HOME=$PWD/.dsh-home ./dsh-env/bootstrap.sh
#    只要 profile、不装插件：./dsh-env/bootstrap.sh --without-plugins

# 2) 核对模型/权限/插件行
DSH_HOME=$PWD/.dsh-home dsh --profile analagent --dump-config | grep -E "deepseek-flash|analagent-core"

# 3) 跑一次真实角色会话（EXP-003 环境自检，~19 s）
./dsh-env/run-experiment.sh run \
  --spec experiments/EXP-003-plugin-env-smoke/items/spec.yaml

# 4) 读实验摘要（BA/F1/coverage/gate/输入指纹）
./dsh-env/run-experiment.sh report --run-id <run_id>

# 5) 校验环境清单与 run 契约
make verify-plugin-env
make verify-plugin-run RUN=runs/<run_id>
```

基本实验（F-ref）示例见 [`EXP-004`](../experiments/EXP-004-basic-f-ref/README.md)；
环境自检见 [`EXP-003`](../experiments/EXP-003-plugin-env-smoke/README.md)。

如果同时有多个环境，用 `ANALAGENT_DSH_PROFILE=<name>` 指定 profile 名（避免继承 ambient `DSH_PROFILE`）。

**DSH_HOME 选择**：`bootstrap.sh` 尊重显式 `DSH_HOME`（默认 `<repo>/.dsh-home`）；
`run-experiment.sh` 默认**始终**用 `<repo>/.dsh-home`，不继承 ambient `DSH_HOME`（当前 agent 会话可能指向
`~/.dsh`），需要换 home 时用 `ANALAGENT_DSH_HOME=/path`。

`bootstrap.sh` 不会自动复制 `~/.dsh/.credentials.yaml`。`run-experiment.sh` 在 `DEEPSEEK_API_KEY`
未设置时，从 `~/.dsh/.credentials.yaml` 的 `refs.DEEPSEEK_API_KEY` **只读**取出并 export
（不复制、不落盘、不打印）；换机器时仍建议显式 `export DEEPSEEK_API_KEY`。

## 4. 角色固定

见 [`roles.md`](roles.md)：五个角色共用同一份 preset/模型/工具，差异只在 prompt。
MVE 阶段**不使用** `agent-preset` 的多插件组合，先把“同环境、不同 prompt”跑通。

五个角色的 prompt 现在**随 `@analagent/core` 发布**，权威副本在
[`plugins/packages/analagent-core/prompts/`](../plugins/packages/analagent-core/prompts/)：
`captain` / `carpenter` / `sailor0` / `sailor1` / `sailor2`。spec 的 role step 可以省略
`role_prompt_file`，runner 按 `role` 取内置 prompt；也可以用显式路径覆盖。
runner 把「角色 prompt + 任务 + Run context」拼成一次冷会话输入，并把
`role_prompt_source` / `role_prompt_sha256` / `role_prompt_file_sha256` / `task_sha256` / `prompt_sha256` 写进 `meta.roles[]`。
`dsh-env/prompts/` 只保留 L 臂直连 API 的任务模板。

Carpenter 的资产产出由插件 `kind: asset` gate 校验（测试命令、provenance、license）；
`role: carpenter` step 后接一个 `kind: asset` step 即可，不依赖 repo 脚本。
需要按角色限制工具时，再引入 `agent-preset-registry` + `agent-preset`（`preset_commit` 目前为 `null`）。

## 5. 可移植性边界

| 可移植 | 不可移植 |
|---|---|
| DSH 版本、profile patch、模型 route、角色 prompt、校验命令 | 宿主 OS 的 `bwrap`/landlock 行为 |
| `DSH_HOME` 隔离目录、插件 lockfile | 凭据（必须单独注入） |
| 目录结构与 hash | 机器上的 GPU/驱动、文件系统权限 |

**版本范围 + 当前记录**：`manifest.yaml` 记录 `dsh_version`（当前实测）与 `dsh_version_range`（兼容范围）、Node 版本、`profile.patch.yml` 的 sha256；实验版 DSH 允许在范围内动态升级，超出范围才失败；
`bootstrap.sh` 校验；DSH 升级或 patch 变更都要更新 manifest。

**契约校验**：`tools/check_plugin_env.py`（`make verify-plugin-env`）核对 `manifest.yaml` 记录
与实际的 dsh/Node 版本、profile patch / bundle patch / 角色 prompt 的 sha256、插件包与 lockfile；
`tools/check_plugin_run.py`（`make verify-plugin-run RUN=...`）检查 meta 必填字段、
transcript `seq`、prompt hash、session_id、usage 三方一致；`--strict` 还要求 session 日志存在与完成态。

## 6. 安全

- 不把 `$DSH_HOME`、credentials、session 日志提交；
- 不安装未锁版本/未审的第三方 DSH 插件；
- 不在 patch 里放开 `danger-full-access`；
- 不给 agent 写 `data/`、`armory/`、`primitives/`、registry 的 cwd；
- E 阶段不联网；G 阶段联网仅用于语料检索，缓存并记录来源。
