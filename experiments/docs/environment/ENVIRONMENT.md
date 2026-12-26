# 环境配置（DSH 插件 + uv）

> 状态：可用　最后更新：**2026-11-03**
>
> **公开版环境清单（2026-12-10）**：[`release/environment/README.md`](../release/environment/README.md)。
> 本文件是开发期笔记，部分版本（尤其是 DSH）已过期；对外发布以公开版为准。
> 工具：[uv](https://docs.astral.sh/uv/) 0.13.1　Python：3.14.8（uv 管理）　DSH：`0.2.1-rc.5`　Node：`v24.21.0`

---

## 0. 实验主环境：插件版 DSH（2026-11-03 起）

**实验的编排、角色会话、run 落盘走插件**；Python 只做数值分析与指标。环境分三层：

| 层 | 内容 | 入口 | 可复现依据 |
|---|---|---|---|
| **插件运行层** | DSH `0.2.1-rc.5` + `analagent` profile + `@analagent/{core,assets,corpus,eval}` | [`dsh-env/bootstrap.sh`](../dsh-env/bootstrap.sh) | [`dsh-env/manifest.yaml`](../dsh-env/manifest.yaml) + `make verify-plugin-env` |
| **实验定义层** | `analagent/experiment/v1` spec、角色 prompt | `experiments/EXP-*/items/spec.yaml` | spec sha256 写入 `run/meta.inputs` |
| **数值分析层** | Python 3.14.8 / numpy / scipy / sklearn | `.venv-analysis` | 版本记录在 `run/meta`；**尚无锁文件，见 §5 TODO-ENV-5** |
| **DL 域（臂 D）** | Python 3.14.8 / torch 2.9.1(+cu128) / torchaudio 2.9.1 / braindecode 2.0.0 | `.venv-dl`（`uv sync --project dl-env`） | `dl-env/pyproject.toml` + `dl-env/uv.lock`（含哈希）；自检 `make dl-env-check` |

```bash
# 检查版本/hash/包是否与 manifest 一致（不会调用模型）
make verify-plugin-env

# 隔离 DSH_HOME（不继承 ~/.dsh）
DSH_HOME=$PWD/.dsh-home ./dsh-env/bootstrap.sh

# 跑当前基本实验
./dsh-env/run-experiment.sh run \
  --spec experiments/EXP-004-basic-f-ref/items/spec.yaml
```

**边界**（诚实记录）：
- `DSH_HOME`、`.venv*`、`corpus/index/`、`plugins/node_modules/` 都是本地重建产物，不入库；
- 插件用 `pnpm link` 安装（不是 tarball/私有 registry），发布与自动选中仍属 `T-093`；
- 凭据必须外部注入（`DEEPSEEK_API_KEY` 或 `~/.dsh/.credentials.yaml` 只读），**不复制、不落盘**；
- 插件是 Host 代码，不是安全沙箱；只装锁定/审过的包。

> 环境细节与可移植性边界见 [`dsh-env/README.md`](../dsh-env/README.md)；
> 插件职责与已验证边界见 [`docs/analagent/22-plugin-suite.md`](analagent/22-plugin-suite.md)。

## 1. 快速开始

```bash
uv sync --extra dev          # 建 .venv 并装依赖（含测试）
uv run python --version      # → Python 3.14.8
uv run tools/cutoff_probe.py --help
```

**无需手动激活虚拟环境** —— `uv run` 会自动使用 `.venv`。

| 命令 | 作用 |
|---|---|
| `uv sync` | 按 `uv.lock` 装运行时依赖 |
| `uv sync --extra dev` | 加上 `pytest` |
| `uv sync --frozen` | **严格按锁文件**，不重新解析（CI / 复现用） |
| `uv add <包>` | 加依赖并更新 `pyproject.toml` + `uv.lock` |
| `uv run <命令>` | 在项目环境里执行命令 |

> ⚠️ **`uv` 不在当前 shell 的 PATH 里**（装在 `~/.local/bin/uv`）。
> `~/.profile` 已包含 `$HOME/.local/bin`，所以**新开的登录 shell 会自动有**。
> 若某个 shell 里 `uv: command not found`，用绝对路径或先导出：
> ```bash
> export PATH="$HOME/.local/bin:$PATH"
> ```

---

## 2. 依赖设计：为什么根项目里**没有**科学计算栈

这是本文件最需要理解的一点。

**根项目只装「工具与校验」层**：

| 组 | 内容 | 用途 |
|---|---|---|
| 运行时 | `jsonschema`、`pyyaml` | 校验四个 JSON Schema；读写 goal / registry / 资产元数据 |
| `dev` | `pytest` | 测试 |
| `science` | `numpy` `scipy` `scikit-learn` `pandas` `mne` | **声明了但暂不安装** |

**为什么分开**：

1. **根项目不做数据处理** —— 它跑 `tools/`（探针等）、校验契约、管理任务与文档。
2. **重型依赖属于分析域** —— `06-armory.md` 的 `tool.yaml` 已声明依赖 MNE-Python；
   按域隔离后，**域只依赖自己的环境**，其锁文件才能与主项目解耦（对齐 `D-025` 的分域精神）。
3. **边界清晰** —— 根项目塞进 `mne` / `numpy` 会让"域只读"与"依赖冻结"的边界变模糊。

**判据**：

| 情形 | 装到哪里 |
|---|---|
| 根级工具本身需要 | 本文件 `dependencies` |
| 分析代码需要 | **域内的独立 `pyproject.toml` + `uv.lock`** |

`science` 组保留在文件里只为让「将来要装什么」**有唯一落点**，避免散落在文档各处。
版本是 2026-10-15 在 Python 3.14 上用 `uv pip compile` **实测可解析**的版本。

---

## 3. 文件说明

| 文件 | 是否入库 | 说明 |
|---|---|---|
| `pyproject.toml` | ✅ | 依赖与工具配置的**声明** |
| `uv.lock` | ✅ **必须** | 钉住 44 个包的确切版本 + 哈希。**锁文件入库才能复现** |
| `.python-version` | ✅ | 固定解释器版本（`3.14`），避免"你机器上能跑" |
| `.venv/` | ❌（已 gitignore） | 本地环境，可由 `uv sync` 完整重建 |

**为什么 `uv.lock` 必须入库**：它记录的不只是版本号，还有**每个包的哈希**。
没有它，`uv sync` 会重新解析——明天解出来的版本可能和今天不同，run 就不可复现了。
这与 `INV-016`（禁止未固定的随机性）是同一类要求：**实验条件必须可固定**。

---

## 4. 与规范的关系

| 规范 | 关联 |
|---|---|
| `06-armory.md` §2.1 | 资产**禁止**自带版本字段，唯一版本标识是 `armory_commit`。环境同理：**用锁文件钉住，不靠人记** |
| `INV-016` | 禁止未固定的随机性 → 依赖版本也必须固定（`uv.lock`） |
| `07-sandbox.md` | 分析域的依赖在**域内**独立管理，不混进根项目 |
| `experiments/README.md` §3 第 5 问 | 实验必须写明"怎么跑，含依赖"——环境即此答案 |
| [`22-plugin-suite.md`](analagent/22-plugin-suite.md) | 插件运行层的职责、权限与已验证边界 |
| [`dsh-env/README.md`](../dsh-env/README.md) | profile / 插件 / 角色 prompt 的可移植安装与校验 |

---

## 5. TODO

| id | 待定问题 |
|---|---|
| `TODO-ENV-1` | **分析域的环境怎么建**？`armory/` 与 `primitives/` 各自独立 `pyproject.toml`，还是共用一个域环境？倾向**各自独立**（对齐 `D-025` 两个独立冻结域） |
| `TODO-ENV-2` | MATLAB / EEGLAB 侧（`R-05` 用它）是否需要单独约定？它在 Python 环境之外 |
| `TODO-ENV-3` | 是否加 `ruff`（lint）与 `mypy`（类型）？倾向加 `ruff`，`mypy` 待定 |
| `TODO-ENV-4` | `science` 组的版本上界是否该收紧？`>=` 在锁文件存在时可接受，但首次装到域里时应重新实测 |
| `TODO-ENV-5` | **`.venv-analysis` 暂无锁文件**：实验 run 记录了实测版本，但换机器只能按版本号重装。补 `pip freeze`/`uv pip compile` 锁文件后，数值层才算可复现 |
