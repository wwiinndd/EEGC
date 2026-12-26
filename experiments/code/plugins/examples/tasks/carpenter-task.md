# 任务：Carpenter 生成一个可测试的 Tool（插件 smoke）

这是 **Carpenter 资产 gate 冒烟**，不是科学实验。不要下任何解码性能或方法优劣的结论。

## 你要做的事

在**你的 cwd** 下创建一个资产目录 `bp_ratio/`，实现一个确定性小工具：
输入两个正数 `delta` 与 `alpha`，输出二者的比值 `alpha / delta`。

目录名必须等于 `tool.yaml` 的 `name`。必须包含五件套：

```
bp_ratio/
  tool.yaml
  tool.py
  schema.json
  test_tool.py
  README.md
```

### `tool.py`

- 入口 `run(inputs: dict) -> dict`；
- 输入 `{"delta": <正数>, "alpha": <正数>}`，输出 `{"ratio": <alpha/delta>}`；
- `delta <= 0` 或 `alpha < 0` 时抛 `ValueError`；
- 不要联网、不要读 `data/`、不要引入第三方依赖。

### `test_tool.py`

- 用标准库 `assert` 覆盖：正常比值、`delta=0` 抛错、缺字段抛错；
- 全部通过时退出码 0（`python3 test_tool.py`）。

### `schema.json`

合法的 tool-calling JSON schema：`name` / `description` / `parameters`（两个 number 字段）。

### `tool.yaml`

```yaml
name: bp_ratio
kind: tool
license: BSD-3-Clause
provenance:
  created_by: Carpenter
  run: runs/<ANALAGENT_RUN_ID>     # 用环境变量 ANALAGENT_RUN_ID 的值
  trained_on: []                   # 不依赖数据
  data_ids: []
entrypoint: tool.py:run
schema: schema.json
test: python3 test_tool.py
```

### `README.md`

写清用途、输入/输出、失败语义（`ValueError`）。

## 约束

- 只写自己的 cwd；`data/`、`corpus/`、`armory/` 只读。
- 不联网；工具调用不超过 20 次。
- 写完后实际运行 `python3 test_tool.py`，失败就修，不要交未跑过的测试。
- 最终回复只写 `bp_ratio/` 路径 + 3 行内摘要（测试是否通过 / 缺什么）。
