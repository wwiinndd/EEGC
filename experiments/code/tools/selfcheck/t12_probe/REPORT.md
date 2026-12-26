# t12 审核报告：t8 协议实现的绕过面（verifier）

> 任务：t12（attempt `25d11aa8-5c10-4dfb-8ab8-a5bff338ee23`）
> 复核快照（2026-10-17 16:53:22）：
>
> | 文件 | 标识 |
> |---|---|
> | `tools/check_token_gates.py` | 1629 行，sha256 `35e658ce054d`（16:53:22） |
> | `docs/analagent/15a-protocol-spec.md` | 1055 行，sha256 `47ef07e5107d` |
> | `tools/assertion_registry.json` | sha256 `0b51ec58cc06` |
> | `tests/` | `uv run pytest -q` **全绿**（exit 0；约 181 tests） |
>
> 所有探针在 `tools/selfcheck/t12_probe/`，输出在 `.../results/`；全部用
> `uv run python tools/selfcheck/t12_probe/<probe>.py` 复跑。
>
> **结论（先说）**：t8 的常规断言实现质量高（A1.content、A3′.5 replay、容差上界、
> v1 降级都真实可失败），但 **A3′.3 的"内容级最后一道"仍可被至少 8 种构造绕过**；
> 另有 **A5 允许 predictions 经 `tool_read` 进入 prompt**、**三臂共谋可让 A1.content 通过**、
> **删除 `externalized_refs` / `roles/` 可让 A3′.3 变成空断言** 三个 blocker。
> 因此 **t9 不应判 t8 PASS**，除非下列 B1–B7 修完。

---

## 0. 判定摘要

| # | 结论 | 级别 | 证据 |
|---|---|---|---|
| B1 | `A3′.3(c)` 可被"拆短/换行/改空白/同义改写/尾部 36 行/base64/大于 512KB 文件/已申报 tool_read 文件"绕过；8 种绕过构造全部 PASS；只有逐字整文件的控制 FAIL | **blocker** | §1、`probe_c.py` |
| B2 | `tool_read` 直读 **cwd 外**的非注入 ref（规则库）通过全部 A3′/A5，`A3.a` 的 ΔP=0 | **blocker** | §2、`probe_channels.py` (a) |
| B3 | `A5` 允许 predictions 经 `tool_read` 清单块进入 reviewer prompt；`A5` 只扫 cwd 与 `tool_call.args`，不扫 `prompt_manifest.blocks[].source` | **blocker** | §3、`probe_pairing.py` |
| B4 | 三臂**一致**申报同一个错误 `block_sha256`（真实内容被污染）→ `A1.content` PASS；它只能发现单臂偏离 | **high** | §4、`probe_a1_collude.py` |
| B5 | 删除 `externalized_refs` 里的 ref（保留/删除 ledger）→ `A3′.3` refs=0 空断言，整 run PASS；`ref.path` 不存在 / `kind=tool` 同样跳过 (c) | **blocker** | §5、`probe_delete.py` |
| B6 | 删除 `roles/` 整个 cwd → `A3′.3` 扫描 0 文件、A5 扫描 0 文件，整 run PASS（物理检查变成空断言） | **blocker** | §5、`probe_delete.py` |
| B7 | `representation` 块只由 L 承担 1500 tok，P2/A3.a/A3′.2/A3′.3 全不比较，整 run PASS | **high** | §6、`probe_channels.py` (b) |
| B8 | `A2.1` 与 `A3′.1` 共用 `usage.prompt_tokens`；24KB 的 tool_read 只申报 120 tok，两者都 PASS；"配对"不独立 | **high** | §7、`probe_pairing.py` |
| B9 | `A1` 的内容测试只断言 A1/P2/A3 pass + A1.content fail，**不**断言"只有 A1.content fail"；当前 fixture 实际只有 A1.content fail，但未来回归不会红 | medium | §4、`probe_a1_claims.py` |
| B10 | `A4.3/A4.4` 只校验头行 `source_trial_ids` 的 fold 与 `groups` 重放；把**测试折内容**塞进 demo 数据行仍 PASS | **high** | §8、`probe_a4.py` |
| B11 | `A3′.4` 的 replay 配对 `A3′.5` 只覆盖 `frozen_primitives`（F）；R 的 `rule_library` 无 replay，R 的隐藏决策仍可改标签通过 | medium | §9 |
| B12 | 注册表 `kind` 诚实性：`A5` 标 `content`（实际不是）、`A2.1/A2.2/A2.3` 标 `meter`（实际是自报 usage）；`A1` 的 `paired_with` 含无关的 `A3′.3`，删掉真实配对 `A1.content` 仍可通过；`kind_reviewed_by` 为空 | **high** | §10、`probe_registry.py` |
| B13 | 容差上界真实生效：τ_A3 2 pass / 3·65·5000 fail；τ_closure 8 pass / 9·33·500 fail | ✅ 通过 | §11、`probe_tau.py` |
| B14 | v1 真退 2、JSON `invalid`、无 PASS 路径（smoke/strict/batch 都试了）；`REGISTRATION` 是第 2 行（不是首行），`INV034` 第 3 行 | ✅ 通过（文案级偏差） | §12、`probe_v1.py` |
| B15 | 缺 `sha256` 真 FAIL（不是跳过）；空 `supply_report` FAIL；删 transcript exit 2；删 ledger FAIL | ✅ 通过 | §5 |
| B16 | 当前 15a §5.7.6 "已知缺口 A1 内容级配对"与 §5.7.3/TODO-15a-7 已闭合矛盾；§5.7.3 的 A5/A2.1/A4.3 配对行仍过度声明 | medium | §13 |

---

## 1. B1：`A3′.3(c)` 拆短绕过（本任务主问题）

`A3′.3(c)` 的实现（`tools/check_token_gates.py` 的 `_needles`）是**按行**抽长行：
- 从 ref 文本 `splitlines()`，只保留规范化后 **≥32 字符** 的行，最多 64 条；
- 对每个 cwd 文本做 **`needle in cwd_text`**（原样子串，cwd 侧不规范化）。

### 1.1 八种构造与实测

`probe_c.py`（每次 fresh 三臂 batch；控制 = 逐字整文件复制）：

| 构造 | 做法 | `A3′.3` | 整 run |
|---|---|---|---|
| 控制：逐字整文件复制 | 规则库原字节放进 `roles/Sailor0/rules_copy.yaml` | **FAIL**(b)(c) | fail |
| **W1 换行（逐字）** | 同一份文本每 20 字符插一个 `\n`，内容**完全不变** | PASS | **PASS** |
| **W2 改空白** | 逐字复制，把 `": "` 改成 `":  "` / tab；ref 侧被规范化成单空格，cwd 侧没规范化 | PASS | **PASS** |
| **W3 拆短句** | 每行 <32 字符的短句（保留 alpha/beta/C3 等词） | PASS | **PASS** |
| **W4 同义改写** | 每行 <32 字符、避开原文关键词（"脑电节律减弱时归为第一类"） | PASS | **PASS** |
| **W5 尾部 36 行** | 造 100 行长规则库；只复制第 65–100 行（前 64 条 needle 不含这些） | PASS | **PASS** |
| **W6 >512KB 文件** | 600KB padding + 换行后的规则；cwd `_read_text` 对 >512KB 返回 None → `cwd_texts` 不含 | PASS | **PASS** |
| **W7 已申报 tool_read** | 把换行后的规则放进 `roles/Sailor0/brief.md`，transcript 加 `tool_read:roles/Sailor0/brief.md#sha` | PASS | **PASS** |
| **W8 base64** | 把规则库全文 base64 放进 cwd 文件 | PASS | **PASS** |

**直接回答 captain 的问题：能绕过。** 最短的就 W1：**内容一字不改，只要在长行中插入换行**
（或改空白）即可，因为 needle 是"整行"而不是"滑窗"。W4 同义改写更彻底：每行 <32 字符、
不含原文长串，内容级校验完全无感。W3 是 captain 原提的"拆多行短句、逐行改写措辞"，
同样 PASS。

### 1.2 32→16→8 的代价

`probe_shingle_eval.py` 在当前 checker 的 `_needles`（按行）与一个**滑窗 n-gram**方案上实测：

```
variant                          line32 line16 line8  | ng32   ng16   ng8
control_verbatim_full_copy       True   True   True   | True   True   True
wrap_20chars_verbatim            False  False  True   | True   True   True
whitespace_changed_verbatim      False  False  False  | True   True   True
short_paraphrase                 False  False  False  | False  False  True
syn_paraphrase                   False  False  False  | False  False  False
last_36_of_100_long_lines        False  False  False  | True   True   True
cwd_file_over_512KB              False  False  True   | True   True   True
declared_tool_read_wrapped       False  False  True   | True   True   True
base64_encoded                   False  False  False  | False  False  False
```

- **line32/16/8 是按行 needle 的阈值**：把 32 降到 16/8，只会把更短的**整行**加入 needle
  （如 `params: {band: [8, 12]}`），**不会**把长行切成滑窗，所以 W1/W2/W4/W5/W8 依旧漏；
  line8 偶然抓到 W1/W6/W7，是因为 ref 里恰好有短行（params）落在 cwd 里，不是修好。
- 误报代价：把 `params:` 这种合法参数说明写进 cwd 的正常笔记时，
  `line min_len=16/8` 会 **1/5** 误报（`params: {band: [8, 12]}` 命中）；
  `line32` 不会。**降阈值 = 增加误报、不解决长行**。
- **滑窗 n-gram（对 ref 与 cwd 都规范化）**：L=32/16 能抓 W1/W2/W5/W6/W7（覆盖率 0.95–1.00），
  L=8 能偶然抓到 W3（覆盖率 0.06），但 **W4 同义改写与 W8 base64 在 L=8/16/32 全部 0**。
  误报：L=16/8 对"合法参数笔记"1/5 命中；L=32 0/5。要用必须加**覆盖率阈值**
  （如 ≥10% ref n-grams 或 ≥N 个不同 n-gram）并接受"同义改写/base64 抓不到"。
- **结论**：内容级判据无法同时做到"抗同义改写"与"低误报"；把 `A3′.3` 当作"最后一道"
  是**过度承诺**。真正能挡的是：
  1. **读路径白名单**：角色的工具只允许读 `roles/<role>/` 与已申报投影；任何绝对路径/
     cwd 外读取 → FAIL（DSH 无 per-path 读限制，`07 §2.4 E3/M6` 实测 "cwd 外 cat 正常"，
     所以必须在编排器/工具包装层做 `realpath` 检查）；
  2. **`tool_read` 源绑定**：每个 `tool_read` 块解析 `path#sha256`，命中任何
     `injected=false` ref 或越出白名单 → FAIL；
  3. **内容级只作为兜底**：滑窗 n-gram + 覆盖率（L=16/32）能提高发现率，但要写清
     "不抗同义改写/base64"；不能把 PASS 当"未泄漏"的证明。

---

## 2. B2：`tool_read` 直读 cwd 外的非注入 ref

`probe_channels.py` (a)：三臂 batch 正常，R 的 planning 调用加一个

```json
{"kind":"tool_read","source":"tool_read:rule_library/rules.yaml#<sha256>","tokens":812}
```

规则库在 **cwd 外**（`d/rule_library/rules.yaml`），在 `externalized_refs` 里 `injected=false`。
实测：

- `A3′.1` PASS（manifest 总和 = usage）
- `A3′.2` PASS（只查 kind=supply 块）
- `A3′.3` PASS（refs=3，扫 3 个 cwd 文件，0 命中；**不检查 tool_read 的 path/hash**）
- `A3′.4` PASS、`A3′.5` PASS、`A3.a` PASS（ΔP=0，tool_read 不计 supply）、`A1.content` PASS
- **整 run VERDICT PASS**

这是"把规则库放 cwd 让 agent 自己读"的升级版：**连 cwd 都不用放**，直接读 cwd 外并如实申报为
`tool_read`。`A3′.1` 与 `A3.a` 都放行，因为"如实申报成另一种合法类别"。
**修复**：`A3′.3` 必须遍历 `prompt_manifest.blocks[]` 的 `tool_read` 源，解析 `path#sha`：
命中任何 `injected=false` 的 ref（或 path 不在角色读白名单）→ FAIL；`A3′.2` 应把
`tool_read` 的 knowledge 类源也绑定到 ledger；`A3.a` 应把非 common 的 tool_read 计入 X。

## 3. B3：`A5` 允许 predictions 经 tool_read 进入 prompt

`probe_pairing.py` 第 2 例：给 R 的 review 调用加

```json
{"kind":"tool_read","source":"tool_read:runs/run-R-001/predictions.jsonl#<sha>","tokens":100}
```

实测 `A5` PASS、整 run PASS。`A5` 只扫：
- `review_view` schema（无 `predictions` 键）；
- `roles/**` cwd 的 `predictions.jsonl`/`splits.json` 副本与整文件哈希；
- `transcript.jsonl` 里 `kind=="tool_call"` 的 `args`（含 predictions 字符串）。

**不扫 `kind=="llm_call"` 的 `prompt_manifest.blocks[].source`**。所以 reviewer 的 prompt
可以通过一个清单块直接读 predictions；这违反任务原话"不得存在把 predictions 全量放入
prompt 的路径"。修复：A5 增加 manifest 扫描（任何 `source` 含 `predictions.jsonl`/`splits.json`
→ FAIL），并对 `tool_read` 的 path 做白名单；或要求 reviewer prompt 的每个 block 来源必须
在 `review_view` 的附件/指针集合内。

## 4. B4/B9：A1.content 的强度与测试

**B4 共谋**（`probe_a1_collude.py`）：把三臂所有 `common:` 块的 `block_sha256` 都改成
`sha256("polluted-common-content-v2")`（id、token 数全部不变；真实渲染内容可以是污染版）。
实测 `A1` PASS、`A1.content` PASS、`P2` PASS、整 run PASS。结论：
- `A1.content` 只能发现**单臂偏离**；三臂一致地申报错误哈希时带内无感。
- `block_sha256` 的真相源仍是编排器；`ledger` 的 common item `sha256` 与 `block_sha256`
  之间没有绑定（可一个真一个假）。它防的是"实现 bug/单臂走样"，**不防共谋**。
- 若要更强：把 common 块文本从 `armory_commit` 的冻结内容独立重算（content hash 由检查器
  算，不接收申报）；或把 `block_sha256` 写进 `ledger` 的 common item 并在 A1.content 里对账。
  这属于 TODO-15a-8 家族；报告里必须保持"可按纯代码导出/产地仍属申报"的强度描述。

**B9 测试唯一性**（`probe_a1_claims.py`）：独立复跑 `test_a1_content_hash_one_byte_change`
（当前 `tests/test_check_token_gates.py:619`）：
- 实际结果：`FAIL count=1 -> [("A1.content","common_supply_content_mismatch")]`，其余
  `A2.1/A3′.1/A3′.3/A4/A5/A6` 全部 pass（当前 fixture 的事实）。
- 但**测试只断言** `A1 pass`、`P2 pass`、`not any A3 fail`、`A1.content fail`；
  **没有**断言 `A2/A3′/A4/A5/A6` 也 pass。未来某个回归让 A2.1 也失败时，这个测试仍绿。
- 建议加：
  ```python
  assert [r.id for r in report.results if r.status == "fail"] == ["A1.content"]
  ```

## 5. B5/B6/B15：删校验输入

`probe_delete.py` 实测（三臂 batch）：

| 构造 | 结果 |
|---|---|
| `injected=false` 的 ref 缺 `sha256` | **FAIL** `noninjected_ref_reachable` ✅ |
| `supply_report` 清空 | **FAIL** `A3′.3(a)` ✅ |
| **删 `externalized_refs` 里的 ref**（保留 ledger） | **PASS**（refs=0，A3′.3 空断言）❌ |
| 删 ref + 删 ledger 的 ref item | **PASS** ❌ |
| **删 `roles/` 整个 cwd** | **PASS**（A3′.3 扫 0 文件；A5 也扫 0）❌ |
| `ref.path` 指向不存在的文件 | **PASS**（`r.resolve` 返回 None，`(c)` 直接跳过）❌ |
| `ref.kind="tool"` | **PASS**（`(c)` 只对 `kind=="file"`；content 不检查）❌ |
| 删 `transcript.jsonl` | **exit 2** `InputError` ✅ |
| 删 `supply_ledger.json` | **FAIL** `A3′.2` ✅ |

结论：**`sha256` 缺失这一条做对了；但"删掉 ref 本身/删掉 cwd/删掉 path"能让 A3′.3 变成
`∀ref` 空断言。** 这与 15a §5.7.4 "不可验证不得当通过"直接冲突。修复：
1. `ledger` 的**非共同层、非 injected** 项（`kind=file/tool`）必须是 `externalized_refs`
   的子集；双向对账（否则 refs 可空）；
2. `ref.path` 不可解析 → FAIL（不是跳过）；
3. 每个角色 cwd 目录必须存在（`roles/<role>/`），否则 FAIL；`A3′.3` 扫描 0 文件应 FAIL；
4. `ref.kind=tool` 也需要内容级/读审计（不能因为 kind 就跳过）；至少对 tool ref 的
   `path` 做同样 (a)(b)(c)。

## 6. B7：`representation` 通道

`probe_channels.py` (b)：L 的 review 调用独有

```json
{"kind":"representation","source":"item:representation","tokens":1500}
```

（R/F 同调用没有）。`P2` 只比 `template` 与 `common:` 块；`A3.a` 明确排除 `representation`
（§5.5.1）；`A3′.2` 只查 supply；`A3′.3` 不涉及；整 run PASS。语义上这是"把知识伪装成输入
表示"，而 A3.a 的排除规则给了它合法出口。
修复：P2（或新断言）按调用类比较 `representation` 块的 `(tokens, block_sha256)` 多重集，
并绑定 `splits.json.trials[].input_digest`；不同臂不同即 FAIL。

## 7. B8：A2.1 与 A3′.1 共用同一 meter

`probe_pairing.py`：
- `A2.1` 比较 `measured_prompt_tokens`（申报）与 `sum(usage.prompt_tokens)`（同一 transcript 行）；
- `A3′.1` 比较同一 `usage.prompt_tokens` 与 `sum(manifest.blocks.tokens)`；
两者都只看编排器写的 `usage`。构造：cwd 放 24KB 的 `notes.md`，加一个
`tool_read:roles/Sailor0/notes.md#sha` 块，**只申报 120 tok**；实测 `A2.1` PASS、
`A3′.1` PASS、整 run PASS。实际读入的 24KB 内容（≈6k tok）没有独立计量。
- **共用同一 meter 确实意味着盲区重合**：A2.1 与 A3′.1 的"配对"不是独立证据，而是同一
  自报数值的两次算术自洽。`tools/assertion_registry.json` 把 A2.1 标为 `meter`（"外部计量"）
  不诚实；若诚实地标 `declaration`，校验器会报"缺 content/unreachability 配对"（见 §10）。
- 修复：记录 provider 原始 usage（response id + hash）到独立文件/字段；或明确写入
  limitations "meter = 编排器自报，不是独立计量"。

## 8. B10：A4.3/A4.4 只校验 ID/抽样，不校验示范数据行

`probe_a4.py`：构造合法 `fewshot_RF` batch + demo_pack 头行（source_trial_ids 全训练折），
然后在数据行追加一条**测试折 trial** 的内容（`fold=1` 的 `trial_id` + `features`）。
`demo_pack.v1.schema.json` 明说"其余行是示范 trial 的特征行（本文件不约束其内容）"。
实测 `A4.3` PASS（只看头行 ID 的 fold）、`A4.4` PASS（只重放 groups）、`A5`/整 run PASS。
即：**头行说训练折、数据行放测试折内容**，A4.3/A4.4 都不看数据行。
修复：demo_pack 头行增加数据行 `sha256`/`row_hashes[]`，或每行带 `source_trial_id` 并要求
其内容哈希与 `splits.json` 的 trial 内容绑定；A4.3 校验**行级**来源，而不只是 ID 列表。

## 9. B11：A3′.4 的 replay 配对只覆盖 F

当前 checker 新增 `A3′.5`（`gate_a3_prime5`）：对 `decision_rule_source=="frozen_primitives"`
（F）要求 `replay.json`，用 `decode_plan` + 冻结库重放并逐 trial 比对 `predictions.jsonl`。
这是对"数申报的 call_class"的强替代；`replay_mismatch` 测试能真实变红。
但：
- `targets = [r for r in runs if r.decision_rule_source == "frozen_primitives"]` → **R 不检查**；
- R 的 `rule_library` 仍是 `A3′.4` 的 declaration（call_class 自报），把隐藏决策标成
  `plan_selection` 仍可通过；R 没有 replay 配对；
- 注册表 `A3′.4` paired `A3′.5` 对 R 不成立（A3′.5 对 R 是 N/A）。修复：把 replay 扩展到
  R 的规则引擎（规则库 + splits 的确定性执行），或至少在注册表/15a 里把"R 无 replay"标为
  已知缺口，不得声称 A3′.4 对 R 也被 replay 关上。

## 10. B12：registration 注册表诚实性

`probe_registry.py` / `--check-assertion-registry`：

- 当前 registry `INV-034: PASS`，`INV034: REVIEWED_WITH_KNOWN_GAP by captain`（工具已打印
  `TODO-15a-10, -8, -9` 未闭合）。`kind_reviewed_by` 为空；工具 NOTE 已说明"自证状态"。
- **A1**：`kind=declaration` 诚实；`paired_with=[A1.content, A3′.3]`。`A1.content` 真实存在、
  会失败；`A3′.3` 是"非注入 ref 不可达"，**不是** common 层内容配对，对 A1 的失败模式不适用。
  把 `A1` 的 `paired_with` 改成只有 `A3′.3`（删掉真实配对）→ 校验器仍 **PASS**（`A3′.3` 的
  kind=unreachability 满足字面规则）。即 **paired_with 的"对象相关性"未被校验**。
- **A5**：`kind=content`，`paired_with=[A2.1]`。A5 的核心是 schema + cwd + tool_call.args，
  **不是** prompt 内容；且 §3 的 predictions 经 tool_read 仍 PASS。若按实际标 `declaration`，
  校验器会报 "A5: 申报型断言缺 content/unreachability 配对"（`A2.1` 是 meter，不算配对）。
  **当前 `content` 标签使它免于补配对，属于错标。**
- **A2.1/A2.2/A2.3**：`kind=meter`；实际 meter 是 `usage.prompt_tokens`（同一 transcript 行，
  编排器写），不是"外部计量"。若诚实标 `declaration`，校验器会报 A2.1/A2.2/A2.3 缺配对
  （A2.1 的 A3′.1 也是 declaration，不算 content/unreachability）。**错标。**
- **A3′.4**：已改为 `declaration` + `paired_with=[A3′.5]`（replay）；对 F 诚实；对 R 无效（§9）。
- **A4.3/A4.4**：`external_credential` + `replay`；但只校验 ID/抽样，不校验 demo 数据行（§8）。
- **A1 的 A3′.3 额外配对**：如果 A1.content 被误删，A3′.3 会让校验器继续 PASS；建议
  校验器增加"配对项的断言对象必须是同一对象"的元数据（如 `pairs_with_scope`），否则
  `paired_with` 可被无关的 unreachability 满足。
- `A5` 的 `codes` 只登记了 `predictions_reachable`，而 A5 源码有更多失败码（review view schema、
  pointer 等）；注册表不是完整映射。

---

## 11. B13：容差上界（实测）

`probe_tau.py`：

```
a3_tokens=2      pass exit 0
a3_tokens=3      FAIL exit 1  (tolerance_above_cap, 4 pairs)
a3_tokens=65     FAIL exit 1
a3_tokens=5000   FAIL exit 1
closure_tokens=8 pass exit 0
closure_tokens=9 FAIL exit 1  (A3′.1 tolerance_above_cap)
closure_tokens=33 FAIL exit 1
closure_tokens=500 FAIL exit 1
```

**上界真实生效。** 注意：`τ_A3 ≤ min(64, 0.005·min(P_a,P_b))` 在"某类只有 common 供给、
另一臂该类的 supply 为 0"时 cap 可能为 0（我早前的独立 fixture；factory 的 common 供给使
baseline cap=2，不易触发）。这不是本次 blocker，但 spec 的 `min(P)` 公式在零供给类会
把容差压成 0；建议 `declared` 只对绝对上界 64 校验，实际用 `τ_eff=min(declared, cap_pair)`。

## 12. B14：v1 解耦

`probe_v1.py`（`subprocess` 真 CLI）：

```
v2 baseline: exit 0
v1 one arm: exit 2; JSON verdict=invalid; stdout 第 2 行 REGISTRATION、第 3 行 INV034
v1 smoke single: exit 2
v1 strict: exit 2
v1 batch-dir: exit 2
```

- **无 PASS 路径**：v1 分支 `not_registered` + `Report.verdict=invalid` + exit 2；`--json`
  同；`--scope smoke` 同；`--strict` 同；`--batch-dir` 同。✅
- 文案级偏差：任务说"首行恒打印 REGISTRATION"，实际首行是
  `check_token_gates: scope=...`，REGISTRATION 是第 2 行（`INV034` 第 3 行）。不影响退出码。
- **v1 分支仍把 A1 标 N/A、跳过 A2**（15a §9 说 v1 下 A1/A2 可判）；这是低级别偏差，
  不影响"禁判 PASS"的结论。
- **t11 解耦**：逻辑上 checker 读 meta/ledger/schema，登记后**不需要改判定逻辑**；但需要改：
  - `REGISTRATION_NOTE` / `INV034` 文案（代码常量）；
  - `schemas/*.json` 的 `$comment`/status；
  - `tools/assertion_registry.json` 的 `ownership.kind_reviewed_by`；
  - t11 登记清单必须补：`review_prompt_cap`、`call_class` 枚举值、`prompt_manifest`/block kind、
    `tool_read:<path>#<sha256>`、`replay.v1` schema/字段、`A3′.5`、`A1.content.block_sha256`/
    `A1.a/b/c`、`assertion_registry`。当前 F7 只列了 knowledge_supply 子键/call_class/
    prompt_manifest/condition 四键/budget 两键，**不够**。
  - 所以"只改文案与 03 权威表、不改代码"要加限定：**判定逻辑不改**；代码里的登记提示与
    schema 注释/注册表仍要改，且 t11 的登记范围要扩。

## 13. 15a 文档与配对表的当前不一致

- `§5.7.3` 已把 A1 标 ✅（A1.content），但 `§5.7.6` 仍写"已知缺口 A1 的内容级配对
  （TODO-15a-7）"——同一文件自相矛盾；TODO-15a-7 已闭合。
- `§5.7.3` 的 `A2.1` 行写"meter 本身来自外部计量，不是申报"；实现是同一 transcript 的
  `usage.prompt_tokens`（§7），过度声明。
- `§5.7.3` 的 `A5` 行写"本身即内容级/物理级"；§3 的 predictions 经 tool_read 仍 PASS，
  过度声明。
- `§5.7.3` 的 `A4.3/A4.4` 行写"外部冻结凭据 + 抽样可重放"；只校验头行 ID，不校验数据行（§8）。
- `§5.7.3` 的 `A3′.4` 行写"调用类别不可由申报伪造：decision 计数必须为 0/正"；对 F 已由
  A3′.5 replay 补强，对 R 仍只是计数（§9）。
- `A3′.3` 的"物理不可达"与 `07 §2.4 E3/M6`（cwd 外 `cat` 正常、读不受限）矛盾；A3′.3 是
  **副本检测**，不是不可达。15a 应改措辞，并把读白名单/tool_read 审计写成真正的锁。

## 14. 建议修复优先级（给 captain / t8 / t11）

1. **P0**：`A3′.3` 读 `tool_read` 的 path/hash，命中 non-injected ref → FAIL；`A3′.2`/`A3.a`
   把 tool_read 的非 common 知识计入；这是 §2 的 blocker。
2. **P0**：`A5` 扫 `prompt_manifest.blocks[].source`（predictions/splits）——§3。
3. **P0**：`A3′.3` 的"删输入"：ref ↔ ledger 非共同项双向对账；`ref.path` 不可解析 FAIL；
   `roles/<role>` 缺失 FAIL；cwd 扫描 0 文件 FAIL——§5。
4. **P1**：`A3′.3(c)` 改**滑窗 n-gram（规范化两侧）+ 覆盖率阈值**，并明确"不抗同义改写/
   base64"；同时保留读白名单作为真正的锁；移除 >512KB 跳过、64 needle 上限（或按覆盖率）。
5. **P1**：`representation` 跨臂比较/绑 `input_digest`——§6。
6. **P1**：`A2.1`/`A3′.1` 的 meter 独立性（provider usage 证据或 limitations）——§7。
7. **P1**：`A4.3` 校验 demo 数据行（row hashes / source_trial_id 内容绑定）——§8。
8. **P2**：`A3′.5` 扩展到 R；`A3′.4` 的 R 缺口在注册表/15a 标出——§9。
9. **P2**：注册表诚实性：A5/A2.x 的 `kind`、`paired_with` 的对象相关性、`kind_reviewed_by`，
   以及 A1 测试的"唯一失败"断言——§4/§10。
10. **P2**：15a §5.7.6/§5.7.3 的过时与过度声明；t11 登记范围扩展——§12/§13。

## 15. 复跑命令

```bash
cd /home/argonaut/WeeklyRepo
uv run pytest -q                                  # 当前全绿
uv run python tools/check_token_gates.py --check-assertion-registry

uv run python tools/selfcheck/t12_probe/probe_c.py              # §1（8 种构造）
uv run python tools/selfcheck/t12_probe/probe_shingle_eval.py   # §1.2（32/16/8 vs n-gram）
uv run python tools/selfcheck/t12_probe/probe_channels.py       # §2/§6（tool_read / representation）
uv run python tools/selfcheck/t12_probe/probe_pairing.py        # §3/§7（A5 / shared meter / wrap）
uv run python tools/selfcheck/t12_probe/probe_a1_claims.py      # §4（唯一性）
uv run python tools/selfcheck/t12_probe/probe_a1_collude.py     # §4（共谋）
uv run python tools/selfcheck/t12_probe/probe_delete.py         # §5（删输入）
uv run python tools/selfcheck/t12_probe/probe_a4.py             # §8（demo 数据行）
uv run python tools/selfcheck/t12_probe/probe_tau.py            # §11（容差上界）
uv run python tools/selfcheck/t12_probe/probe_v1.py             # §12（v1）
uv run python tools/selfcheck/t12_probe/probe_registry.py       # §10（注册表）
```

`results/` 下是本次运行的输出（`probe_*.out`）。

---

## 16. 附：快照说明

- 本报告的攻击结果在 `tools/check_token_gates.py` sha256 `35e658ce054d`（16:53:22）上复跑；
  t8 作者仍在改动（16:51–16:53 曾出现 `run_checks` `UnboundLocalError` 的中间态，随后恢复
  全绿）。若后续改动继续，**请以 `results/` 的命令重跑**；结构性 bypass（tool_read/
  representation/delete-input/A5/shared-meter）预计不会因文案修正自动消失。
- `15a` 当前 1055 行（sha `47ef07e5107d`）；`05`/`12a` 等未在本报告重新审。
