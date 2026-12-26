# t16 · 4 个 false-pass 的修前/修后实测对照

> **修前版本** = `git show 82bf73f:tools/check_registry.py`（t16 改动前的最后一次提交）。
> **修后版本** = 工作树的 `tools/check_registry.py`。
> **夹具** = `python tools/selfcheck/t16_probe/make_fixtures.py --out /tmp/t16probe`：
> 一个**完整** registry（3 名被试、全部材料字段、`label_maps/ds-ok.yaml`、license 已核实），
> 因此每个变体只注入**一个** false-pass，不会被示例 registry 的其它 null 掩盖。

## 复跑命令

```bash
uv run python tools/selfcheck/t16_probe/make_fixtures.py --out /tmp/t16probe
git show 82bf73f:tools/check_registry.py > /tmp/t16probe/check_registry_before.py

# 正例（两个工具都应 exit 0）
uv run python /tmp/t16probe/check_registry_before.py /tmp/t16probe/data/registry.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json
uv run python tools/check_registry.py /tmp/t16probe/data/registry.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json \
    --observed-n-subjects '{"ds-ok": 3}'

# 假 pass ①：n_subjects=999（全部记录一致，绕过 L22③）
uv run python /tmp/t16probe/check_registry_before.py /tmp/t16probe/data/m1_n_subjects_999.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json
uv run python tools/check_registry.py /tmp/t16probe/data/m1_n_subjects_999.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json \
    --observed-n-subjects '{"ds-ok": 3}'

# 假 pass ②：min_trials_per_class=999 且不给 --observed-min-trials
uv run python /tmp/t16probe/check_registry_before.py /tmp/t16probe/data/m2_min_trials_999.yaml --main-analysis
uv run python tools/check_registry.py /tmp/t16probe/data/m2_min_trials_999.yaml --main-analysis

# 假 pass ③：label_maps/ds-ok.yaml 不存在
uv run python /tmp/t16probe/check_registry_before.py /tmp/t16probe/m3_nolabel/data/registry.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json
uv run python tools/check_registry.py /tmp/t16probe/m3_nolabel/data/registry.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json \
    --observed-n-subjects '{"ds-ok": 3}'

# 假 pass ④：time_boundary=2026-02 但 r2 未升版/README §4 未登记
uv run python /tmp/t16probe/check_registry_before.py /tmp/t16probe/data/m4_time_boundary.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json
uv run python tools/check_registry.py /tmp/t16probe/data/m4_time_boundary.yaml \
    --main-analysis --observed-min-trials /tmp/t16probe/observed_min.json \
    --observed-n-subjects '{"ds-ok": 3}'
```

## 实测结果

| # | 变体 | 修前 | 修后 | 修后拒绝依据 |
|---|---|---|---|---|
| 正例 | 完整 registry + 实测证据 | **exit 0** `-> PASS` | **exit 0** `-> PASS` | 无（不得过度拒绝） |
| ① | `n_subjects=999`（3 条记录一致） | **exit 0** `-> PASS` | **exit 1** `-> FAIL` | `subject_count_mismatch`（L25①：999 ≠ `--observed-n-subjects` 3；完整注册时则对去重 `subject_id` 数） |
| ② | `min_trials_per_class=999`，不给实测 | **exit 0** `-> PASS` | **exit 1** `-> FAIL` | `observed_missing`（L24① 未核实 ⇒ 不得进主分析）+ `feasible_main_analysis` |
| ③ | `label_maps/ds-ok.yaml` 缺失 | **exit 0** `-> PASS`（仅 1 warning） | **exit 1** `-> FAIL` | `label_map_unverified`（L23① 主分析 ERROR；结构模式 = UNVERIFIED） |
| ④ | `time_boundary=2026-02`（r2，README 未登记） | **exit 0** `-> PASS` | **exit 1** `-> FAIL` | `time_boundary_version_not_registered`（L27④；另 `time_boundary_change_unverified` 的 UNVERIFIED 警告） |

**结论**：四个 false-pass 全部从 `exit 0` 变为 `exit 1`；正例仍为 `exit 0`。
另：完整 registry 在**缺实测证据**时，结构模式输出 `-> UNVERIFIED`（不再 `PASS`），`--main-analysis` 则 `FAIL`——
与 `05 §5.3` 的 b 类处置一致。
