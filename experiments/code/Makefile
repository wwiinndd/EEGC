PYTHON ?= python3
ANALYSIS_PYTHON ?= .venv-analysis/bin/python
SUBSET ?= data/subsets/smoke-bnci2014-004-s3.json

.PHONY: verify-min verify-predictions verify-notes verify-state verify-assets verify-plugin-env verify-plugin-run verify-runs dl-env-check verify-space verify-label-budget verify-test-label-policy verify-final-numbers verify-figures verify-session-traces run-timings verify-run-timings verify-arm-d-metrics arm-d-metrics verify-arm-t-metrics arm-t-metrics timed install-hooks corpus-index cost cost-live plugin-test smoke-s1 session-traces help

help:
	@echo "make dl-env-check                    # DL 域自检（torch/CUDA/braindecode/权重逐位/前向 shape）"
	@echo "make verify-min [RUN=runs/<run_id>]  # subset + tool_mode + predictions 最小门禁（SKIP 不算失败）"
	@echo "make verify-predictions [ALL=1]       # 结果级 run 必须有逐 trial 预测（INV-032；缺=失败）"
	@echo "make verify-notes                     # notes/ 每份笔记都必须在 notes/INDEX.md 登记"
	@echo "make verify-runs                      # runs/ 每个目录都必须在 runs/INDEX.md 登记"
	@echo "make verify-test-label-policy         # INV-035：禁止新 run 使用 E4 / 测试标签进入决策"
	@echo "make final-numbers                    # 校验 metrics/final_numbers.yaml 并重写 md"
	@echo "make verify-final-numbers             # 只校验最终数字登记"
	@echo "make verify-arm-t-metrics            # 臂 T 台账校验 + 可读版最新"
	@echo "make arm-t-metrics                   # 重写臂 T 台账可读版"
	@echo "make verify-head-space              # 臂 T 的 spaces/head/*.yaml 校验"
	@echo "make verify-remote-policy           # 远程规则文件自检（不连服务器）"
	@echo "make remote-preflight               # 连服务器逐条实测（需先填 host）"
	@echo "make verify-arm-d-metrics             # 校验臂 D 台账 + 可读版是否最新（metrics/arm_d_representation.*）"
	@echo "make arm-d-metrics                    # 重写臂 D 台账可读版 .md（改完 yaml 后跑）"
	@echo "make verify-figures                   # 数字/来源比图新就必须重建 figures/（figures_build.py）"
	@echo "make verify-space                     # spaces/*.yaml 合法；global hash 与 primitives.manifest 一致"
	@echo "make verify-state                     # O-x/T-xxx/TODO 状态同步（19-state-sync）"
	@echo "make verify-assets                    # asset_bundle/v1 示例的 schema/hash 校验"
	@echo "make verify-plugin-env                # dsh-env 清单：版本/patch/prompt/插件包 hash"
	@echo "make verify-plugin-run RUN=runs/<id> [STRICT=1]  # 插件版 run 目录契约（meta/transcript/usage）"
	@echo "make run-timings                      # 回填每个 run 的 timing.json（墙钟 + 时间线）"
	@echo "make verify-run-timings               # 门禁：每个 run 都有自洽的 timing.json；新 run 必须精确计时"
	@echo "make timed RUN=runs/<id> CMD='...'    # 跑新实验：自动 start/finish + run.log + 精确墙钟"
	@echo "make install-hooks                    # 启用 githooks/（pre-commit 会跑 verify-run-timings）"
	@echo "make session-traces                   # 聚合 DSH 会话 → data/session_traces/{manifest,metrics}.jsonl"
	@echo "make verify-session-traces            # 会话遥测 manifest/metrics 与文件 hash、目录覆盖一致"
	@echo "make corpus-index                     # 为 corpus/raw 的 PDF 建离线文本索引"
	@echo "make cost [RUNS=runs]                 # 按 run 汇总墙钟/预测/失败/LLM 开销"
	@echo "make cost-live RUN=runs/<id> [PEAK=1] [PRICING=offpeak|peak|auto] # L 运行时 tokens / 估算费用（默认 off-peak）"
	@echo "make plugin-test                      # plugins/ 的 Node 单测"
	@echo "make smoke-s1                         # 跑 S1 的 F-ref 冒烟（新 run 目录）"

dl-env-check:
	@test -x .venv-dl/bin/python || { echo "缺 .venv-dl：先 uv sync --project dl-env（UV_PROJECT_ENVIRONMENT=\$$PWD/.venv-dl）" >&2; exit 2; }
	.venv-dl/bin/python tools/dl_env_check.py

verify-min:
	$(PYTHON) tools/check_min_gate.py --subset $(SUBSET) $(if $(RUN),--run $(RUN),)

verify-predictions:
	$(PYTHON) tools/check_predictions_gate.py --runs runs $(if $(ALL),--all,)

verify-label-budget:
	python3 tools/check_label_budget.py --runs runs

verify-notes:
	$(PYTHON) tools/check_notes_index.py --notes-dir notes --index notes/INDEX.md

verify-state:
	$(PYTHON) tools/check_state_sync.py

verify-assets:
	$(PYTHON) tools/resolve_state.py validate --manifest schemas/examples/asset_bundle.v1.example.yaml --strict

verify-plugin-env:
	$(PYTHON) tools/check_plugin_env.py

verify-runs:
	$(PYTHON) tools/check_runs_index.py --runs runs --index runs/INDEX.md

verify-test-label-policy:
	$(PYTHON) tools/check_test_label_policy.py --runs runs

final-numbers:
	$(PYTHON) tools/build_final_numbers.py

verify-head-space:
	$(PYTHON) tools/check_head_space.py

verify-arm-t-metrics:
	$(PYTHON) tools/check_arm_d_metrics.py --registry metrics/arm_t_tuning.yaml --schema arm_t_metrics/v1 --representations handcrafted_ref,frozen_ref,cbramod_t0,labram_t0,cbramod_t1,labram_t1,fusion_bp_t0,cbramod_t2 --check-md

arm-t-metrics:
	$(PYTHON) tools/check_arm_d_metrics.py --registry metrics/arm_t_tuning.yaml --schema arm_t_metrics/v1 --representations handcrafted_ref,frozen_ref,cbramod_t0,labram_t0,cbramod_t1,labram_t1,fusion_bp_t0,cbramod_t2 --write-md

verify-remote-policy:
	$(PYTHON) tools/check_remote_policy.py

remote-preflight:
	$(PYTHON) tools/remote_preflight.py

head-template-check:
	.venv-dl/bin/python -m pytest -q experiments/EXP-210-arm-t-tuning/heads 2>/dev/null || echo "WARN 尚无 experiments/EXP-210-arm-t-tuning/heads 测试（模板审核闸在人工 review 后启用）"

verify-arm-d-metrics:
	$(PYTHON) tools/check_arm_d_metrics.py --check-md

arm-d-metrics:
	$(PYTHON) tools/check_arm_d_metrics.py --write-md

verify-final-numbers:
	$(PYTHON) tools/build_final_numbers.py --check

verify-figures:
	$(PYTHON) tools/check_figures_sync.py

verify-space:
	.venv-analysis/bin/python tools/check_space.py

verify-plugin-run:
	@test -n "$(RUN)" || { echo "需要 RUN=runs/<run_id>" >&2; exit 2; }
	$(PYTHON) tools/check_plugin_run.py --run $(RUN) $(if $(STRICT),--strict,)

run-timings:
	$(PYTHON) tools/run_timing.py backfill
	$(PYTHON) tools/run_timing.py report --md runs/TIMINGS.md

verify-run-timings:
	$(PYTHON) tools/run_timing.py check

# 新实验统一入口：自动记开始/结束时间、墙钟，stdout/stderr 落到 runs/<id>/run.log
timed:
	@test -n "$(RUN)" || { echo "需要 RUN=runs/<run_id>" >&2; exit 2; }
	@test -n "$(CMD)" || { echo "需要 CMD='<命令>'" >&2; exit 2; }
	@RUN="$(RUN)" CMD="$(CMD)" $(PYTHON) tools/run_timing.py exec --run "$$RUN" -- sh -c "$$CMD"

install-hooks:
	git config core.hooksPath githooks
	@echo "已启用 githooks/：pre-commit 会执行 make verify-run-timings"

session-traces:
	$(PYTHON) tools/session_metrics.py --out data/session_traces

verify-session-traces:
	$(PYTHON) tools/check_session_traces.py --out data/session_traces

corpus-index:
	$(PYTHON) tools/build_corpus_index.py --corpus corpus --out corpus/index

cost:
	$(PYTHON) tools/cost_report.py --runs $(if $(RUNS),$(RUNS),runs)

cost-live:
	@test -n "$(RUN)" || { echo "需要 RUN=runs/<run_id>" >&2; exit 2; }
	$(PYTHON) tools/cost_live.py --run $(RUN) $(if $(PRICING),--pricing $(PRICING),$(if $(PEAK),--peak,))

plugin-test:
	cd plugins && pnpm test

smoke-s1:
	$(ANALYSIS_PYTHON) pipelines/arm_f_ref.py --out runs/s1-f-ref-$$(date +%Y%m%d-%H%M%S)
