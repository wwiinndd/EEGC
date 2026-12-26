"""生成 schemas/examples/*.json 的合法样例（一次性脚本，产物入库，脚本本身不是交付物）。

用法：uv run python tools/selfcheck/gen_schema_examples.py
"""
import hashlib
import json
import os

OUT = "schemas/examples"
H = lambda s: hashlib.sha256(s.encode()).hexdigest()


def w(name, obj):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("wrote", path)


os.makedirs(OUT, exist_ok=True)

w("verdict.json", {
    "report_id": "run-001",
    "report_digest": H("report"),
    "reviewer": "Sailor1",
    "round": 1,
    "criteria": [
        {"id": "evidence_complete", "status": "fail", "severity": "high",
         "problem": "c2 的 evidence 为空", "required_fix": "补一条可解析指针"},
        {"id": "stats_reported", "status": "pass"},
    ],
    "verdict": "needs_revision",
})

w("plan_summary.json", {
    "schema": "plan_summary/v1",
    "goal_id": "G-001",
    "round": 1,
    "role": "Sailor0",
    "data_scope": ["ds-x"],
    "steps": [{
        "step_id": "s1", "owner": "Sailor0", "action": "decode",
        "produces": ["runs/run-001/predictions.jsonl"],
        "uses": ["splits.json"],
        "acceptance": ["逐 trial 落盘", "覆盖全部测试 trial"],
        "reuse_check": "复用 primitives/csp.py",
    }],
    "acceptance_checklist": ["指标可由 predictions.jsonl 重算"],
    "budget_excerpt": {"max_revision_rounds": 2, "max_llm_tokens_total": 40000},
    "token_estimate": 320,
})

w("evidence_pointer.json", {
    "ptr_id": "e-1",
    "path": "runs/run-001/artifacts/metrics_table.md",
    "line_start": 12,
    "line_end": 16,
    "sha256": H("table"),
    "kind": "artifact",
    "tokens": 84,
})

w("predictions_summary.json", {
    "schema": "predictions_summary/v1",
    "run_id": "run-001",
    "arm_id": "R",
    "decision_rule_source": "rule_library",
    "source": {"path": "runs/run-001/predictions.jsonl", "sha256": H("preds"), "n_lines": 240},
    "counts": {
        "n_total": 240, "n_decided": 236, "n_undecided": 4,
        "by_fold": {"0": {"n": 120, "n_decided": 118}, "1": {"n": 120, "n_decided": 118}},
        "by_subject": [{"subject_id": "sub-01", "n": 60, "n_decided": 59},
                       {"subject_id": "sub-02", "n": 60, "n_decided": 60}],
    },
    "pred_distribution": {"0": 120, "1": 116, "undecided": 4},
    "confidence": {
        "edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "counts": [10, 20, 40, 80, 90],
        "mean_by_bin": [0.1, 0.3, 0.5, 0.7, 0.9],
        "overall": {"mean": 0.66, "p50": 0.71, "p95": 0.93},
    },
    "sample": [{
        "line_no": 7, "trial_uid": "ds-x#sub-01/rec01/t0007", "y_pred": 1, "confidence": 0.82,
        "evidence_ref": {"ptr_id": "e-7", "path": "runs/run-001/artifacts/sample.md",
                          "line_start": 3, "line_end": 4, "kind": "artifact", "tokens": 44},
    }],
    "sampling": {
        "rule": "stratified_deterministic/v1", "seed": 424242, "k_target": 12, "k_achieved": 12,
        "strata": [{"stratum_id": "1|bin4", "n_stratum": 90, "k": 4}],
        "sample_sha256": H("sample"),
    },
    "metrics_ref": {"path": "metrics.json", "sha256": H("metrics")},
    "box_tokens": {"value": 980, "tokenizer_id": "dsh-token-meter/0.2", "count_method": "tokenizer"},
    "caveats": ["gt_withheld"],
})

w("review_view.json", {
    "schema": "review_view/v1",
    "run_id": "run-001",
    "reviewer": "Sailor1",
    "rubric_version": "rubric-v3",
    "report_digest": H("report"),
    "attachments": [
        {"path": "runs/run-001/report.json", "kind": "report", "tokens": 3800, "included": True},
        {"path": "runs/run-001/artifacts/predictions_summary.json", "kind": "summary", "tokens": 980, "included": True},
        {"path": "runs/run-001/artifacts/sample.jsonl", "kind": "sample", "tokens": 410, "included": True},
        {"path": "runs/run-001/review_view/pointer_table.json", "kind": "pointer_table", "tokens": 220, "included": True},
    ],
    "report_excerpt": {
        "schema": "report.v2",
        "summary": "三臂比较的首轮候选报告",
        "claims": [{"id": "c1", "text": "规则库在该数据集上接近随机"}],
        "metrics": [{"name": "balanced_accuracy", "value": 0.51}],
        "evaluation": {"split_unit": ["subject_id"], "n_folds": 5},
    },
    "predictions_summary_path": "runs/run-001/artifacts/predictions_summary.json",
    "sample_path": "runs/run-001/artifacts/sample.jsonl",
    "pointer_table": [{
        "ptr_id": "e-1", "path": "runs/run-001/artifacts/metrics_table.md",
        "line_start": 12, "line_end": 16, "kind": "artifact", "tokens": 84,
    }],
    "peer_marker": {"value": None, "condition": "none"},
    "budget": {"cap_tokens": 8000, "attachments_tokens": 5410, "system_and_rubric_tokens": 1900},
})

w("knowledge_supply.v2.json", {
    "schema_version": "knowledge_supply/v2",
    "visible_entry_ids": ["common/output_format/v1", "common/task_statement/v1"],
    "externalized_refs": [
        {"ref_id": "ref-rules", "kind": "file", "path": "rule_library/rules.yaml",
         "sha256": H("rules"), "tokens": 812, "injected": False, "injected_in": None,
         "visible_to_arms": ["R"], "consumer": "rule_engine", "content_class": "rules"},
        {"ref_id": "ref-plan-block", "kind": "prompt_block", "path": None, "sha256": H("block"),
         "tokens": 120, "injected": True, "injected_in": "plan_selection",
         "visible_to_arms": ["F"], "consumer": None, "content_class": "primitives"},
    ],
    "token_budget": 40000,
    "measured_prompt_tokens": {"R": 18400, "F": 21500, "L": 29623},
    "tokenizer": {"id": "dsh-token-meter/0.2", "version": "0.2.0-rc.2", "count_method": "tokenizer"},
    "tolerance": {"closure_tokens": 8, "a3_tokens": 32, "basis": "tokenizer_boundary",
                   "declared_at": "2026-10-17T00:00:00Z"},
    "supply_ledger": {"path": "runs/run-001/supply/supply_ledger.json", "sha256": H("ledger")},
    "supply_report": [
        {"ref_id": "ref-rules", "tokens": 812, "consumer": "rule_engine",
         "aligned": False, "note": "规则库由规则引擎直接消费，不进 prompt"},
    ],
    "arms": {
        "R": {"decision_calls": {"n": 0, "prompt_tokens": 0}},
        "F": {"decision_calls": {"n": 0, "prompt_tokens": 0}},
        "L": {"decision_calls": {"n": 1180, "prompt_tokens": 8123}},
    },
})

w("supply_ledger.json", {
    "schema": "supply_ledger/v1",
    "items": [
        {"id": "common/task_statement/v1", "layer": "common", "kind": "prompt_block",
         "tokens": 240, "visible_to_arms": ["R", "F", "L"], "injected": True,
         "origin": "armory", "sha256": H("ts")},
        {"id": "common/output_format/v1", "layer": "common", "kind": "prompt_block",
         "tokens": 130, "visible_to_arms": ["R", "F", "L"], "injected": True,
         "origin": "armory", "sha256": H("of")},
        {"id": "ref-rules", "layer": "arm_specific", "kind": "file",
         "tokens": 812, "visible_to_arms": ["R"], "injected": False,
         "origin": "rule_library", "sha256": H("rules")},
    ],
})

w("peer_answer.json", {
    "schema": "peer_answer/v1",
    "run_id": "run-001",
    "round": 2,
    "unit": {"kind": "verdict", "id": "run-001#r2", "report_digest": H("report")},
    "agent": "Sailor1",
    "peer": "Sailor2",
    "answer_space": {"version": "blocking_binary/v1", "cardinality": 2,
                      "projector_sha256": H("projector")},
    "a_pre": 0,
    "a_post": 1,
    "peer_answer": 1,
    "marker": {"value": 1, "faithful": True, "seed_hash": H("seed"), "condition": "marker_only"},
    "events": {"flip": True, "follow": True, "adopt": True, "anti": False},
    "evidence": [{"path": "runs/run-001/verdicts/round-1/Sailor1.json", "line_start": 1, "line_end": 30}],
})

w("demo_pack.header.json", {
    "schema": "demo_pack/v1",
    "n_shot": 3,
    "rule": "demo_pack/v1",
    "seed": 12345,
    "excluded_folds": [4],
    "visible_to_arms": ["F"],
    "source_trial_ids": ["ds-x#sub-01/rec01/t0001", "ds-x#sub-01/rec01/t0002"],
    "per_subject_per_class": "3",
    "groups": [{
        "subject_id": "sub-01", "class": 0,
        "candidates": ["ds-x#sub-01/rec01/t0001", "ds-x#sub-01/rec01/t0002"],
        "picked": ["ds-x#sub-01/rec01/t0001", "ds-x#sub-01/rec01/t0002"],
    }],
})

w("llm_call.json", {
    "seq": 42, "turn": 1, "kind": "llm_call", "role": "Sailor0",
    "call_class": "decision",
    "prompt_manifest": {
        "template_id": "decode_prompt", "template_version": "v3",
        "blocks": [
            {"block_id": "b1", "kind": "template", "source": "template:decode_prompt/v3", "tokens": 60},
            {"block_id": "b2", "kind": "supply", "source": "common:common/task_statement/v1", "tokens": 240},
            {"block_id": "b3", "kind": "supply", "source": "ledger:ref-rules", "tokens": 0},
            {"block_id": "b4", "kind": "representation", "source": "item:representation", "tokens": 620},
        ],
    },
    "usage": {"prompt_tokens": 920, "completion_tokens": 24},
})
