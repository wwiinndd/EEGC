#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_plugin_run.py — 校验 `@analagent/core` 产出的 run 目录契约。

用法：
    python3 tools/check_plugin_run.py --run runs/<run_id>
    python3 tools/check_plugin_run.py --run runs/<run_id> --strict

退出码：0 = 通过；1 = 校验失败；2 = 输入/环境错误。

检查的是插件版 experiment runner 的可审计最小集（不是科学指标门禁）：
meta 必填字段、transcript 只追加语义、prompt/response 落盘、prompt hash、
每个角色会话 id 与 usage、metrics 与 meta 的一致性；有 `vote` step 时校验
`reviewers_invoked`、verdict 文件与 `report_digest`；有 `revision` 时校验轮次、findings 与超限标记。

`--strict` 额外要求 session 日志仍在、dsh 版本已记录、行为 completed。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - 根环境应装 jsonschema
    Draft202012Validator = None

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

ROOT = Path(__file__).resolve().parents[1]

USAGE_KEYS = [
    "input_tokens", "output_tokens", "cache_read_tokens",
    "cache_write_tokens", "total_tokens", "llm_calls",
]
REQUIRED_META = [
    "schema", "run_id", "experiment_id", "status", "created_at", "model",
    "steps", "roles", "failures", "wall_clock_s",
]
REQUIRED_ROLE = [
    "role", "cwd", "prompt_path", "response_path", "session_id", "usage", "tool_calls",
]


def read_json(path: Path, errors: list[str], label: str):
    if not path.is_file():
        errors.append(f"缺少 {label}: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"{label} 不是合法 JSON: {exc}")
        return None


def check_usage(usage, where: str, errors: list[str]) -> None:
    if not isinstance(usage, dict):
        errors.append(f"{where}: usage 不是对象")
        return
    for key in USAGE_KEYS:
        if not isinstance(usage.get(key), int):
            errors.append(f"{where}: usage.{key} 缺失或不是整数")


def check_prompt_hash(run_dir: Path, role: dict, errors: list[str]) -> None:
    expected = role.get("prompt_sha256")
    prompt_path = run_dir / str(role.get("prompt_path", ""))
    if not expected:
        errors.append(f"{role.get('role')}: 缺 prompt_sha256")
        return
    if not prompt_path.is_file():
        errors.append(f"{role.get('role')}: prompt 文件不存在 {prompt_path}")
        return
    actual = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    if actual != expected:
        errors.append(f"{role.get('role')}: prompt_sha256 与落盘 prompt 不一致")


def check_transcript(run_dir: Path, errors: list[str]) -> int:
    path = run_dir / "transcript.jsonl"
    if not path.is_file():
        errors.append("缺少 transcript.jsonl")
        return 0
    seqs = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"transcript.jsonl:{lineno} 不是合法 JSON: {exc}")
            continue
        if not isinstance(row.get("seq"), int):
            errors.append(f"transcript.jsonl:{lineno} 缺整数 seq")
            continue
        seqs.append(row["seq"])
    if seqs != list(range(len(seqs))):
        errors.append(f"transcript.jsonl seq 不是从 0 连续递增: {seqs[:10]}...")
    if not seqs:
        errors.append("transcript.jsonl 为空")
    return len(seqs)


def check_vote(run_dir: Path, meta: dict, metrics: dict, roles: list, errors: list[str]) -> None:
    vote = meta.get("vote")
    if vote is None:
        return
    if not isinstance(vote, dict):
        errors.append("meta.vote 必须是对象")
        return
    if vote.get("schema") != "analagent/vote/v1":
        errors.append(f"meta.vote.schema 非法: {vote.get('schema')!r}")
    if vote.get("run_id") != meta.get("run_id"):
        errors.append("meta.vote.run_id 与 meta.run_id 不一致")
    if not isinstance(vote.get("round"), int) or vote["round"] < 1:
        errors.append("meta.vote.round 必须是正整数")
    if not isinstance(vote.get("passed"), bool):
        errors.append("meta.vote.passed 必须是布尔值")
    reviewers = vote.get("reviewers") or vote.get("verdicts") or []
    if not isinstance(reviewers, list) or not reviewers:
        errors.append("meta.vote 缺 reviewers/verdicts")
    invoked = meta.get("reviewers_invoked")
    if not isinstance(invoked, list) or not invoked:
        errors.append("meta.reviewers_invoked 缺失或为空（INV-007）")
    else:
        for reviewer in invoked:
            if not any(str(r.get("role", "")).lower() == str(reviewer).lower() for r in roles):
                errors.append(f"meta.reviewers_invoked 中的 {reviewer} 不在 meta.roles")
    if not isinstance(vote.get("pass_count"), int):
        errors.append("meta.vote.pass_count 必须是整数")
    report_digest = vote.get("report_digest")
    if report_digest is not None and len(str(report_digest)) != 64:
        errors.append("meta.vote.report_digest 长度非法")
    report_file = vote.get("report_file")
    if report_file and report_digest:
        p = run_dir / str(report_file)
        if not p.is_file():
            errors.append(f"meta.vote.report_file 不存在: {report_file}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != report_digest:
            errors.append("meta.vote.report_digest 与 report_file 不一致")
    for item in vote.get("verdict_files") or []:
        if not isinstance(item, dict) or not item.get("path"):
            errors.append("meta.vote.verdict_files[] 缺 path")
            continue
        p = run_dir / str(item["path"])
        if not p.is_file():
            errors.append(f"verdict 文件不存在: {item['path']}")
            continue
        try:
            verdict = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"verdict 文件不是合法 JSON: {item['path']}: {exc}")
            continue
        if verdict.get("reviewer") != item.get("reviewer"):
            errors.append(f"verdict.reviewer 与 vote.verdict_files 不一致: {item['path']}")
        if meta.get("goal") or meta.get("report"):
            validate_schema(p, ROOT / "schemas" / "verdict.schema.json", f"verdict {item['path']}", errors)
    vote_steps = [step for step in (meta.get("steps") or []) if step.get("kind") == "vote"]
    if metrics.get("n_vote_steps") != len(vote_steps):
        errors.append("metrics.n_vote_steps 与 meta.steps 中 vote 数量不一致")
    if metrics.get("vote_passed") != vote.get("passed"):
        errors.append("metrics.vote_passed 与 meta.vote.passed 不一致")



def check_revision(meta: dict, metrics: dict, run_dir: Path, errors: list[str]) -> None:
    revision = meta.get("revision")
    if revision is None:
        return
    if not isinstance(revision, dict):
        errors.append("meta.revision 必须是对象")
        return
    max_rounds = revision.get("max_revision_rounds")
    if not isinstance(max_rounds, int) or max_rounds < 0:
        errors.append("meta.revision.max_revision_rounds 必须是非负整数")
    if not isinstance(revision.get("exhausted"), bool):
        errors.append("meta.revision.exhausted 必须是布尔值")
    rounds = revision.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        # 没有 vote 的 command-only/role-only run 不适用 revision；允许空数组。
        if meta.get("vote") is None:
            return
        errors.append("meta.revision.rounds 必须是非空数组")
        rounds = []
    for item in rounds:
        if not isinstance(item, dict) or not isinstance(item.get("round"), int) or not isinstance(item.get("passed"), bool):
            errors.append("meta.revision.rounds[] 需要 round/passed")
    if isinstance(revision.get("n_revisions"), int):
        if revision["n_revisions"] != max(0, len(rounds) - 1):
            errors.append("meta.revision.n_revisions 与 rounds 数量不一致")
    else:
        errors.append("meta.revision.n_revisions 必须是整数")
    for item in revision.get("findings") or []:
        if not isinstance(item, dict) or not item.get("path"):
            errors.append("meta.revision.findings[] 缺 path")
            continue
        if not (run_dir / str(item["path"])).is_file():
            errors.append(f"findings 文件不存在: {item['path']}")
    gate = meta.get("gate")
    if gate is not None:
        if gate.get("passed") != (meta.get("vote") or {}).get("passed"):
            errors.append("meta.gate.passed 与 meta.vote.passed 不一致")
        if gate.get("exhausted") != revision.get("exhausted"):
            errors.append("meta.gate.exhausted 与 meta.revision.exhausted 不一致")
        if gate.get("max_revision_rounds") != max_rounds:
            errors.append("meta.gate.max_revision_rounds 与 revision 不一致")
        if gate.get("review_rounds") != len(rounds):
            errors.append("meta.gate.review_rounds 与 revision.rounds 数量不一致")
    if metrics.get("n_revision_rounds") != revision.get("n_revisions"):
        errors.append("metrics.n_revision_rounds 与 meta.revision.n_revisions 不一致")
    if metrics.get("revision_exhausted") != revision.get("exhausted"):
        errors.append("metrics.revision_exhausted 与 meta.revision.exhausted 不一致")
    if gate is not None and metrics.get("gate_passed") != gate.get("passed"):
        errors.append("metrics.gate_passed 与 meta.gate.passed 不一致")



def validate_schema(path: Path, schema_path: Path, label: str, errors: list[str], *, yaml_mode: bool = False) -> None:
    if not path.is_file():
        errors.append(f"缺少 {label}: {path}")
        return
    if Draft202012Validator is None:
        errors.append(f"无法校验 {label}: jsonschema 未安装")
        return
    try:
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text) if yaml_mode and yaml is not None else json.loads(text)
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, yaml.YAMLError if yaml else Exception) as exc:
        errors.append(f"{label} 读取/解析失败: {exc}")
        return
    for exc in Draft202012Validator(schema).iter_errors(data):
        errors.append(f"{label} schema: {list(exc.path)} {exc.message}")


def check_report_contracts(run_dir: Path, meta: dict, errors: list[str]) -> None:
    if meta.get("goal_file"):
        run_root = run_dir.parent.parent
        goal_path = run_root / str(meta["goal_file"])
        validate_schema(goal_path, ROOT / "schemas" / "goal.schema.json", "goal", errors, yaml_mode=True)
    plan = meta.get("plan")
    if plan:
        plan_path = run_dir / str(plan.get("path", "plan.json"))
        if plan_path.is_file() and plan.get("sha256"):
            if hashlib.sha256(plan_path.read_bytes()).hexdigest() != plan["sha256"]:
                errors.append("meta.plan.sha256 与 plan 文件不一致")
        validate_schema(plan_path, ROOT / "schemas" / "plan.schema.json", "plan", errors)
    report = meta.get("report")
    if report:
        report_path = run_dir / str(report.get("path", "report.json"))
        if report_path.is_file() and report.get("sha256"):
            if hashlib.sha256(report_path.read_bytes()).hexdigest() != report["sha256"]:
                errors.append("meta.report.sha256 与 report 文件不一致")
        validate_schema(report_path, ROOT / "schemas" / "report.schema.json", "report", errors)
        gate = meta.get("gate") or {}
        signed = meta.get("report_signed")
        if not isinstance(signed, bool):
            errors.append("meta.report_signed 必须是布尔值")
        if gate.get("passed") is True and signed is not True:
            errors.append("投票通过但 report 未签发")
        if gate.get("passed") is False and signed is not False:
            errors.append("投票未通过但 report 被签发")
        signature = run_dir / "report.signature.json"
        if signed:
            if not signature.is_file():
                errors.append("缺少 report.signature.json")
            else:
                try:
                    sig = json.loads(signature.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    errors.append(f"report.signature.json 非法: {exc}")
                else:
                    if report_path.is_file() and sig.get("report_digest") != hashlib.sha256(report_path.read_bytes()).hexdigest():
                        errors.append("report.signature.report_digest 与 report 不一致")
                    if sig.get("signed_by") != "vote":
                        errors.append("report.signature.signed_by 必须是 vote")
            if not (run_dir / "report.md").is_file():
                errors.append("报告已签发但缺少 report.md")
    for role in meta.get("roles") or []:
        view_path = role.get("review_view_path")
        if view_path:
            validate_schema(run_dir / str(view_path), ROOT / "schemas" / "review_view.v1.schema.json",
                            f"review_view {role.get('role')}", errors)



def check(run_dir: Path, *, strict: bool, allow_failed: bool) -> list[str]:
    errors: list[str] = []
    meta = read_json(run_dir / "meta.json", errors, "meta.json")
    metrics = read_json(run_dir / "metrics.json", errors, "metrics.json")
    if meta is None or metrics is None:
        return errors

    for key in REQUIRED_META:
        if key not in meta:
            errors.append(f"meta.json 缺字段 {key}")
    if meta.get("schema") != "analagent/plugin-run/v1":
        errors.append(f"meta.schema 非法: {meta.get('schema')!r}")
    if meta.get("run_id") != run_dir.name:
        errors.append(f"meta.run_id {meta.get('run_id')!r} 与目录名 {run_dir.name!r} 不一致")
    if meta.get("status") != "completed":
        if strict or not allow_failed:
            errors.append(f"meta.status = {meta.get('status')!r}（未完成）")
    if meta.get("status") == "completed" and meta.get("failures"):
        errors.append("meta.status=completed 但 failures 非空")
    if strict and not meta.get("dsh_version"):
        errors.append("strict: meta.dsh_version 缺失")
    if meta.get("tools_mode") != "native":
        errors.append(f"meta.tools_mode = {meta.get('tools_mode')!r}（实验 run 必须 native）")
    if meta.get("permission_mode") != "workspace-write":
        errors.append(f"meta.permission_mode = {meta.get('permission_mode')!r}（必须 workspace-write）")
    model = meta.get("model") or {}
    if not model.get("provider") or not model.get("model"):
        errors.append("meta.model 缺 provider/model")
    if meta.get("arm") is not None:
        arm = meta.get("arm") or {}
        if not arm.get("id"):
            errors.append("meta.arm 缺 id")
        if not arm.get("decision_rule_source"):
            errors.append("meta.arm 缺 decision_rule_source")
    if meta.get("inputs") is not None:
        inputs = meta.get("inputs") or {}
        if not isinstance(inputs.get("files"), dict):
            errors.append("meta.inputs.files 必须是对象")
        if not inputs.get("spec_sha256"):
            errors.append("meta.inputs 缺 spec_sha256")
        for label, item in (inputs.get("files") or {}).items():
            if not isinstance(item, dict) or not item.get("path"):
                errors.append(f"meta.inputs.files.{label} 缺 path")
            elif item.get("sha256") is not None and len(str(item["sha256"])) != 64:
                errors.append(f"meta.inputs.files.{label} sha256 长度非法")

    n_events = check_transcript(run_dir, errors)
    if meta.get("n_events") not in (None, n_events):
        errors.append(f"meta.n_events={meta.get('n_events')} 与实际 transcript 行数 {n_events} 不一致")

    usage_sum = {key: 0 for key in USAGE_KEYS}
    roles = meta.get("roles") or []
    role_steps = [step for step in (meta.get("steps") or []) if step.get("kind") == "role"]
    if not isinstance(roles, list) or (not roles and role_steps):
        errors.append("meta.roles 为空但有 role step")
    for role in roles:
        for key in REQUIRED_ROLE:
            if key not in role:
                errors.append(f"role {role.get('role')}: 缺字段 {key}")
        if not role.get("session_id"):
            errors.append(f"role {role.get('role')}: session_id 为空")
        if role.get("tools_mode") != "native":
            errors.append(f"role {role.get('role')}: tools_mode != native")
        if role.get("permission_mode") != "workspace-write":
            errors.append(f"role {role.get('role')}: permission_mode != workspace-write")
        check_usage(role.get("usage"), f"role {role.get('role')}", errors)
        for key in USAGE_KEYS:
            usage_sum[key] += int((role.get("usage") or {}).get(key, 0) or 0)
        check_prompt_hash(run_dir, role, errors)
        response = read_json(run_dir / str(role.get("response_path", "")), errors,
                             f"role {role.get('role')} response")
        if response is not None:
            if response.get("session_id") != role.get("session_id"):
                errors.append(f"role {role.get('role')}: response.session_id 与 meta 不一致")
            if response.get("final") is None:
                errors.append(f"role {role.get('role')}: response.final 为空")
            if response.get("stopped_by") != "completed":
                errors.append(f"role {role.get('role')}: stopped_by = {response.get('stopped_by')!r}")
        if strict and role.get("session_log_path") and not Path(role["session_log_path"]).exists():
            errors.append(f"role {role.get('role')}: strict 下 session 日志不存在")

    check_vote(run_dir, meta, metrics, roles, errors)
    check_revision(meta, metrics, run_dir, errors)
    check_report_contracts(run_dir, meta, errors)

    for key in USAGE_KEYS:
        if int((meta.get("usage") or {}).get(key, 0) or 0) != usage_sum[key]:
            errors.append(f"meta.usage.{key} 与各 role 之和不一致")
        if int((metrics.get("tokens") or {}).get(key, 0) or 0) != usage_sum[key]:
            errors.append(f"metrics.tokens.{key} 与各 role 之和不一致")

    if metrics.get("run_id") != meta.get("run_id"):
        errors.append("metrics.run_id 与 meta.run_id 不一致")
    if metrics.get("n_steps") != len(meta.get("steps") or []):
        errors.append("metrics.n_steps 与 meta.steps 数量不一致")
    if metrics.get("n_failures") != len(meta.get("failures") or []):
        errors.append("metrics.n_failures 与 meta.failures 数量不一致")
    if metrics.get("wall_clock_s") != meta.get("wall_clock_s"):
        errors.append("metrics.wall_clock_s 与 meta.wall_clock_s 不一致")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="校验 analagent plugin run 目录")
    ap.add_argument("--run", required=True, help="run 目录，例如 runs/<run_id>")
    ap.add_argument("--strict", action="store_true", help="要求 session 日志/版本/完成态")
    args = ap.parse_args(argv)

    run_dir = Path(args.run).resolve()
    if not run_dir.is_dir():
        print(f"输入错误：{run_dir} 不是目录", file=sys.stderr)
        return 2

    errors = check(run_dir, strict=args.strict, allow_failed=False)
    if errors:
        print(f"FAIL: {run_dir}")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"PASS: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
