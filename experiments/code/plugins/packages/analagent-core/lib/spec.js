import { readFileSync } from "node:fs";
import YAML from "yaml";

const STEP_KINDS = new Set(["command", "role", "plan", "report", "vote", "asset"]);
const VOTE_RULES = new Set(["all", "quorum", "any"]);
const SEVERITIES = new Set(["low", "medium", "high", "blocker"]);
const ASSET_REQUIREMENTS = new Set(["tests", "provenance", "license"]);

function stringArray(value, at, errors, { nonEmpty = false } = {}) {
  if (!Array.isArray(value) || (nonEmpty && value.length === 0)) {
    errors.push(`${at} 必须是非空字符串数组`);
    return [];
  }
  const out = [];
  for (const [i, item] of value.entries()) {
    if (typeof item !== "string" || !item) {
      errors.push(`${at}[${i}] 必须是非空字符串`);
      continue;
    }
    out.push(item);
  }
  return out;
}

function checkDependencies(steps, errors) {
  const ids = new Set();
  for (const [i, step] of steps.entries()) {
    if (!step || typeof step !== "object") continue;
    if (!step.id) {
      errors.push(`steps[${i}] 缺 id（DAG/依赖需要稳定 id）`);
      continue;
    }
    if (ids.has(step.id)) errors.push(`steps[${i}] id 重复: ${step.id}`);
    ids.add(step.id);
  }
  const byId = new Map(steps.filter((s) => s.id).map((s) => [s.id, s]));
  for (const [i, step] of steps.entries()) {
    if (!step || typeof step !== "object") continue;
    if (step.depends_on === undefined) continue;
    const deps = stringArray(step.depends_on, `steps[${i}].depends_on`, errors);
    for (const dep of deps) {
      if (dep === step.id) errors.push(`steps[${i}] 不能依赖自身: ${dep}`);
      else if (!byId.has(dep)) errors.push(`steps[${i}] 依赖不存在的 step: ${dep}`);
    }
  }
  // Cycle detection (DFS, tri-state).
  const state = new Map();
  const visit = (id, trail) => {
    if (state.get(id) === "done") return;
    if (state.get(id) === "visiting") {
      errors.push(`依赖环: ${[...trail, id].join(" → ")}`);
      return;
    }
    state.set(id, "visiting");
    for (const dep of byId.get(id)?.depends_on ?? []) {
      if (byId.has(dep)) visit(dep, [...trail, id]);
    }
    state.set(id, "done");
  };
  for (const id of byId.keys()) visit(id, []);
}

export function loadSpec(path) {
  const data = YAML.parse(readFileSync(path, "utf8"));
  const errors = [];
  if (data?.schema !== "analagent/experiment/v1") errors.push("schema 必须是 analagent/experiment/v1");
  if (!data?.id) errors.push("缺 id");
  if (data?.goal_file !== undefined && (typeof data.goal_file !== "string" || !data.goal_file)) {
    errors.push("goal_file 必须是非空路径");
  }
  if (!Array.isArray(data?.steps) || data.steps.length === 0) errors.push("steps 必须非空");
  if (data?.inputs !== undefined) {
    if (!data.inputs || typeof data.inputs !== "object" || Array.isArray(data.inputs)) {
      errors.push("inputs 必须是 label → 路径 的对象");
    } else {
      for (const [label, value] of Object.entries(data.inputs)) {
        if (typeof value !== "string" || !value) errors.push(`inputs.${label} 必须是非空字符串路径`);
      }
    }
  }
  if (data?.arm !== undefined) {
    if (!data.arm || typeof data.arm !== "object") errors.push("arm 必须是对象");
    else {
      if (!data.arm.id) errors.push("arm 缺 id");
      if (!data.arm.decision_rule_source) errors.push("arm 缺 decision_rule_source");
    }
  }
  if (data?.budget?.max_tool_calls !== undefined
      && (!Number.isInteger(data.budget.max_tool_calls) || data.budget.max_tool_calls < 0)) {
    errors.push("budget.max_tool_calls 必须是非负整数");
  }
  if (data?.budget?.max_revision_rounds !== undefined
      && (!Number.isInteger(data.budget.max_revision_rounds) || data.budget.max_revision_rounds < 0)) {
    errors.push("budget.max_revision_rounds 必须是非负整数");
  }
  const steps = Array.isArray(data?.steps) ? data.steps : [];
  for (const [i, s] of steps.entries()) {
    const at = `steps[${i}]`;
    if (!s || typeof s !== "object") { errors.push(`${at} 必须是对象`); continue; }
    if (!s.id) s.id = `${s.kind ?? "step"}-${i + 1}`;
    if (!s.kind) errors.push(`${at} 缺 kind`);
    else if (!STEP_KINDS.has(s.kind)) errors.push(`${at} kind 非法: ${s.kind}`);
    if (s.timeout_ms !== undefined && (!Number.isFinite(s.timeout_ms) || s.timeout_ms <= 0)) {
      errors.push(`${at}.timeout_ms 必须是正数`);
    }
    if (s.kind === "command") {
      if (!s.command) errors.push(`${at} command 缺 command`);
    }
    if (s.kind === "role") {
      if (!s.role) errors.push(`${at} role 缺 role`);
      if (!s.task_file && !s.prompt_file) errors.push(`${at} role 缺 task_file/prompt_file`);
      if (s.context_files !== undefined) stringArray(s.context_files, `${at}.context_files`, errors);
      if (s.expect_files !== undefined) stringArray(s.expect_files, `${at}.expect_files`, errors);
      if (s.review_view !== undefined) {
        if (!s.review_view || typeof s.review_view !== "object" || Array.isArray(s.review_view)) {
          errors.push(`${at}.review_view 必须是对象`);
        } else {
          for (const key of ["report_file", "plan_file"]) {
            if (typeof s.review_view[key] !== "string" || !s.review_view[key]) {
              errors.push(`${at}.review_view.${key} 必须是非空路径`);
            }
          }
        }
      }
    }
    if (s.kind === "plan" || s.kind === "report") {
      if (!s.source) errors.push(`${at} ${s.kind} 缺 source`);
      if (s.output !== undefined && (typeof s.output !== "string" || !s.output)) {
        errors.push(`${at}.output 必须是非空路径`);
      }
      if (s.kind === "report" && s.plan_file !== undefined && (typeof s.plan_file !== "string" || !s.plan_file)) {
        errors.push(`${at}.plan_file 必须是非空路径`);
      }
      if (s.kind === "report" && s.mode !== undefined && !["build", "existing"].includes(s.mode)) {
        errors.push(`${at}.mode 必须是 build 或 existing`);
      }
    }
    if (s.kind === "asset") {
      if (typeof s.source !== "string" || !s.source) errors.push(`${at} asset source 必须是非空路径`);
      if (s.require !== undefined) {
        for (const item of stringArray(s.require, `${at}.require`, errors, { nonEmpty: true })) {
          if (!ASSET_REQUIREMENTS.has(item)) errors.push(`${at}.require 非法: ${item}`);
        }
      }
      if (s.run_test !== undefined && typeof s.run_test !== "boolean") {
        errors.push(`${at}.run_test 必须是布尔值`);
      }
      if (s.output !== undefined && (typeof s.output !== "string" || !s.output)) {
        errors.push(`${at}.output 必须是非空路径`);
      }
      if (s.allowed_trained_on !== undefined) {
        stringArray(s.allowed_trained_on, `${at}.allowed_trained_on`, errors);
      }
      if (s.forbidden_licenses !== undefined) {
        stringArray(s.forbidden_licenses, `${at}.forbidden_licenses`, errors);
      }
    }
    if (s.kind === "vote") {
      if (s.role !== undefined) errors.push(`${at} vote 不应有 role`);
      const reviewers = stringArray(s.reviewers, `${at}.reviewers`, errors, { nonEmpty: true });
      if (new Set(reviewers).size !== reviewers.length) errors.push(`${at}.reviewers 不能重复`);
      if (s.rule !== undefined && !VOTE_RULES.has(s.rule)) errors.push(`${at}.rule 非法: ${s.rule}`);
      const rule = s.rule ?? "all";
      if (s.quorum !== undefined) {
        if (!Number.isInteger(s.quorum) || s.quorum < 1 || s.quorum > reviewers.length) {
          errors.push(`${at}.quorum 必须是 1..reviewers.length 的整数`);
        }
      } else if (rule === "quorum") {
        errors.push(`${at} rule=quorum 时必须给 quorum`);
      }
      if (s.min_severity_to_block !== undefined && !SEVERITIES.has(s.min_severity_to_block)) {
        errors.push(`${at}.min_severity_to_block 非法: ${s.min_severity_to_block}`);
      }
      if (s.round !== undefined && (!Number.isInteger(s.round) || s.round < 1)) {
        errors.push(`${at}.round 必须是正整数`);
      }
      if (s.producer !== undefined && (typeof s.producer !== "string" || !s.producer)) {
        errors.push(`${at}.producer 必须是非空 step id`);
      }
      if (s.rework_task_file !== undefined && (typeof s.rework_task_file !== "string" || !s.rework_task_file)) {
        errors.push(`${at}.rework_task_file 必须是非空路径`);
      }
      if (s.on_exhausted !== undefined
          && !["captain_arbitrate", "fail_with_dissent_log"].includes(s.on_exhausted)) {
        errors.push(`${at}.on_exhausted 非法: ${s.on_exhausted}`);
      }
      if (s.report_step !== undefined && (typeof s.report_step !== "string" || !s.report_step)) {
        errors.push(`${at}.report_step 必须是非空 step id`);
      }
    }
  }
  checkDependencies(steps, errors);
  return { data, errors };
}

export function topologicalOrder(steps) {
  const byId = new Map(steps.map((s) => [s.id, s]));
  const state = new Map();
  const out = [];
  const visit = (step) => {
    if (state.get(step.id) === "done") return;
    if (state.get(step.id) === "visiting") throw new Error(`dependency cycle at ${step.id}`);
    state.set(step.id, "visiting");
    for (const dep of step.depends_on ?? []) {
      const target = byId.get(dep);
      if (!target) throw new Error(`unknown dependency: ${dep}`);
      visit(target);
    }
    state.set(step.id, "done");
    out.push(step);
  };
  for (const step of steps) visit(step);
  return out;
}
