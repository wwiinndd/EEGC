// Minimal contract checks for the plugin MVE path.
//
// These are NOT full JSON-Schema replacements. They enforce the fields the
// plugin flow consumes and the cross-file bindings that make a smoke report
// auditable. Full schemas remain the authority in docs/analagent/02-core-contract.md.

export function validateGoal(goal) {
  const errors = [];
  if (!goal || typeof goal !== "object") return ["goal 必须是对象"];
  for (const key of ["goal_id", "task_type", "n_classes", "task", "deliverable", "acceptance", "budget", "vote", "data_scope"]) {
    if (!(key in goal)) errors.push(`goal 缺 ${key}`);
  }
  if (!["eeg_decode", "ieeg_decode", "smoke"].includes(goal.task_type)) errors.push("goal.task_type 非法");
  if (!Number.isInteger(goal.n_classes) || goal.n_classes < 2) errors.push("goal.n_classes 必须是 >=2 的整数");
  if (goal.deliverable !== "report.v2") errors.push("goal.deliverable 必须是 report.v2");
  if (!Array.isArray(goal.acceptance) || goal.acceptance.length === 0) errors.push("goal.acceptance 必须非空");
  if (!goal.budget || typeof goal.budget !== "object") errors.push("goal.budget 必须是对象");
  else {
    for (const key of ["max_revision_rounds", "max_tool_calls", "max_wall_clock_min"]) {
      if (!Number.isInteger(goal.budget[key]) || goal.budget[key] < 1) errors.push(`goal.budget.${key} 必须是正整数`);
    }
  }
  const vote = goal.vote;
  if (!vote || typeof vote !== "object") errors.push("goal.vote 必须是对象");
  else {
    if (!["quorum", "all", "any", "score_threshold"].includes(vote.rule)) errors.push("goal.vote.rule 非法");
    if (!["blocker", "high", "medium", "low"].includes(vote.min_severity_to_block)) errors.push("goal.vote.min_severity_to_block 非法");
    if (vote.invoke_all_reviewers !== true) errors.push("goal.vote.invoke_all_reviewers 必须是 true");
  }
  if (!Array.isArray(goal.data_scope) || goal.data_scope.length === 0) errors.push("goal.data_scope 必须非空");
  return errors;
}

export function normalizePlan(plan) {
  if (!plan || typeof plan !== "object") return plan;
  const out = {
    schema: plan.schema,
    goal_id: plan.goal_id,
    round: plan.round,
    data_understanding: (plan.data_understanding ?? []).map((item) => ({
      fact: item?.fact,
      evidence: item?.evidence ? { type: item.evidence.type, ref: item.evidence.ref } : undefined,
    })),
    steps: (plan.steps ?? []).map((step) => {
      const item = {
        id: step?.id, owner: step?.owner, action: step?.action, why: step?.why,
      };
      for (const key of ["asset_kind", "name", "reuse_check", "uses", "produces"]) {
        if (step?.[key] !== undefined) item[key] = step[key];
      }
      return item;
    }),
    acceptance_checklist: plan.acceptance_checklist,
    risks: plan.risks,
  };
  return out;
}

export function validatePlan(plan) {
  const errors = [];
  if (!plan || typeof plan !== "object") return ["plan 必须是对象"];
  for (const key of ["schema", "goal_id", "round", "data_understanding", "steps", "acceptance_checklist", "risks"]) {
    if (!(key in plan)) errors.push(`plan 缺 ${key}`);
  }
  if (plan.schema !== "plan.v1") errors.push("plan.schema 必须是 plan.v1");
  if (!Number.isInteger(plan.round) || plan.round < 1) errors.push("plan.round 必须是正整数");
  if (!Array.isArray(plan.data_understanding)) errors.push("plan.data_understanding 必须是数组");
  else {
    for (const [i, item] of plan.data_understanding.entries()) {
      if (!item?.fact || !item?.evidence?.type || !item?.evidence?.ref) {
        errors.push(`plan.data_understanding[${i}] 缺 fact/evidence.type/evidence.ref`);
      }
    }
  }
  if (!Array.isArray(plan.steps) || plan.steps.length === 0) errors.push("plan.steps 必须非空");
  else {
    for (const [i, step] of plan.steps.entries()) {
      for (const key of ["id", "owner", "action", "why"]) {
        if (!step?.[key]) errors.push(`plan.steps[${i}] 缺 ${key}`);
      }
      if (step?.action === "create" && !step?.reuse_check) {
        errors.push(`plan.steps[${i}] action=create 必须给 reuse_check`);
      }
    }
  }
  if (!Array.isArray(plan.acceptance_checklist) || plan.acceptance_checklist.length === 0) {
    errors.push("plan.acceptance_checklist 必须非空");
  }
  if (!Array.isArray(plan.risks)) errors.push("plan.risks 必须是数组");
  return errors;
}

export function validateReport(report) {
  const errors = [];
  if (!report || typeof report !== "object") return ["report 必须是对象"];
  const required = [
    "schema", "goal_id", "task_type", "n_classes", "summary", "sections", "claims",
    "dataset_ref", "evaluation", "predictions", "metrics", "chance_test",
    "artifacts", "limitations", "open_questions",
  ];
  for (const key of required) if (!(key in report)) errors.push(`report 缺 ${key}`);
  if (report.schema !== "report.v2") errors.push("report.schema 必须是 report.v2");
  if (!["eeg_decode", "ieeg_decode", "smoke"].includes(report.task_type)) errors.push("report.task_type 非法");
  if (!Number.isInteger(report.n_classes) || report.n_classes < 2) errors.push("report.n_classes 必须是 >=2 的整数");
  for (const key of ["sections", "claims", "predictions", "metrics", "artifacts", "limitations", "open_questions"]) {
    if (!Array.isArray(report[key])) errors.push(`report.${key} 必须是数组`);
  }
  for (const [i, claim] of (report.claims ?? []).entries()) {
    if (!claim?.id || !claim?.text) errors.push(`report.claims[${i}] 缺 id/text`);
    if (!Array.isArray(claim?.evidence) || claim.evidence.length === 0) errors.push(`report.claims[${i}].evidence 不能为空`);
    if (!["very_low", "low", "medium", "high", "very_high"].includes(claim?.confidence)) errors.push(`report.claims[${i}].confidence 非法`);
    if (!["correct", "wrong", "unverifiable", "not_yet_judged"].includes(claim?.correctness)) errors.push(`report.claims[${i}].correctness 非法`);
  }
  const dr = report.dataset_ref;
  if (!dr || !dr.registry_version || !dr.split || !Array.isArray(dr.data_ids) || !Array.isArray(dr.files)) {
    errors.push("report.dataset_ref 缺必需字段");
  }
  const ev = report.evaluation;
  if (!ev || typeof ev !== "object") errors.push("report.evaluation 必须是对象");
  else {
    for (const key of ["split_unit", "scheme", "n_folds", "cv_scheme", "inner_folds", "n_permutations",
      "permutation_method", "chance_level", "seed", "score_kind", "split_manifest_hash", "split_ref"]) {
      if (!(key in ev)) errors.push(`report.evaluation 缺 ${key}`);
    }
  }
  const ct = report.chance_test;
  if (!ct || typeof ct !== "object") errors.push("report.chance_test 必须是对象");
  else if (ct.method === "not_run") {
    if (ct.n_permutations !== 0 || ct.p_value !== null) {
      errors.push("chance_test.method=not_run 时必须 n_permutations=0 且 p_value=null");
    }
  }
  return errors;
}
