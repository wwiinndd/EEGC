import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, chmodSync, readFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { runExperiment } from "../lib/runner.js";

function setupRepo(dir) {
  const goal = {
    goal_id: "EXP-T",
    task_type: "smoke",
    n_classes: 2,
    task: "smoke report flow",
    deliverable: "report.v2",
    acceptance: ["dataset/method/result/limitation"],
    budget: { max_revision_rounds: 2, max_tool_calls: 12, max_wall_clock_min: 30 },
    vote: {
      rule: "quorum", quorum: 2, min_severity_to_block: "medium",
      on_disagreement: "escalate_to_captain", on_exhausted: "fail_with_dissent_log",
      invoke_all_reviewers: true,
    },
    data_scope: ["OldData"],
  };
  writeFileSync(join(dir, "goal.yaml"), JSON.stringify(goal, null, 2));
  mkdirSync(join(dir, "data"), { recursive: true });
  writeFileSync(join(dir, "data", "registry.yaml"), "registry_version: r6\n");
  const subset = {
    subset_id: "smoke-test",
    dataset_id: "ds-test",
    source: { x: { sha256: "a".repeat(64) } },
    records: [
      { subject_id: "sub-01", session: "0train", row_start: 0, row_end: 0, n_trials: 1, class_counts: { a: 1 } },
      { subject_id: "sub-02", session: "0train", row_start: 1, row_end: 1, n_trials: 1, class_counts: { a: 1 } },
    ],
    totals: { n_subjects: 2, n_trials: 2, per_class: { a: 2 } },
  };
  writeFileSync(join(dir, "subset.json"), JSON.stringify(subset, null, 2));
  const plan = {
    schema: "plan.v1", goal_id: "EXP-T", round: 1,
    data_understanding: [{ fact: "two records", evidence: { type: "file", ref: "subset.json" } }],
    steps: [{ id: "s1", owner: "Sailor0", action: "analyze", why: "count", uses: ["subset.json"], produces: "candidate_report.json" }],
    acceptance_checklist: ["counts with evidence"], risks: [],
  };
  writeFileSync(join(dir, "plan.static.json"), JSON.stringify(plan, null, 2));
  return { subset, plan };
}

function setupDsh(dir, { pass = true } = {}) {
  const fake = join(dir, "fake-dsh.sh");
  writeFileSync(fake, `#!/usr/bin/env bash
cat >/dev/null
role="\${ANALAGENT_ROLE:-unknown}"
if [ "$role" = "sailor0" ]; then
  printf '%s\\n' '{"schema":"analagent/candidate-report/v1","subset":{"path":"subset.json","subset_id":"smoke-test","dataset_id":"ds-test","n_subjects":2,"n_trials":2,"class_balance":{"a":2}},"evidence":[{"claim":"n_trials","detail":"two records x one trial"}],"open_questions":[]}' > candidate_report.json
fi
if [ "$role" = "sailor1" ] || [ "$role" = "sailor2" ]; then
  if [ "${pass}" = "true" ]; then
    printf '%s\\n' '{"verdict":"pass","criteria":[{"id":"sections","status":"pass"},{"id":"evidence","status":"pass"}]}' > verdict.json
  else
    printf '%s\\n' '{"verdict":"needs_revision","criteria":[{"id":"sections","status":"fail","severity":"medium","problem":"missing","required_fix":"add"}]}' > verdict.json
  fi
fi
printf '%s\\n' "{\\"type\\":\\"session\\",\\"sessionId\\":\\"$role\\"}"
printf '%s\\n' '{"type":"status","phase":"step_end","usage":{"inputTokens":2,"outputTokens":1,"totalTokens":3}}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fake, 0o755);
  return fake;
}

function makeSpec(dir, { pass = true } = {}) {
  const prompt = join(dir, "role.md");
  writeFileSync(prompt, "You are a role.");
  const task = join(dir, "task.md");
  writeFileSync(task, "do it");
  const spec = join(dir, "flow.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: exp-report-flow
goal_id: EXP-T
goal_file: ${join(dir, "goal.yaml")}
task_type: smoke
budget:
  max_tool_calls: 12
  max_revision_rounds: 2
steps:
  - id: plan
    kind: plan
    source: ${join(dir, "plan.static.json")}
    output: \${RUN_DIR}/plan.json
  - id: sailor0
    kind: role
    role: sailor0
    depends_on: [plan]
    role_prompt_file: ${prompt}
    task_file: ${task}
    context_files: ["\${RUN_DIR}/plan.json"]
    expect_files: [candidate_report.json]
  - id: draft-report
    kind: report
    depends_on: [sailor0, plan]
    source: \${RUN_DIR}/roles/sailor0/candidate_report.json
    plan_file: \${RUN_DIR}/plan.json
    output: \${RUN_DIR}/report.json
  - id: review1
    kind: role
    role: sailor1
    depends_on: [draft-report]
    role_prompt_file: ${prompt}
    task_file: ${task}
    review_view:
      report_file: \${RUN_DIR}/report.json
      plan_file: \${RUN_DIR}/plan.json
      rubric_version: rubric-test
    expect_files: [verdict.json]
  - id: review2
    kind: role
    role: sailor2
    depends_on: [draft-report]
    role_prompt_file: ${prompt}
    task_file: ${task}
    review_view:
      report_file: \${RUN_DIR}/report.json
      plan_file: \${RUN_DIR}/plan.json
      rubric_version: rubric-test
    expect_files: [verdict.json]
  - id: vote
    kind: vote
    depends_on: [review1, review2]
    reviewers: [sailor1, sailor2]
    rule: quorum
    quorum: 2
    min_severity_to_block: medium
    producer: sailor0
    rework_task_file: ${task}
    on_exhausted: fail_with_dissent_log
    report_step: draft-report
    report_file: \${RUN_DIR}/report.json
`);
  return spec;
}

test("full smoke flow builds review_view and signs report.v2", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-report-"));
  setupRepo(dir);
  setupDsh(dir, { pass: true });
  const spec = makeSpec(dir);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: join(dir, "fake-dsh.sh") });
  assert.equal(res.status, "completed");
  const runDir = join(dir, "runs", res.runId);
  const meta = JSON.parse(readFileSync(join(runDir, "meta.json"), "utf8"));
  assert.equal(meta.plan.schema, "plan.v1");
  assert.equal(meta.report.schema, "report.v2");
  assert.equal(meta.report_signed, true);
  assert.match(meta.report_digest, /^[0-9a-f]{64}$/);
  const report = JSON.parse(readFileSync(join(runDir, "report.json"), "utf8"));
  assert.equal(report.schema, "report.v2");
  assert.equal(report.predictions.length, 0);
  assert.equal(report.metrics.length, 0);
  assert.equal(report.chance_test.method, "not_run");
  assert.ok(report.claims.length >= 1);
  assert.ok(existsSync(join(runDir, "report.md")));
  assert.ok(existsSync(join(runDir, "report.signature.json")));
  assert.ok(existsSync(join(runDir, "review_view", "round-1", "Sailor1.json")));
  assert.ok(existsSync(join(runDir, "splits.json")));
  const view = JSON.parse(readFileSync(join(runDir, "review_view", "round-1", "Sailor1.json"), "utf8"));
  assert.equal(view.schema, "review_view/v1");
  assert.ok(!("predictions" in view));
  assert.ok(!("predictions" in view.report_excerpt));
});

test("failed vote leaves report unsigned", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-report-fail-"));
  setupRepo(dir);
  setupDsh(dir, { pass: false });
  const spec = makeSpec(dir);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: join(dir, "fake-dsh.sh") });
  assert.equal(res.status, "completed");
  const runDir = join(dir, "runs", res.runId);
  const meta = JSON.parse(readFileSync(join(runDir, "meta.json"), "utf8"));
  assert.equal(meta.report_signed, false);
  assert.ok(!existsSync(join(runDir, "report.signature.json")));
  assert.ok(existsSync(join(runDir, "report.json")));
});
