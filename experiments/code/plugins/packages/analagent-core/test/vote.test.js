import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, chmodSync, readFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { aggregateVerdicts, normalizeVerdict } from "../lib/vote.js";
import { loadSpec, topologicalOrder } from "../lib/spec.js";
import { runExperiment } from "../lib/runner.js";

function verdict(reviewer, value, criteria = []) {
  return { reviewer, verdict: value, criteria };
}

test("aggregateVerdicts passes all-pass and fails any non-pass", () => {
  const pass = aggregateVerdicts([
    verdict("sailor1", "pass"), verdict("sailor2", "pass"),
  ], { rule: "all", minSeverityToBlock: "medium" });
  assert.equal(pass.passed, true);
  assert.equal(pass.pass_count, 2);
  const fail = aggregateVerdicts([
    verdict("sailor1", "pass"), verdict("sailor2", "needs_revision"),
  ], { rule: "all" });
  assert.equal(fail.passed, false);
  assert.equal(fail.disagreement, true);
});

test("aggregateVerdicts blocks a pass when a finding is at/above threshold", () => {
  const high = verdict("sailor2", "pass", [{
    id: "c1", status: "fail", severity: "high", problem: "bad", required_fix: "fix",
  }]);
  const res = aggregateVerdicts([verdict("sailor1", "pass"), high], {
    rule: "quorum", quorum: 2, minSeverityToBlock: "medium",
  });
  assert.equal(res.pass_count, 2);
  assert.equal(res.by_rule, true);
  assert.equal(res.blocked_by_severity, true);
  assert.equal(res.passed, false);
  assert.equal(res.blocking[0].severity, "high");
});

test("aggregateVerdicts ignores findings below the blocking threshold", () => {
  const low = verdict("sailor2", "pass", [{
    id: "c1", status: "fail", severity: "low", problem: "minor", required_fix: "later",
  }]);
  const res = aggregateVerdicts([verdict("sailor1", "pass"), low], {
    rule: "all", minSeverityToBlock: "medium",
  });
  assert.equal(res.blocked_by_severity, false);
  assert.equal(res.passed, true);
});

test("normalizeVerdict fills envelope fields and rejects bad verdicts", () => {
  const v = normalizeVerdict({ verdict: "pass", criteria: [] }, {
    reviewer: "sailor1", round: 1, reportId: "run-1", reportDigest: "a".repeat(64),
  });
  assert.equal(v.reviewer, "sailor1");
  assert.equal(v.round, 1);
  assert.equal(v.report_id, "run-1");
  assert.equal(v.report_digest, "a".repeat(64));
  assert.throws(() => normalizeVerdict({ verdict: "maybe" }, { reviewer: "sailor1", round: 1 }));
  assert.throws(() => normalizeVerdict({
    verdict: "needs_revision", criteria: [{ id: "c", status: "fail" }],
  }, { reviewer: "sailor1", round: 1 }));
});

test("loadSpec rejects unknown dependency and cycles", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-dag-"));
  const unknown = join(dir, "unknown.yaml");
  writeFileSync(unknown, `schema: analagent/experiment/v1
id: X
steps:
  - id: a
    kind: command
    command: echo
    depends_on: [nope]
`);
  assert.ok(loadSpec(unknown).errors.some((e) => e.includes("依赖不存在")));
  const cycle = join(dir, "cycle.yaml");
  writeFileSync(cycle, `schema: analagent/experiment/v1
id: X
steps:
  - id: a
    kind: command
    command: echo
    depends_on: [b]
  - id: b
    kind: command
    command: echo
    depends_on: [a]
`);
  assert.ok(loadSpec(cycle).errors.some((e) => e.includes("依赖环")));
});

test("topologicalOrder runs dependencies before dependents", () => {
  const steps = [
    { id: "second", kind: "command", command: "echo", depends_on: ["first"] },
    { id: "first", kind: "command", command: "echo" },
  ];
  assert.deepEqual(topologicalOrder(steps).map((s) => s.id), ["first", "second"]);
});

test("runExperiment executes a DAG in dependency order", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-order-"));
  const spec = join(dir, "order.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-order
steps:
  - id: second
    kind: command
    command: node
    args: ["-e", "require('fs').appendFileSync('order.txt','2')"]
    depends_on: [first]
  - id: first
    kind: command
    command: node
    args: ["-e", "require('fs').appendFileSync('order.txt','1')"]
`);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs" });
  assert.equal(res.status, "completed");
  assert.equal(readFileSync(join(dir, "order.txt"), "utf8"), "12");
  const meta = JSON.parse(readFileSync(join(dir, "runs", res.runId, "meta.json"), "utf8"));
  assert.deepEqual(meta.step_order, ["first", "second"]);
});

test("runExperiment fails explicitly when an expected role file is missing", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-expected-"));
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
cat >/dev/null
printf '%s\\n' '{"type":"session","sessionId":"fake-1"}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fakeDsh, 0o755);
  const prompt = join(dir, "p.md");
  writeFileSync(prompt, "write it");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-expected
steps:
  - id: r1
    kind: role
    role: sailor0
    role_prompt_file: ${prompt}
    task_file: ${prompt}
    expect_files: [out.json]
`);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh });
  assert.equal(res.status, "failed");
  assert.equal(res.failures[0].type, "missing_expected_file");
});

test("runExperiment runs captain → sailor0 → two reviewers → vote", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-team-"));
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
cat >/dev/null
role="\${ANALAGENT_ROLE:-unknown}"
if [ "$role" = "sailor0" ]; then
  printf '%s\\n' '{"n_trials":1200,"n_subjects":3}' > candidate_report.json
fi
if [ "$role" = "sailor1" ] || [ "$role" = "sailor2" ]; then
  printf '%s\\n' '{"verdict":"pass","criteria":[{"id":"counts","status":"pass"}]}' > verdict.json
fi
printf '%s\\n' "{\\"type\\":\\"session\\",\\"sessionId\\":\\"$role-1\\"}"
printf '%s\\n' '{"type":"status","phase":"step_end","usage":{"inputTokens":4,"outputTokens":2,"totalTokens":6}}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fakeDsh, 0o755);
  const prompt = join(dir, "role.md");
  writeFileSync(prompt, "You are a role.");
  const task = join(dir, "task.md");
  writeFileSync(task, "do it");
  const spec = join(dir, "team.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-team
steps:
  - id: captain
    kind: role
    role: captain
    role_prompt_file: ${prompt}
    task_file: ${task}
  - id: sailor0
    kind: role
    role: sailor0
    depends_on: [captain]
    role_prompt_file: ${prompt}
    task_file: ${task}
    expect_files: [candidate_report.json]
  - id: review1
    kind: role
    role: sailor1
    depends_on: [sailor0]
    role_prompt_file: ${prompt}
    task_file: ${task}
    context_files: ["\${RUN_DIR}/roles/sailor0/candidate_report.json"]
    expect_files: [verdict.json]
  - id: review2
    kind: role
    role: sailor2
    depends_on: [sailor0]
    role_prompt_file: ${prompt}
    task_file: ${task}
    context_files: ["\${RUN_DIR}/roles/sailor0/candidate_report.json"]
    expect_files: [verdict.json]
  - id: vote
    kind: vote
    depends_on: [review1, review2]
    reviewers: [sailor1, sailor2]
    rule: quorum
    quorum: 2
    min_severity_to_block: medium
    report_file: \${RUN_DIR}/roles/sailor0/candidate_report.json
`);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh });
  assert.equal(res.status, "completed");
  const runDir = join(dir, "runs", res.runId);
  const meta = JSON.parse(readFileSync(join(runDir, "meta.json"), "utf8"));
  assert.deepEqual(meta.reviewers_invoked, ["Sailor1", "Sailor2"]);
  assert.equal(meta.vote.passed, true);
  assert.equal(meta.vote.pass_count, 2);
  assert.equal(meta.step_order.at(-1), "vote");
  assert.ok(meta.roles.find((r) => r.role === "sailor1").context_files.length === 1);
  const vote = JSON.parse(readFileSync(join(runDir, "verdicts", "round-1", "vote.json"), "utf8"));
  assert.equal(vote.report_digest.length, 64);
  assert.ok(readFileSync(join(runDir, "verdicts", "round-1", "Sailor1.json"), "utf8").includes("pass"));
  const metrics = JSON.parse(readFileSync(join(runDir, "metrics.json"), "utf8"));
  assert.equal(metrics.n_vote_steps, 1);
  assert.equal(metrics.vote_passed, true);
});

function makeRevisionSpec(dir, { maxRounds = 2 } = {}) {
  const prompt = join(dir, "role.md");
  writeFileSync(prompt, "You are a role.");
  const task = join(dir, "task.md");
  writeFileSync(task, "do it");
  const rework = join(dir, "rework-task.md");
  writeFileSync(rework, "read findings and revise");
  const spec = join(dir, "revision.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-revision
budget:
  max_revision_rounds: ${maxRounds}
steps:
  - id: sailor0
    kind: role
    role: sailor0
    role_prompt_file: ${prompt}
    task_file: ${task}
    expect_files: [candidate_report.json]
  - id: review1
    kind: role
    role: sailor1
    depends_on: [sailor0]
    role_prompt_file: ${prompt}
    task_file: ${task}
    context_files: ["\${RUN_DIR}/roles/sailor0/candidate_report.json"]
    expect_files: [verdict.json]
  - id: review2
    kind: role
    role: sailor2
    depends_on: [sailor0]
    role_prompt_file: ${prompt}
    task_file: ${task}
    context_files: ["\${RUN_DIR}/roles/sailor0/candidate_report.json"]
    expect_files: [verdict.json]
  - id: vote
    kind: vote
    depends_on: [review1, review2]
    reviewers: [sailor1, sailor2]
    rule: quorum
    quorum: 2
    min_severity_to_block: medium
    producer: sailor0
    rework_task_file: ${rework}
    on_exhausted: fail_with_dissent_log
    report_file: \${RUN_DIR}/roles/sailor0/candidate_report.json
`);
  return spec;
}

function makeRevisionDsh(dir, { passFromRound = 2 } = {}) {
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
cat >/dev/null
role="\${ANALAGENT_ROLE:-unknown}"
round="\${ANALAGENT_REVISION_ROUND:-1}"
if [ "$role" = "sailor0" ]; then
  printf '%s\\n' "{\\"round\\":$round}" > candidate_report.json
fi
if [ "$role" = "sailor1" ] || [ "$role" = "sailor2" ]; then
  if [ "$round" -lt ${passFromRound} ]; then
    printf '%s\\n' '{"verdict":"needs_revision","criteria":[{"id":"counts","status":"fail","severity":"medium","problem":"counts missing","required_fix":"add counts"}]}' > verdict.json
  else
    printf '%s\\n' '{"verdict":"pass","criteria":[{"id":"counts","status":"pass"}]}' > verdict.json
  fi
fi
printf '%s\\n' "{\\"type\\":\\"session\\",\\"sessionId\\":\\"$role-$round\\"}"
printf '%s\\n' '{"type":"status","phase":"step_end","usage":{"inputTokens":4,"outputTokens":2,"totalTokens":6}}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fakeDsh, 0o755);
  return fakeDsh;
}

test("runExperiment reworks and passes on round 2", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-revision-"));
  const spec = makeRevisionSpec(dir, { maxRounds: 2 });
  const fakeDsh = makeRevisionDsh(dir, { passFromRound: 2 });
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh });
  assert.equal(res.status, "completed");
  const runDir = join(dir, "runs", res.runId);
  const meta = JSON.parse(readFileSync(join(runDir, "meta.json"), "utf8"));
  assert.equal(meta.gate.passed, true);
  assert.equal(meta.gate.exhausted, false);
  assert.equal(meta.revision.n_revisions, 1);
  assert.equal(meta.revision.rounds.length, 2);
  assert.equal(meta.revision.rounds[0].passed, false);
  assert.equal(meta.revision.rounds[1].passed, true);
  assert.ok(readFileSync(join(runDir, "findings", "round-1.json"), "utf8").includes("counts missing"));
  assert.ok(readFileSync(join(runDir, "rounds", "round-1", "sailor0", "candidate_report.json"), "utf8").includes('"round":1'));
  assert.ok(readFileSync(join(runDir, "verdicts", "round-2", "vote.json"), "utf8").includes('"passed": true'));
  assert.equal(meta.reviewers_invoked.length, 2);
  const metrics = JSON.parse(readFileSync(join(runDir, "metrics.json"), "utf8"));
  assert.equal(metrics.n_revision_rounds, 1);
  assert.equal(metrics.vote_passed, true);
});

test("runExperiment stops at max_revision_rounds and marks exhausted", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-exhausted-"));
  const spec = makeRevisionSpec(dir, { maxRounds: 2 });
  const fakeDsh = makeRevisionDsh(dir, { passFromRound: 99 });
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh });
  assert.equal(res.status, "completed");
  const runDir = join(dir, "runs", res.runId);
  const meta = JSON.parse(readFileSync(join(runDir, "meta.json"), "utf8"));
  assert.equal(meta.gate.passed, false);
  assert.equal(meta.gate.exhausted, true);
  assert.equal(meta.gate.review_rounds, 3);
  assert.equal(meta.revision.n_revisions, 2);
  assert.equal(meta.revision.rounds.length, 3);
  assert.equal(meta.revision.on_exhausted, "fail_with_dissent_log");
  assert.ok(readFileSync(join(runDir, "findings", "round-2.json"), "utf8").includes("counts missing"));
});
