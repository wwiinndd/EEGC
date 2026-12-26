import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, chmodSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { parseNdjson } from "../lib/ndjson.js";
import { loadSpec } from "../lib/spec.js";
import { runExperiment } from "../lib/runner.js";

test("parseNdjson extracts session/final/tool calls and step usage", () => {
  const out = [
    JSON.stringify({ type: "session", sessionId: "s1", cwd: "/tmp/run/roles/sailor0" }),
    JSON.stringify({ type: "tool_call", callId: "c1", tool: "read_file", input: { file_path: "x" } }),
    JSON.stringify({ type: "tool_result", callId: "c1", status: "completed", result: "ok" }),
    JSON.stringify({ type: "status", phase: "step_end", usage: { inputTokens: 10, outputTokens: 2, cacheReadTokens: 3, totalTokens: 15 } }),
    JSON.stringify({ type: "final", text: "done" }),
  ].join("\n");
  const p = parseNdjson(out);
  assert.equal(p.sessionId, "s1");
  assert.equal(p.cwd, "/tmp/run/roles/sailor0");
  assert.equal(p.finalText, "done");
  assert.equal(p.toolCalls.length, 1);
  assert.deepEqual(p.toolCalls[0].input, { file_path: "x" });
  assert.deepEqual(p.usage, {
    input_tokens: 10, output_tokens: 2, cache_read_tokens: 3,
    cache_write_tokens: 0, total_tokens: 15, llm_calls: 1,
  });
});

test("parseNdjson surfaces turn_end errors", () => {
  const out = [
    JSON.stringify({ type: "session", sessionId: "s2" }),
    JSON.stringify({ type: "status", phase: "turn_end", reason: { kind: "error", error: { message: "MISSING_CREDENTIAL" } } }),
    JSON.stringify({ type: "final", text: "" }),
  ].join("\n");
  assert.equal(parseNdjson(out).error, "MISSING_CREDENTIAL");
});

test("loadSpec rejects missing schema", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-spec-"));
  const p = join(dir, "bad.yaml");
  writeFileSync(p, "id: X\nsteps: []\n");
  assert.ok(loadSpec(p).errors.length > 0);
});

test("loadSpec rejects role step without prompt/task", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-spec-"));
  const p = join(dir, "bad-role.yaml");
  writeFileSync(p, `schema: analagent/experiment/v1
id: X
steps:
  - kind: role
    role: sailor0
`);
  assert.ok(loadSpec(p).errors.some((e) => e.includes("task_file")));
});

test("runExperiment executes command and role steps", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-run-"));
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
cat >/dev/null
printf '%s\\n' '{"type":"session","sessionId":"fake-1"}'
printf '%s\\n' '{"type":"status","phase":"step_end","usage":{"inputTokens":7,"outputTokens":3,"totalTokens":10}}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fakeDsh, 0o755);
  const rolePrompt = join(dir, "role.md");
  writeFileSync(rolePrompt, "You are Sailor0.");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-1
steps:
  - id: c1
    kind: command
    command: node
    args: ["-e", "console.log('hi')"]
  - id: r1
    kind: role
    role: sailor0
    role_prompt_file: ${rolePrompt}
    task_file: ${join(dir, "task.md")}
`);
  writeFileSync(join(dir, "task.md"), "do it");
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh, profile: "analagent" });
  assert.equal(res.status, "completed");
  assert.equal(res.usage.total_tokens, 10);
  const meta = JSON.parse(readFileSync(join(dir, "runs", res.runId, "meta.json"), "utf8"));
  assert.equal(meta.roles[0].session_id, "fake-1");
  assert.equal(meta.roles[0].tool_calls, 0);
  assert.equal(meta.steps.length, 2);
  assert.equal(meta.n_tool_calls, 0);
  const response = JSON.parse(readFileSync(join(dir, "runs", res.runId, "responses", "sailor0", "turn-1.json"), "utf8"));
  assert.equal(response.stopped_by, "completed");
  assert.match(response.role_prompt_sha256, /^[0-9a-f]{64}$/);
  const prompt = readFileSync(join(dir, "runs", res.runId, "prompts", "sailor0", "turn-1.txt"), "utf8");
  assert.match(prompt, /You are Sailor0\./);
  assert.match(prompt, /do it/);
  const lines = readFileSync(join(dir, "runs", res.runId, "transcript.jsonl"), "utf8").trim().split("\n");
  assert.ok(lines.length >= 4);
});

test("runExperiment classifies missing session as failure", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-fail-"));
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
cat >/dev/null
printf '%s\\n' '{"type":"final","text":""}'
exit 3
`);
  chmodSync(fakeDsh, 0o755);
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-2
steps:
  - id: r1
    kind: role
    role: sailor0
    prompt_file: ${join(dir, "p.md")}
`);
  writeFileSync(join(dir, "p.md"), "do it");
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh });
  assert.equal(res.status, "failed");
  assert.equal(res.failures[0].type, "missing_session");
});

test("runExperiment records input fingerprints and expands ${RUN_DIR}", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-inputs-"));
  writeFileSync(join(dir, "data.txt"), "hello fingerprint\n");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-3
arm:
  id: F-ref
  decision_rule_source: frozen_primitives
inputs:
  data: data.txt
steps:
  - id: c1
    kind: command
    command: node
    args: ["-e", "console.log(process.argv[1])", "\${RUN_DIR}"]
`);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: "false" });
  assert.equal(res.status, "completed");
  const meta = JSON.parse(readFileSync(join(dir, "runs", res.runId, "meta.json"), "utf8"));
  assert.equal(meta.arm.id, "F-ref");
  assert.equal(meta.inputs.files.data.path, "data.txt");
  assert.match(meta.inputs.files.data.sha256, /^[0-9a-f]{64}$/);
  assert.match(meta.inputs.spec_sha256, /^[0-9a-f]{64}$/);
  const stdout = readFileSync(join(dir, "runs", res.runId, "steps", "c1.stdout.log"), "utf8").trim();
  assert.equal(stdout, join(dir, "runs", res.runId));
});

test("loadSpec rejects malformed inputs and arm", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-spec-"));
  const p = join(dir, "bad.yaml");
  writeFileSync(p, `schema: analagent/experiment/v1
id: X
inputs: [a, b]
arm:
  id: only-id
steps:
  - id: c1
    kind: command
    command: echo
`);
  const errors = loadSpec(p).errors.join("\n");
  assert.match(errors, /inputs/);
  assert.match(errors, /decision_rule_source/);
});
