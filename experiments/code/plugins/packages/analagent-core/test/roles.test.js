import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  DEFAULT_PROMPTS_DIR, listBuiltinRoles, resolveRolePrompt,
} from "../lib/roles.js";
import { runExperiment } from "../lib/runner.js";

test("plugin ships the five canonical agent role prompts", () => {
  const roles = listBuiltinRoles(DEFAULT_PROMPTS_DIR);
  assert.deepEqual(roles.map((r) => r.role), ["captain", "carpenter", "sailor0", "sailor1", "sailor2"]);
  for (const item of roles) {
    assert.match(item.sha256, /^[0-9a-f]{64}$/);
    assert.match(item.file_sha256, /^[0-9a-f]{64}$/);
    assert.notEqual(item.sha256, item.file_sha256); // file has a trailing newline
    assert.equal(item.source, `builtin:${item.role}`);
    assert.ok(item.title.length > 0);
  }
});

test("resolveRolePrompt prefers an explicit path and falls back to builtin", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-roles-"));
  const explicit = join(dir, "custom.md");
  writeFileSync(explicit, "# Custom\n\nDo the task.\n");
  const resolved = resolveRolePrompt({ root: dir, role: "sailor0", rolePromptFile: "custom.md" });
  assert.equal(resolved.builtin, false);
  assert.equal(resolved.source, "custom.md");
  assert.match(resolved.text, /Do the task/);

  const builtin = resolveRolePrompt({ root: dir, role: "carpenter" });
  assert.equal(builtin.builtin, true);
  assert.equal(builtin.source, "builtin:carpenter");
  assert.match(builtin.text, /Carpenter/);
  assert.match(builtin.file_sha256, /^[0-9a-f]{64}$/);

  assert.throws(
    () => resolveRolePrompt({ root: dir, role: "nobody" }),
    (err) => err.failureType === "missing_role_prompt" && /nobody/.test(err.message),
  );
});

test("dry-run validates built-in role prompts without spawning a session", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-dry-"));
  writeFileSync(join(dir, "task.md"), "do it");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-ROLE
steps:
  - id: captain
    kind: role
    role: captain
    task_file: task.md
  - id: carpenter
    kind: role
    role: carpenter
    task_file: task.md
`);
  const res = await runExperiment(spec, { root: dir, dryRun: true });
  assert.equal(res.dryRun, true);
  assert.deepEqual(res.stepOrder, ["captain", "carpenter"]);
  assert.deepEqual(res.rolePrompts.map((r) => r.source), ["builtin:captain", "builtin:carpenter"]);
  assert.match(res.rolePrompts[0].sha256, /^[0-9a-f]{64}$/);
  assert.match(res.rolePrompts[0].file_sha256, /^[0-9a-f]{64}$/);
});

test("dry-run fails fast when a role has no built-in prompt", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-dry-fail-"));
  writeFileSync(join(dir, "task.md"), "do it");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-BADROLE
steps:
  - id: r1
    kind: role
    role: nobody
    task_file: task.md
`);
  await assert.rejects(
    () => runExperiment(spec, { root: dir, dryRun: true }),
    /nobody/,
  );
});
