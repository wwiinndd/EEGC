import test from "node:test";
import assert from "node:assert/strict";
import {
  chmodSync, mkdtempSync, mkdirSync, readFileSync, writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { validateCarpenterAssets } from "../lib/asset.js";
import { runExperiment } from "../lib/runner.js";

const TOOL_FILES = {
  "tool.py": "def run(x):\n    return x\n",
  "schema.json": JSON.stringify({ name: "asset", description: "test", parameters: { type: "object", properties: {} } }, null, 2) + "\n",
  "test_tool.py": "print('ok')\n",
  "README.md": "# asset\n\nTest asset.\n",
};

function writeAsset(dir, { license = "BSD-3-Clause", test = "python3 test_tool.py", omitTestFile = false } = {}) {
  mkdirSync(dir, { recursive: true });
  const yaml = `name: ${dir.split("/").at(-1)}
kind: tool
license: ${license}
provenance:
  created_by: Carpenter
  run: runs/test
  trained_on: [OldData]
  data_ids: []
entrypoint: tool.py:run
schema: schema.json
test: ${test}
`;
  writeFileSync(join(dir, "tool.yaml"), yaml);
  for (const [name, body] of Object.entries(TOOL_FILES)) {
    if (omitTestFile && name === "test_tool.py") continue;
    writeFileSync(join(dir, name), body);
  }
}

test("asset gate passes a complete Carpenter tool", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-asset-"));
  const assetDir = join(dir, "asset");
  writeAsset(assetDir);
  const result = validateCarpenterAssets(assetDir, { runTest: true, root: dir });
  assert.equal(result.passed, true, JSON.stringify(result.errors));
  assert.equal(result.manifest_count, 1);
  assert.equal(result.assets[0].test.status, "passed");
  assert.equal(result.assets[0].license, "BSD-3-Clause");
});

test("asset gate fails missing test file, license and GPL", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-asset-bad-"));
  const missingTest = join(dir, "missing-test");
  writeAsset(missingTest, { omitTestFile: true });
  const r1 = validateCarpenterAssets(missingTest);
  assert.equal(r1.passed, false);
  assert.ok(r1.errors.some((e) => e.includes("test_tool.py")));

  const noLicense = join(dir, "no-license");
  writeAsset(noLicense, { license: "UNVERIFIED" });
  const r2 = validateCarpenterAssets(noLicense);
  assert.equal(r2.passed, false);
  assert.ok(r2.errors.some((e) => e.includes("UNVERIFIED")));

  const gpl = join(dir, "gpl");
  writeAsset(gpl, { license: "GPL-3.0-only" });
  const r3 = validateCarpenterAssets(gpl);
  assert.equal(r3.passed, false);
  assert.ok(r3.errors.some((e) => e.includes("禁止模式")));
});

test("asset gate reports a missing manifest directory", () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-asset-empty-"));
  const result = validateCarpenterAssets(dir);
  assert.equal(result.passed, false);
  assert.ok(result.errors[0].includes("没有找到"));
});

test("runExperiment resolves builtin carpenter prompt and enforces the asset gate", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-asset-run-"));
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
set -e
cat >/dev/null
mkdir -p asset
cat > asset/tool.yaml <<'YAML'
name: asset
kind: tool
license: BSD-3-Clause
provenance:
  created_by: Carpenter
  run: runs/fake
  trained_on: [OldData]
  data_ids: []
entrypoint: tool.py:run
schema: schema.json
test: python3 test_tool.py
YAML
printf '%s\\n' 'def run(x):' '    return x' > asset/tool.py
printf '%s\\n' '{"name":"asset","description":"test","parameters":{"type":"object","properties":{}}}' > asset/schema.json
printf '%s\\n' "print('ok')" > asset/test_tool.py
printf '%s\\n' '# asset' > asset/README.md
printf '%s\\n' '{"type":"session","sessionId":"fake-carpenter"}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fakeDsh, 0o755);
  const task = join(dir, "task.md");
  writeFileSync(task, "build a tool");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-ASSET
steps:
  - id: carpenter
    kind: role
    role: carpenter
    task_file: ${task}
    timeout_ms: 60000
  - id: gate
    kind: asset
    depends_on: [carpenter]
    source: \${RUN_DIR}/roles/carpenter/asset
    run_test: true
    timeout_ms: 60000
`);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh, dshVersion: "fake-dsh" });
  assert.equal(res.status, "completed", JSON.stringify(res.failures));
  assert.equal(res.assetGates.length, 1);
  assert.equal(res.assetGates[0].passed, true);
  const meta = JSON.parse(readFileSync(join(dir, "runs", res.runId, "meta.json"), "utf8"));
  assert.equal(meta.roles[0].role_prompt_source, "builtin:carpenter");
  assert.match(meta.roles[0].role_prompt_sha256, /^[0-9a-f]{64}$/);
  assert.match(meta.roles[0].role_prompt_file_sha256, /^[0-9a-f]{64}$/);
  const gate = JSON.parse(readFileSync(join(dir, "runs", res.runId, "asset-gate.json"), "utf8"));
  assert.equal(gate.passed, true);
  assert.equal(gate.schema, "analagent/asset-gate/v1");
});

test("runExperiment fails the asset step when the license gate fails", async () => {
  const dir = mkdtempSync(join(tmpdir(), "analagent-asset-run-bad-"));
  const fakeDsh = join(dir, "fake-dsh.sh");
  writeFileSync(fakeDsh, `#!/usr/bin/env bash
set -e
cat >/dev/null
mkdir -p asset
cat > asset/tool.yaml <<'YAML'
name: asset
kind: tool
license: UNVERIFIED
provenance:
  created_by: Carpenter
  run: runs/fake
  trained_on: [OldData]
  data_ids: []
entrypoint: tool.py:run
schema: schema.json
test: node -e "process.exit(0)"
YAML
printf '%s\\n' 'def run(x):' '    return x' > asset/tool.py
printf '%s\\n' '{"name":"asset","description":"test","parameters":{"type":"object","properties":{}}}' > asset/schema.json
printf '%s\\n' "process.exit(0)" > test_tool.py
printf '%s\\n' '# asset' > asset/README.md
printf '%s\\n' '{"type":"session","sessionId":"fake-carpenter-bad"}'
printf '%s\\n' '{"type":"final","text":"ok"}'
`);
  chmodSync(fakeDsh, 0o755);
  const task = join(dir, "task.md");
  writeFileSync(task, "build a tool");
  const spec = join(dir, "exp.yaml");
  writeFileSync(spec, `schema: analagent/experiment/v1
id: T-ASSET-BAD
steps:
  - id: carpenter
    kind: role
    role: carpenter
    task_file: ${task}
    timeout_ms: 60000
  - id: gate
    kind: asset
    depends_on: [carpenter]
    source: \${RUN_DIR}/roles/carpenter/asset
`);
  const res = await runExperiment(spec, { root: dir, runsRoot: "runs", dshBin: fakeDsh, dshVersion: "fake-dsh" });
  assert.equal(res.status, "failed");
  assert.equal(res.failures.at(-1).type, "asset_gate_failed");
});
