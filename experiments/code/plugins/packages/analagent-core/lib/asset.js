// Carpenter asset gate (`kind: asset`).
//
// The armory contract (docs/analagent/06-armory.md §5) says an asset is only
// "produced" when it runs, has tests, provenance, a README and a real license.
// This gate is the plugin-level enforcement for assets generated inside a role
// sandbox: it validates every `tool.yaml` / `asset.yaml` under `source`, checks
// the required files and provenance/license fields, and (optionally) executes
// the asset's `test` command.
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import YAML from "yaml";

const ASSET_KINDS = new Set(["tool", "skill", "knowledge", "memory"]);
const REQUIREMENTS = new Set(["tests", "provenance", "license"]);
const DEFAULT_FORBIDDEN_LICENSES = ["GPL", "EEGLAB"];
const TOOL_FILES = ["tool.py", "schema.json", "test_tool.py", "README.md"];
const MANIFEST_NAMES = new Set(["tool.yaml", "asset.yaml"]);

function asString(value, label, errors, { allowEmpty = false } = {}) {
  if (typeof value !== "string" || (!allowEmpty && !value.trim())) {
    errors.push(`${label} 必须是非空字符串`);
    return null;
  }
  return value;
}

function asStringArray(value, label, errors, { nonEmpty = false } = {}) {
  if (!Array.isArray(value) || (nonEmpty && value.length === 0)) {
    errors.push(`${label} 必须是${nonEmpty ? "非空" : ""}字符串数组`);
    return null;
  }
  for (const [i, item] of value.entries()) {
    if (typeof item !== "string" || !item.trim()) errors.push(`${label}[${i}] 必须是非空字符串`);
  }
  return value;
}

function findManifests(source) {
  const found = [];
  const visit = (path, depth) => {
    if (depth > 8) return;
    const stat = statSync(path);
    if (stat.isFile()) {
      if (MANIFEST_NAMES.has(basename(path))) found.push(path);
      return;
    }
    if (!stat.isDirectory()) return;
    for (const entry of readdirSync(path, { withFileTypes: true })) {
      if (entry.name === "node_modules" || entry.name === ".git") continue;
      visit(join(path, entry.name), depth + 1);
    }
  };
  if (!existsSync(source)) return found;
  visit(source, 0);
  return found.sort();
}

function validateProvenance(provenance, errors, allowedTrainedOn) {
  if (!provenance || typeof provenance !== "object" || Array.isArray(provenance)) {
    errors.push("provenance 必须是对象");
    return;
  }
  asString(provenance.created_by, "provenance.created_by", errors);
  if (typeof provenance.run !== "string") errors.push("provenance.run 必须是字符串（人工资产可为空串）");
  const trainedOn = asStringArray(provenance.trained_on, "provenance.trained_on", errors);
  if (trainedOn && Array.isArray(allowedTrainedOn)) {
    for (const item of trainedOn) {
      if (!allowedTrainedOn.includes(item)) {
        errors.push(`provenance.trained_on 含不允许的取值 ${item}（允许 ${allowedTrainedOn.join(", ")}）`);
      }
    }
  }
  asStringArray(provenance.data_ids, "provenance.data_ids", errors);
}

function licenseErrors(license, forbidden) {
  const errors = [];
  if (typeof license !== "string" || !license.trim()) {
    errors.push("license 必须是非空 SPDX 标识");
    return errors;
  }
  if (license.trim().toUpperCase() === "UNVERIFIED") {
    errors.push("license=UNVERIFIED 视同未填（06 §6）");
  }
  for (const pattern of forbidden) {
    if (String(pattern) && new RegExp(String(pattern), "i").test(license)) {
      errors.push(`license 命中禁止模式 ${pattern}: ${license}`);
    }
  }
  return errors;
}

function checkKindFiles(kind, name, dir, errors, requireTests) {
  if (kind === "tool") {
    for (const file of TOOL_FILES) {
      if (!existsSync(join(dir, file))) errors.push(`Tool 缺必需文件 ${file}`);
    }
    return;
  }
  if (kind === "skill") {
    if (!existsSync(join(dir, "SKILL.md"))) errors.push("Skill 缺 SKILL.md");
    if (requireTests && !existsSync(join(dir, "test_skill.py")) && !existsSync(join(dir, "test.sh"))) {
      errors.push("Skill 缺测试文件（test_skill.py 或 test.sh）");
    }
    return;
  }
  if (kind === "knowledge") {
    if (!existsSync(join(dir, `${name}.md`))) errors.push(`Knowledge 缺 ${name}.md`);
    return;
  }
  if (kind === "memory") {
    const memoryPath = join(dir, `${name}.jsonl`);
    if (!existsSync(memoryPath)) {
      errors.push(`Memory 缺 ${name}.jsonl`);
      return;
    }
    const lines = readFileSync(memoryPath, "utf8").split(/\r?\n/).filter((line) => line.trim());
    for (const [i, line] of lines.entries()) {
      try {
        JSON.parse(line);
      } catch (err) {
        errors.push(`memory ${name}.jsonl 第 ${i + 1} 行不是合法 JSON: ${err.message}`);
      }
    }
  }
}

function runAssetTest(dir, command, timeoutMs, root) {
  const started = Date.now();
  try {
    const stdout = execFileSync("/bin/sh", ["-c", command], {
      cwd: dir,
      env: { ...process.env, ANALAGENT_ROOT: root },
      encoding: "utf8",
      timeout: timeoutMs,
      stdio: ["ignore", "pipe", "pipe"],
      maxBuffer: 10 * 1024 * 1024,
    });
    return {
      command,
      status: "passed",
      exit_code: 0,
      wall_ms: Date.now() - started,
      stdout: String(stdout).slice(-4000),
      stderr: "",
    };
  } catch (err) {
    return {
      command,
      status: "failed",
      exit_code: typeof err.status === "number" ? err.status : null,
      signal: err.signal ?? null,
      wall_ms: Date.now() - started,
      stdout: String(err.stdout ?? "").slice(-4000),
      stderr: String(err.stderr ?? err.message ?? "").slice(-4000),
    };
  }
}

function validateAsset(manifestPath, {
  require = ["tests", "provenance", "license"],
  runTest = false,
  timeoutMs = 120_000,
  allowedTrainedOn = ["OldData"],
  forbiddenLicenses = DEFAULT_FORBIDDEN_LICENSES,
  root = process.cwd(),
} = {}) {
  const record = {
    manifest: manifestPath,
    dir: dirname(manifestPath),
    name: null,
    kind: null,
    license: null,
    passed: false,
    errors: [],
    files: {},
    test: null,
  };
  const errors = record.errors;
  let data;
  try {
    data = YAML.parse(readFileSync(manifestPath, "utf8"));
  } catch (err) {
    errors.push(`manifest 不是合法 YAML: ${err.message}`);
    return record;
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    errors.push("manifest 顶层必须是对象");
    return record;
  }
  record.name = typeof data.name === "string" ? data.name : null;
  record.kind = typeof data.kind === "string" ? data.kind : null;
  record.license = typeof data.license === "string" ? data.license : null;

  const name = asString(data.name, "name", errors);
  const kind = asString(data.kind, "kind", errors);
  if (kind && !ASSET_KINDS.has(kind)) errors.push(`kind 非法: ${kind}（允许 ${[...ASSET_KINDS].join(", ")}）`);
  if (name && name !== basename(record.dir)) {
    errors.push(`name=${name} 与目录名 ${basename(record.dir)} 不一致`);
  }
  if (require.includes("license")) errors.push(...licenseErrors(data.license, forbiddenLicenses));
  if (require.includes("provenance")) validateProvenance(data.provenance, errors, allowedTrainedOn);
  if (kind === "tool") {
    asString(data.entrypoint, "entrypoint", errors);
    const test = asString(data.test, "test", errors);
    if (test && require.includes("tests")) {
      record.test_command = test;
    }
  }
  if (name && kind) checkKindFiles(kind, name, record.dir, errors, require.includes("tests"));
  for (const file of ["README.md", "SKILL.md", "schema.json"]) {
    record.files[file] = existsSync(join(record.dir, file));
  }
  if (require.includes("tests") && record.test_command) {
    record.test = runTest
      ? runAssetTest(record.dir, record.test_command, timeoutMs, root)
      : { command: record.test_command, status: "skipped", note: "run_test=false" };
    if (runTest && record.test.status !== "passed") {
      errors.push(`test 命令失败（exit ${record.test.exit_code}）: ${record.test_command}`);
    }
  }
  record.passed = errors.length === 0;
  return record;
}

/**
 * Validate all Carpenter assets under `source`.
 *
 * @param {object} opts
 * @param {string} opts.source  Asset file (`tool.yaml`) or directory tree.
 * @param {string[]} [opts.require] Which gates to enforce: tests/provenance/license.
 * @param {boolean} [opts.runTest] Execute each asset's `test` command.
 * @param {number} [opts.timeoutMs] Per-test timeout.
 * @param {string[]} [opts.allowedTrainedOn] Allowed provenance.trained_on values.
 * @param {string[]} [opts.forbiddenLicenses] Regex/substring patterns that fail the license gate.
 * @param {string} [opts.root] ANALAGENT_ROOT for the test environment.
 */
export function validateCarpenterAssets(source, opts = {}) {
  const require = opts.require ?? ["tests", "provenance", "license"];
  for (const item of require) {
    if (!REQUIREMENTS.has(item)) throw new Error(`未知的 asset gate 要求: ${item}`);
  }
  const sourcePath = resolve(source);
  const manifests = findManifests(sourcePath);
  const result = {
    schema: "analagent/asset-gate/v1",
    source: sourcePath,
    require,
    run_test: opts.runTest === true,
    manifest_count: manifests.length,
    passed: false,
    errors: [],
    assets: [],
    checked_at: new Date().toISOString(),
  };
  if (manifests.length === 0) {
    result.errors.push(`在 ${sourcePath} 下没有找到 tool.yaml / asset.yaml`);
    return result;
  }
  for (const manifestPath of manifests) {
    const asset = validateAsset(manifestPath, { ...opts, require });
    result.assets.push(asset);
    for (const error of asset.errors) result.errors.push(`${asset.dir}: ${error}`);
  }
  result.passed = result.errors.length === 0;
  return result;
}

export { ASSET_KINDS, REQUIREMENTS };
