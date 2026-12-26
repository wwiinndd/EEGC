// ANALAgent experiment runner (v0, single-role / cold sessions).
//
// One run = `runs/<run_id>/` with meta.json, transcript.jsonl, metrics.json,
// per-role prompt / response / raw NDJSON, and per-command logs.
// Role sessions are real `dsh headless --json` subprocesses with cwd =
// runs/<run_id>/roles/<role>/ (docs/analagent/22-plugin-suite.md §3).
import { spawn, execFileSync } from "node:child_process";
import {
  mkdirSync, writeFileSync, appendFileSync, readFileSync, existsSync, readdirSync, statSync,
  copyFileSync,
} from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { createHash } from "node:crypto";
import YAML from "yaml";
import { parseNdjson } from "./ndjson.js";
import { loadSpec, topologicalOrder } from "./spec.js";
import { aggregateVerdicts, normalizeVerdict } from "./vote.js";
import { normalizePlan, validateGoal, validatePlan, validateReport } from "./contracts.js";
import { DEFAULT_PROMPTS_DIR, resolveRolePrompt } from "./roles.js";
import { validateCarpenterAssets } from "./asset.js";
import {
  buildReviewView, buildSmokeReport, buildSmokeSplits, renderReportMarkdown,
} from "./report.js";

const DEFAULT_TIMEOUT_MS = 1_800_000;

function sha256Text(text) {
  return createHash("sha256").update(String(text), "utf8").digest("hex");
}

function writeJson(path, value) {
  writeFileSync(path, JSON.stringify(value, null, 2) + "\n");
}

function sha256File(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function gitInfo(root) {
  try {
    const commit = execFileSync("git", ["rev-parse", "HEAD"], { cwd: root, encoding: "utf8", timeout: 10_000, stdio: ["ignore", "pipe", "ignore"] }).trim();
    const dirty = execFileSync("git", ["status", "--porcelain"], { cwd: root, encoding: "utf8", timeout: 10_000, stdio: ["ignore", "pipe", "ignore"] }).trim().length > 0;
    return { commit, dirty };
  } catch {
    return null;
  }
}

function buildInputs(root, spec, specPath) {
  const files = {};
  for (const [label, rel] of Object.entries(spec.inputs ?? {})) {
    const path = resolve(root, rel);
    if (!existsSync(path)) {
      files[label] = { path: rel, error: "missing" };
      continue;
    }
    files[label] = {
      path: relative(root, path) || rel,
      sha256: sha256File(path),
      bytes: statSync(path).size,
    };
  }
  return { spec_sha256: sha256File(specPath), files, code: gitInfo(root) };
}

function expand(value, vars) {
  if (typeof value !== "string") return value;
  return value.replace(/\$\{([A-Z_]+)\}/g, (match, key) => (key in vars ? vars[key] : match));
}

function expandArgs(args, vars) {
  return (args ?? []).map((arg) => expand(arg, vars));
}

function expandEnv(env, vars) {
  return Object.fromEntries(Object.entries(env ?? {}).map(([key, value]) => [key, expand(value, vars)]));
}

function runProcess(command, args, { cwd, env, input, timeoutMs = DEFAULT_TIMEOUT_MS }) {
  return new Promise((resolvePromise) => {
    const started = Date.now();
    const child = spawn(command, args, { cwd, env: { ...process.env, ...env }, shell: false });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => { stdout += chunk.toString(); });
    child.stderr.on("data", (chunk) => { stderr += chunk.toString(); });
    let timer = null;
    if (timeoutMs > 0) timer = setTimeout(() => { child.kill("SIGKILL"); }, timeoutMs);
    child.on("error", (err) => {
      if (timer) clearTimeout(timer);
      resolvePromise({
        code: -1, stdout, stderr: stderr + String(err),
        wallMs: Date.now() - started, timedOut: false,
      });
    });
    child.on("close", (code, signal) => {
      if (timer) clearTimeout(timer);
      resolvePromise({
        code, signal, stdout, stderr,
        wallMs: Date.now() - started, timedOut: signal === "SIGKILL",
      });
    });
    if (input !== undefined) child.stdin.end(input);
    else child.stdin.end();
  });
}

export function newRunId(specId, now = new Date()) {
  const iso = now.toISOString(); // 2026-11-03T12:15:30.123Z
  const stamp = `${iso.slice(0, 10).replace(/-/g, "")}-${iso.slice(11, 19).replace(/:/g, "")}`;
  return `${specId}-${stamp}`;
}

function dshVersion(bin) {
  try {
    return execFileSync(bin, ["--version"], { encoding: "utf8", timeout: 15_000 }).trim();
  } catch {
    return null;
  }
}

function findSessionLog(dshHome, sessionId) {
  if (!dshHome || !sessionId) return null;
  const sessions = join(dshHome, "sessions");
  if (!existsSync(sessions)) return null;
  try {
    for (const project of readdirSync(sessions, { withFileTypes: true })) {
      if (!project.isDirectory()) continue;
      const dir = join(sessions, project.name, sessionId);
      if (!existsSync(dir)) continue;
      for (const name of ["session.v4.jsonl.zstd", "session.v4.jsonl", "session.jsonl"]) {
        const p = join(dir, name);
        if (existsSync(p)) return p;
      }
      return dir;
    }
  } catch {
    return null;
  }
  return null;
}

function classifyFailure(res, parsed) {
  if (res.timedOut) return { type: "timeout", detail: `killed after ${res.wallMs} ms` };
  if (res.code === -1) return { type: "spawn_error", detail: res.stderr.trim().slice(0, 500) };
  if (parsed.error) return { type: "dsh_error", detail: String(parsed.error).slice(0, 500) };
  if (!parsed.sessionId) return { type: "missing_session", detail: "no session event in NDJSON" };
  if (res.code !== 0) return { type: "nonzero_exit", detail: `dsh exited ${res.code}` };
  if (parsed.finalText === null) return { type: "missing_final", detail: "no final event in NDJSON" };
  return null;
}

function zeroUsage() {
  return {
    input_tokens: 0, output_tokens: 0, cache_read_tokens: 0,
    cache_write_tokens: 0, total_tokens: 0, llm_calls: 0,
  };
}

function addUsage(acc, usage) {
  for (const key of Object.keys(acc)) acc[key] += Number(usage?.[key] ?? 0);
}

function buildPrompt(root, step, { context = [], runId = null, round = null, rolePrompt = null } = {}) {
  const parts = [];
  const refs = {
    role_prompt_sha256: null, role_prompt_file_sha256: null,
    role_prompt_source: null, role_prompt_path: null,
    task_sha256: null, prompt_sha256: null,
  };
  if (rolePrompt) {
    parts.push(rolePrompt.text);
    refs.role_prompt_sha256 = rolePrompt.sha256 ?? sha256Text(rolePrompt.text);
    refs.role_prompt_file_sha256 = rolePrompt.file_sha256 ?? null;
    refs.role_prompt_source = rolePrompt.source ?? null;
    refs.role_prompt_path = rolePrompt.path ?? null;
  }
  const taskFile = step.task_file ?? step.prompt_file;
  if (!taskFile) throw new Error(`role step ${step.id ?? step.role} 缺 task_file/prompt_file`);
  const taskPath = resolve(root, taskFile);
  const task = readFileSync(taskPath, "utf8").trimEnd();
  parts.push(task);
  refs.task_sha256 = sha256Text(task);
  if (context.length > 0) {
    const lines = [
      "## Run context（runner 注入，不是角色 prompt）",
      "",
      `- run_id: \`${runId}\``,
      `- step_id: \`${step.id}\``,
      `- round: ${round ?? 1}`,
      "- 下列输入由 runner 提供；用 read 工具读取，**不要修改**：",
      ...context.map((c) => `  - ${c.path}（sha256: ${c.sha256}）`),
      "- 你的产物写在自己的 cwd；需要引用输入时，写文件路径而不是复制全文。",
    ];
    parts.push(lines.join("\n"));
  }
  const prompt = parts.join("\n\n---\n\n") + "\n";
  refs.prompt_sha256 = sha256Text(prompt);
  return { prompt, refs, taskPath, taskText: task };
}

function resolveContextFiles(root, step, vars) {
  return (step.context_files ?? []).map((specPath) => {
    const expanded = expand(specPath, vars);
    const path = resolve(root, expanded);
    if (!existsSync(path)) {
      const err = new Error(`context file missing: ${specPath}`);
      err.failureType = "missing_context_file";
      throw err;
    }
    return {
      spec_path: specPath,
      path,
      sha256: sha256File(path),
      bytes: statSync(path).size,
    };
  });
}

function checkExpectedFiles(runDir, roleDir, step) {
  const outputs = [];
  for (const specPath of step.expect_files ?? []) {
    const path = resolve(roleDir, expand(specPath, {}));
    if (!existsSync(path)) {
      const err = new Error(`expected output missing: ${specPath}`);
      err.failureType = "missing_expected_file";
      throw err;
    }
    outputs.push({
      spec_path: specPath,
      path: relative(runDir, path),
      sha256: sha256File(path),
      bytes: statSync(path).size,
    });
  }
  return outputs;
}

function loadReviewerVerdicts({ runDir, step, vars, runId, meta }) {
  const round = step.round ?? 1;
  const reportFile = step.report_file ? resolve(runDir, expand(step.report_file, vars)) : null;
  if (reportFile && !existsSync(reportFile)) {
    const err = new Error(`report_file missing: ${step.report_file}`);
    err.failureType = "missing_report_file";
    throw err;
  }
  const reportDigest = reportFile ? sha256File(reportFile) : null;
  const verdictDir = join(runDir, "verdicts", `round-${round}`);
  mkdirSync(verdictDir, { recursive: true });
  const verdicts = [];
  const written = [];
  for (const reviewer of step.reviewers) {
    const formalReviewer = reviewer === "sailor1" ? "Sailor1" : reviewer === "sailor2" ? "Sailor2" : reviewer;
    const roleRecord = [...meta.roles].reverse().find((r) => r.role === reviewer);
    if (!roleRecord) {
      const err = new Error(`reviewer not invoked: ${reviewer}`);
      err.failureType = "reviewer_not_invoked";
      throw err;
    }
    const verdictSpec = expand(step.verdict_file ?? "verdict.json", { ...vars, REVIEWER: reviewer });
    const source = resolve(roleRecord.cwd, verdictSpec);
    if (!existsSync(source)) {
      const err = new Error(`verdict missing for ${reviewer}: ${verdictSpec}`);
      err.failureType = "missing_verdict";
      throw err;
    }
    let raw;
    try {
      raw = JSON.parse(readFileSync(source, "utf8"));
    } catch (parseErr) {
      const err = new Error(`verdict for ${reviewer} is not valid JSON: ${parseErr.message}`);
      err.failureType = "invalid_verdict";
      throw err;
    }
    let verdict;
    try {
      verdict = normalizeVerdict(raw, {
        reviewer: formalReviewer, round, reportId: runId, reportDigest,
      });
    } catch (normErr) {
      normErr.failureType = "invalid_verdict";
      throw normErr;
    }
    if (verdict.report_digest && reportDigest && verdict.report_digest !== reportDigest) {
      const err = new Error(`verdict from ${reviewer} binds a different report digest`);
      err.failureType = "verdict_report_mismatch";
      throw err;
    }
    const target = join(verdictDir, `${formalReviewer}.json`);
    writeJson(target, verdict);
    verdicts.push(verdict);
    written.push({
      reviewer: formalReviewer,
      source: relative(runDir, source),
      path: relative(runDir, target),
      sha256: sha256File(target),
    });
  }
  const aggregate = aggregateVerdicts(verdicts, {
    rule: step.rule ?? "all",
    quorum: step.quorum,
    minSeverityToBlock: step.min_severity_to_block ?? "medium",
  });
  const vote = {
    schema: "analagent/vote/v1",
    run_id: runId,
    round,
    report_file: reportFile ? relative(runDir, reportFile) : null,
    report_digest: reportDigest,
    ...aggregate,
    verdict_files: written,
    decided_at: new Date().toISOString(),
  };
  writeJson(join(verdictDir, "vote.json"), vote);
  return vote;
}

function primaryPaths(ctx, step, round) {
  return {
    round,
    reportStep: step,
    vars: ctx.vars,
  };
}

function readJsonFile(path, failureType, label) {
  if (!existsSync(path)) {
    const err = new Error(`${label} missing: ${path}`);
    err.failureType = failureType;
    throw err;
  }
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch (parseErr) {
    const err = new Error(`${label} is not valid JSON: ${parseErr.message}`);
    err.failureType = failureType;
    throw err;
  }
}

async function executePlanStep(step, ctx, { round = 1 } = {}) {
  const stepId = step.id;
  ctx.append({ kind: "step-start", step: stepId, round });
  try {
    const source = resolve(ctx.root, expand(step.source, ctx.vars));
    if (!existsSync(source)) {
      const err = new Error(`plan source missing: ${source}`);
      err.failureType = "invalid_plan";
      throw err;
    }
    let rawPlan;
    try {
      rawPlan = YAML.parse(readFileSync(source, "utf8"));
    } catch (parseErr) {
      const err = new Error(`plan source is not valid YAML: ${parseErr.message}`);
      err.failureType = "invalid_plan";
      throw err;
    }
    const plan = normalizePlan(rawPlan);
    const errors = validatePlan(plan);
    if (ctx.goal && plan.goal_id !== ctx.goal.goal_id) {
      errors.push(`plan.goal_id=${plan.goal_id} 与 goal.goal_id=${ctx.goal.goal_id} 不一致`);
    }
    if (errors.length) {
      const err = new Error(errors.join("; "));
      err.failureType = "invalid_plan";
      throw err;
    }
    const output = resolve(ctx.runDir, expand(step.output ?? "plan.json", ctx.vars));
    mkdirSync(dirname(output), { recursive: true });
    writeJson(output, plan);
    const record = {
      id: stepId, kind: "plan", round,
      path: relative(ctx.runDir, output),
      sha256: sha256File(output),
      schema: plan.schema,
      valid: true,
    };
    ctx.meta.plan = record;
    ctx.meta.plan_commit = record.sha256;
    ctx.meta.steps.push(record);
    ctx.append({ kind: "step-end", step: stepId, round, valid: true });
    return null;
  } catch (err) {
    const failure = { type: err.failureType ?? "invalid_plan", detail: err.message };
    ctx.meta.failures.push({ step: stepId, round, ...failure });
    ctx.append({ kind: "step-end", step: stepId, round, failure: failure.type });
    return failure;
  }
}

async function executeReportStep(step, ctx, { round = 1 } = {}) {
  const stepId = step.id;
  ctx.append({ kind: "step-start", step: stepId, round });
  try {
    if (!ctx.goal && step.mode !== "existing") {
      const err = new Error("report step requires a validated goal_file");
      err.failureType = "missing_goal";
      throw err;
    }
    const source = resolve(ctx.root, expand(step.source, ctx.vars));
    if (step.mode === "existing") {
      const report = readJsonFile(source, "invalid_report", "existing report");
      const errors = validateReport(report);
      if (errors.length) {
        const err = new Error(errors.join("; "));
        err.failureType = "invalid_report";
        throw err;
      }
      const output = resolve(ctx.runDir, expand(step.output ?? relative(ctx.runDir, source), ctx.vars));
      if (output !== source) writeJson(output, report);
      const snapshot = join(ctx.runDir, "rounds", `round-${round}`, "report.json");
      mkdirSync(dirname(snapshot), { recursive: true });
      copyFileSync(source, snapshot);
      const record = {
        id: stepId, kind: "report", round, mode: "existing",
        path: relative(ctx.runDir, output), sha256: sha256File(output),
        schema: report.schema, valid: true,
      };
      ctx.meta.report = { ...record, signed: false };
      ctx.meta.report_digest = null;
      ctx.meta.steps.push(record);
      ctx.append({ kind: "step-end", step: stepId, round, valid: true, report_sha256: record.sha256 });
      return null;
    }
    const candidate = readJsonFile(source, "invalid_candidate", "candidate report");
    const planPath = resolve(ctx.runDir, expand(step.plan_file ?? "plan.json", ctx.vars));
    const plan = readJsonFile(planPath, "invalid_plan", "run plan");
    const subsetRel = candidate?.subset?.path;
    if (!subsetRel) {
      const err = new Error("candidate_report.subset.path is required for report.v2");
      err.failureType = "invalid_candidate";
      throw err;
    }
    const subsetPath = resolve(ctx.root, subsetRel);
    const subset = readJsonFile(subsetPath, "invalid_subset", "subset manifest");
    const splitsPath = resolve(ctx.runDir, expand(step.splits_file ?? "splits.json", ctx.vars));
    let splits;
    if (existsSync(splitsPath)) {
      splits = readJsonFile(splitsPath, "invalid_splits", "splits.json");
    } else {
      splits = buildSmokeSplits({ subset, runId: ctx.runId, seed: 20261029 });
      writeJson(splitsPath, splits);
    }
    const report = buildSmokeReport({
      root: ctx.root, runId: ctx.runId, goal: ctx.goal, plan, candidate, subset, splits,
      subsetPath, planPath, splitsPath, candidatePath: source,
    });
    const errors = validateReport(report);
    if (errors.length) {
      const err = new Error(errors.join("; "));
      err.failureType = "invalid_report";
      throw err;
    }
    const output = resolve(ctx.runDir, expand(step.output ?? "report.json", ctx.vars));
    writeJson(output, report);
    const snapshot = join(ctx.runDir, "rounds", `round-${round}`, "report.json");
    mkdirSync(dirname(snapshot), { recursive: true });
    copyFileSync(output, snapshot);
    const record = {
      id: stepId, kind: "report", round,
      path: relative(ctx.runDir, output),
      sha256: sha256File(output),
      schema: report.schema,
      valid: true,
    };
    ctx.meta.report = { ...record, signed: false };
    ctx.meta.report_digest = null;
    ctx.meta.steps.push(record);
    ctx.append({ kind: "step-end", step: stepId, round, valid: true, report_sha256: record.sha256 });
    return null;
  } catch (err) {
    const failure = { type: err.failureType ?? "report_error", detail: err.message };
    ctx.meta.failures.push({ step: stepId, round, ...failure });
    ctx.append({ kind: "step-end", step: stepId, round, failure: failure.type });
    return failure;
  }
}

function summarizeVote(vote) {
  return {
    round: vote.round,
    passed: vote.passed,
    pass_count: vote.pass_count,
    n_reviewers: vote.n_reviewers,
    blocked_by_severity: vote.blocked_by_severity,
    disagreement: vote.disagreement,
    blocking: vote.blocking,
    verdicts: vote.verdicts,
  };
}

function writeFindings(runDir, runId, vote) {
  const dir = join(runDir, "findings");
  mkdirSync(dir, { recursive: true });
  const failedCriteria = [];
  for (const item of vote.verdict_files ?? []) {
    const verdictPath = resolve(runDir, item.path);
    if (!existsSync(verdictPath)) continue;
    const verdict = JSON.parse(readFileSync(verdictPath, "utf8"));
    for (const criterion of verdict.criteria ?? []) {
      if (criterion.status === "fail") {
        failedCriteria.push({
          reviewer: verdict.reviewer,
          criterion: criterion.id ?? null,
          severity: criterion.severity ?? null,
          problem: criterion.problem ?? null,
          required_fix: criterion.required_fix ?? null,
        });
      }
    }
  }
  const payload = {
    schema: "analagent/findings/v1",
    run_id: runId,
    round: vote.round,
    source_vote: `verdicts/round-${vote.round}/vote.json`,
    vote: summarizeVote(vote),
    failed_criteria: failedCriteria,
  };
  const path = join(dir, `round-${vote.round}.json`);
  writeJson(path, payload);
  return {
    spec_path: relative(runDir, path),
    path,
    relative_path: relative(runDir, path),
    sha256: sha256File(path),
    bytes: statSync(path).size,
  };
}

function snapshotOutputs(runDir, role, round, outputs) {
  if (!outputs.length) return [];
  const dir = join(runDir, "rounds", `round-${round}`, role);
  const snapshots = [];
  for (const output of outputs) {
    const source = resolve(runDir, output.path);
    const rel = output.spec_path || relative(runDir, source);
    const dest = resolve(dir, rel);
    mkdirSync(dirname(dest), { recursive: true });
    copyFileSync(source, dest);
    snapshots.push({
      source: output.path,
      path: relative(runDir, dest),
      sha256: sha256File(dest),
    });
  }
  return snapshots;
}

async function executeCommandStep(step, ctx, { round = null } = {}) {
  const stepId = step.id;
  ctx.append({ kind: "step-start", step: stepId, role: null, round });
  const cwd = resolve(ctx.root, expand(step.cwd ?? ".", ctx.vars));
  const command = expand(step.command, ctx.vars);
  const args = expandArgs(step.args, ctx.vars);
  const res = await runProcess(command, args, {
    cwd,
    env: {
      ANALAGENT_ROOT: ctx.root,
      ANALAGENT_RUN_ID: ctx.runId,
      ANALAGENT_RUN_DIR: ctx.runDir,
      ...expandEnv(step.env, ctx.vars),
    },
    input: step.stdin,
    timeoutMs: step.timeout_ms,
  });
  writeFileSync(join(ctx.runDir, "steps", `${stepId}.stdout.log`), res.stdout);
  writeFileSync(join(ctx.runDir, "steps", `${stepId}.stderr.log`), res.stderr);
  const failure = res.timedOut ? { type: "timeout", detail: `killed after ${res.wallMs} ms` }
    : res.code !== 0 ? { type: "command_nonzero_exit", detail: `exit ${res.code}` }
      : null;
  const record = {
    id: stepId, kind: "command", round, cwd, command, args,
    code: res.code, wall_ms: res.wallMs, timed_out: res.timedOut,
  };
  ctx.meta.steps.push(record);
  if (failure) ctx.meta.failures.push({ step: stepId, ...failure });
  ctx.append({
    kind: "step-end", step: stepId, round, code: res.code,
    wall_ms: res.wallMs, failure: failure?.type ?? null,
  });
  return failure;
}

async function executeRoleStep(step, ctx, {
  round = null, extraContext = [], taskFileOverride = null,
} = {}) {
  const stepId = step.id;
  const role = step.role;
  ctx.append({ kind: "step-start", step: stepId, role, round });
  const turn = (ctx.roleTurns.get(role) ?? 0) + 1;
  ctx.roleTurns.set(role, turn);
  const roleDir = join(ctx.runDir, "roles", role);
  const promptDir = join(ctx.runDir, "prompts", role);
  const responseDir = join(ctx.runDir, "responses", role);
  mkdirSync(roleDir, { recursive: true });
  mkdirSync(promptDir, { recursive: true });
  mkdirSync(responseDir, { recursive: true });

  let contextFiles = [];
  let reviewViewPath = null;
  try {
    contextFiles = [...resolveContextFiles(ctx.root, step, ctx.vars), ...extraContext];
    if (step.review_view) {
      const reportPath = resolve(ctx.root, expand(step.review_view.report_file, ctx.vars));
      const planPath = resolve(ctx.root, expand(step.review_view.plan_file, ctx.vars));
      const reviewer = role === "sailor1" ? "Sailor1" : role === "sailor2" ? "Sailor2" : role;
      const view = buildReviewView({
        root: ctx.root,
        runId: ctx.runId,
        reviewer,
        reportPath,
        planPath,
        rubricVersion: step.review_view.rubric_version ?? "rubric-v1",
        capTokens: step.review_view.cap_tokens ?? 8000,
      });
      const viewDir = join(ctx.runDir, "review_view", `round-${round ?? 1}`);
      mkdirSync(viewDir, { recursive: true });
      const viewPath = join(viewDir, `${reviewer}.json`);
      writeJson(viewPath, view);
      reviewViewPath = relative(ctx.runDir, viewPath);
      contextFiles = [{
        spec_path: reviewViewPath,
        path: viewPath,
        sha256: sha256File(viewPath),
        bytes: statSync(viewPath).size,
      }];
    }
  } catch (err) {
    const failure = { type: err.failureType ?? "review_view_error", detail: err.message };
    ctx.meta.failures.push({ step: stepId, role, round, ...failure });
    ctx.append({ kind: "step-end", step: stepId, role, round, failure: failure.type });
    return { failure };
  }

  let prompt;
  let refs;
  let taskPath;
  try {
    const expandedStep = {
      ...step,
      task_file: expand(taskFileOverride ?? step.task_file, ctx.vars),
      role_prompt_file: expand(step.role_prompt_file, ctx.vars),
      prompt_file: expand(step.prompt_file, ctx.vars),
    };
    const rolePrompt = resolveRolePrompt({
      root: ctx.root,
      role,
      rolePromptFile: expandedStep.role_prompt_file,
      promptsDir: ctx.promptsDir,
    });
    ({ prompt, refs, taskPath } = buildPrompt(ctx.root, expandedStep, {
      context: contextFiles, runId: ctx.runId, round, rolePrompt,
    }));
  } catch (err) {
    const failure = { type: err.failureType ?? "prompt_error", detail: err.message };
    ctx.meta.failures.push({ step: stepId, role, round, ...failure });
    ctx.append({ kind: "step-end", step: stepId, role, round, failure: failure.type });
    return { failure };
  }
  const promptName = `turn-${turn}.txt`;
  writeFileSync(join(promptDir, promptName), prompt);
  // Backward-compatible single-prompt copy (older short-lived references).
  writeFileSync(join(roleDir, "prompt.txt"), prompt);

  const res = await runProcess(ctx.dshBin, ["--profile", ctx.profile, "--json", "-"], {
    cwd: roleDir,
    env: {
      ANALAGENT_ROOT: ctx.root,
      ANALAGENT_RUN_ID: ctx.runId,
      ANALAGENT_STEP_ID: stepId,
      ANALAGENT_ROLE: role,
      ANALAGENT_REVISION_ROUND: String(round ?? 0),
      DSH_TOOLS_MODE: "native",
      DSH_PERMISSION_MODE: "workspace-write",
      ...(ctx.dshHome ? { DSH_HOME: ctx.dshHome } : {}),
      ...expandEnv(step.env, ctx.vars),
    },
    input: prompt,
    timeoutMs: step.timeout_ms ?? DEFAULT_TIMEOUT_MS,
  });
  const parsed = parseNdjson(res.stdout);
  writeFileSync(join(roleDir, `${role}-turn-${turn}.stdout.ndjson`), res.stdout);
  writeFileSync(join(roleDir, `${role}-turn-${turn}.stderr.log`), res.stderr);

  for (const [i, ev] of parsed.events.entries()) {
    ctx.append({ kind: "dsh-event", step: stepId, role, turn, round, i, event: ev });
  }

  let failure = classifyFailure(res, parsed);
  const nToolCalls = parsed.toolCalls.length;
  if (!failure && ctx.maxToolCalls !== null && nToolCalls > ctx.maxToolCalls) {
    failure = { type: "budget_exceeded", detail: `${nToolCalls} tool calls > max ${ctx.maxToolCalls}` };
  }
  let expectedFiles = [];
  if (!failure) {
    try {
      expectedFiles = checkExpectedFiles(ctx.runDir, roleDir, step);
    } catch (err) {
      failure = { type: err.failureType ?? "internal_error", detail: err.message };
    }
  }
  addUsage(ctx.usageTotal, parsed.usage);
  ctx.calls.tool_calls += nToolCalls;
  ctx.calls.llm_calls += parsed.usage.llm_calls;

  const roundSnapshots = snapshotOutputs(ctx.runDir, role, round ?? 1, expectedFiles);
  const sessionLog = findSessionLog(ctx.dshHome, parsed.sessionId);
  const response = {
    role, turn, step: stepId, round,
    session_id: parsed.sessionId,
    session_log_path: sessionLog,
    final: parsed.finalText,
    usage: parsed.usage,
    tool_calls: nToolCalls,
    events: parsed.events.length,
    returncode: res.code,
    signal: res.signal ?? null,
    stopped_by: res.timedOut ? "timeout" : failure?.type ?? "completed",
    tools_mode: "native",
    permission_mode: "workspace-write",
    wall_ms: res.wallMs,
    error: parsed.error,
    context_files: contextFiles,
    review_view_path: reviewViewPath,
    expected_files: expectedFiles,
    round_snapshots: roundSnapshots,
    prompt_sha256: refs.prompt_sha256,
    role_prompt_sha256: refs.role_prompt_sha256,
    role_prompt_file_sha256: refs.role_prompt_file_sha256,
    role_prompt_source: refs.role_prompt_source,
    role_prompt_path: refs.role_prompt_path,
    task_sha256: refs.task_sha256,
    task_path: taskPath,
  };
  writeJson(join(responseDir, `turn-${turn}.json`), response);
  ctx.meta.roles.push({
    role, turn, round, cwd: roleDir,
    prompt_path: join("prompts", role, promptName),
    response_path: join("responses", role, `turn-${turn}.json`),
    session_id: parsed.sessionId,
    session_log_path: sessionLog,
    exit_code: res.code,
    exit_signal: res.signal ?? null,
    tools_mode: "native",
    permission_mode: "workspace-write",
    usage: parsed.usage,
    tool_calls: nToolCalls,
    context_files: contextFiles,
    review_view_path: reviewViewPath,
    expected_files: expectedFiles,
    round_snapshots: roundSnapshots,
    role_prompt_sha256: refs.role_prompt_sha256,
    role_prompt_file_sha256: refs.role_prompt_file_sha256,
    role_prompt_source: refs.role_prompt_source,
    role_prompt_path: refs.role_prompt_path,
    task_sha256: refs.task_sha256,
    prompt_sha256: refs.prompt_sha256,
  });
  ctx.meta.steps.push({
    id: stepId, kind: "role", role, turn, round,
    code: res.code, wall_ms: res.wallMs, timed_out: res.timedOut,
  });
  ctx.append({
    kind: "step-end", step: stepId, role, turn, round, code: res.code,
    session_id: parsed.sessionId, failure: failure?.type ?? null,
  });
  if (failure) ctx.meta.failures.push({ step: stepId, role, turn, round, ...failure });
  return { failure, response };
}

async function executeAssetStep(step, ctx, { round = 1 } = {}) {
  const stepId = step.id;
  ctx.append({ kind: "step-start", step: stepId, round });
  try {
    const source = resolve(ctx.root, expand(step.source, ctx.vars));
    if (!existsSync(source)) {
      const err = new Error(`asset source missing: ${step.source}`);
      err.failureType = "missing_asset_source";
      throw err;
    }
    const result = validateCarpenterAssets(source, {
      require: step.require ?? ["tests", "provenance", "license"],
      runTest: step.run_test === true,
      timeoutMs: step.timeout_ms ?? 120_000,
      allowedTrainedOn: step.allowed_trained_on ?? ["OldData"],
      forbiddenLicenses: step.forbidden_licenses,
      root: ctx.root,
    });
    const output = resolve(ctx.runDir, expand(step.output ?? "asset-gate.json", ctx.vars));
    mkdirSync(dirname(output), { recursive: true });
    writeJson(output, { ...result, step_id: stepId, round });
    const record = {
      id: stepId, kind: "asset", round,
      path: relative(ctx.runDir, output),
      sha256: sha256File(output),
      passed: result.passed,
      manifest_count: result.manifest_count,
      run_test: result.run_test,
      errors: result.errors,
    };
    ctx.meta.asset_gates ??= [];
    ctx.meta.asset_gates.push(record);
    ctx.meta.steps.push({
      id: stepId, kind: "asset", round,
      passed: result.passed, manifest_count: result.manifest_count,
      path: record.path, sha256: record.sha256,
    });
    ctx.append({ kind: "step-end", step: stepId, round, passed: result.passed });
    if (!result.passed) {
      const failure = {
        type: "asset_gate_failed",
        detail: result.errors.slice(0, 8).join("; ") || "asset gate failed",
      };
      ctx.meta.failures.push({ step: stepId, round, ...failure });
      return failure;
    }
    return null;
  } catch (err) {
    const failure = { type: err.failureType ?? "asset_gate_error", detail: err.message };
    ctx.meta.failures.push({ step: stepId, round, ...failure });
    ctx.append({ kind: "step-end", step: stepId, round, failure: failure.type });
    return failure;
  }
}

async function executeVoteStep(step, ctx, { round = 1 } = {}) {
  const stepId = step.id;
  ctx.append({ kind: "step-start", step: stepId, round });
  const voteStarted = Date.now();
  try {
    const vote = loadReviewerVerdicts({
      runDir: ctx.runDir, step: { ...step, round }, vars: ctx.vars, runId: ctx.runId, meta: ctx.meta,
    });
    ctx.meta.vote = vote;
    ctx.meta.reviewers_invoked = vote.verdicts.map((v) => v.reviewer);
    const record = {
      id: stepId, kind: "vote", round: vote.round,
      reviewers: vote.verdicts.map((v) => v.reviewer),
      passed: vote.passed, pass_count: vote.pass_count,
      blocked_by_severity: vote.blocked_by_severity,
      disagreement: vote.disagreement,
      wall_ms: Date.now() - voteStarted,
    };
    ctx.meta.steps.push(record);
    ctx.append({ kind: "vote", step: stepId, ...record });
    ctx.append({ kind: "step-end", step: stepId, round, passed: vote.passed });
    return { vote };
  } catch (err) {
    const failure = { type: err.failureType ?? "vote_error", detail: err.message };
    ctx.meta.failures.push({ step: stepId, round, ...failure });
    ctx.append({ kind: "step-end", step: stepId, round, failure: failure.type });
    return { failure };
  }
}

async function runRevisionRounds(ctx, orderedSteps, baseVote, maxRounds) {
  const revision = ctx.meta.revision;
  revision.max_revision_rounds = maxRounds;
  revision.rounds = [summarizeVote(baseVote)];
  if (baseVote.passed) {
    revision.exhausted = false;
    revision.n_revisions = 0;
    return null;
  }
  if (maxRounds === 0) {
    revision.exhausted = true;
    revision.n_revisions = 0;
    return null;
  }
  const voteStep = orderedSteps.find((s) => s.kind === "vote");
  if (!voteStep) return null;
  if (!voteStep.producer) {
    revision.skipped = "no producer configured";
    revision.exhausted = true;
    return null;
  }
  const producer = orderedSteps.find((s) => s.id === voteStep.producer && s.kind === "role");
  if (!producer) {
    revision.skipped = `producer not found: ${voteStep.producer}`;
    revision.exhausted = true;
    return null;
  }
  const reportStep = voteStep.report_step
    ? orderedSteps.find((s) => s.id === voteStep.report_step && s.kind === "report")
    : null;
  const reviewerSteps = voteStep.reviewers
    .map((role) => orderedSteps.find((s) => s.kind === "role" && s.role === role))
    .filter(Boolean);
  if (reviewerSteps.length !== voteStep.reviewers.length) {
    revision.skipped = "reviewer step missing";
    revision.exhausted = true;
    return null;
  }

  let current = baseVote;
  for (let round = 2; round <= maxRounds + 1; round += 1) {
    if (current.passed) break;
    const findings = writeFindings(ctx.runDir, ctx.runId, current);
    revision.findings.push({
      round: current.round,
      path: findings.relative_path,
      sha256: findings.sha256,
    });
    const producerResult = await executeRoleStep(producer, ctx, {
      round, extraContext: [findings], taskFileOverride: voteStep.rework_task_file,
    });
    if (producerResult.failure) return producerResult.failure;
    if (reportStep) {
      const reportFailure = await executeReportStep(reportStep, ctx, { round });
      if (reportFailure) return reportFailure;
    }
    for (const reviewerStep of reviewerSteps) {
      const reviewerResult = await executeRoleStep(reviewerStep, ctx, { round });
      if (reviewerResult.failure) return reviewerResult.failure;
    }
    const voteResult = await executeVoteStep(voteStep, ctx, { round });
    if (voteResult.failure) return voteResult.failure;
    current = voteResult.vote;
    revision.rounds.push(summarizeVote(current));
  }
  revision.exhausted = !current.passed;
  revision.n_revisions = revision.rounds.length - 1;
  revision.on_exhausted = voteStep.on_exhausted ?? "fail_with_dissent_log";
  return null;
}

export async function runExperiment(specPath, opts = {}) {
  const { data: spec, errors } = loadSpec(specPath);
  if (errors.length) throw new Error(`invalid experiment spec: ${errors.join("; ")}`);
  const root = resolve(opts.root ?? process.cwd());
  const promptsDir = resolve(opts.promptsDir ?? process.env.ANALAGENT_PROMPTS_DIR ?? DEFAULT_PROMPTS_DIR);
  const orderedSteps = topologicalOrder(spec.steps);
  if (opts.dryRun) {
    const rolePrompts = [];
    const promptErrors = [];
    for (const step of orderedSteps) {
      if (step.kind !== "role") continue;
      try {
        const rolePrompt = resolveRolePrompt({
          root, role: step.role, rolePromptFile: step.role_prompt_file, promptsDir,
        });
        rolePrompts.push({
          step: step.id, role: step.role,
          source: rolePrompt.source, path: rolePrompt.path,
          sha256: rolePrompt.sha256, file_sha256: rolePrompt.file_sha256,
        });
      } catch (err) {
        promptErrors.push(`${step.id}: ${err.message}`);
      }
    }
    if (promptErrors.length) throw new Error(`invalid experiment spec: ${promptErrors.join("; ")}`);
    return {
      dryRun: true, spec, stepOrder: orderedSteps.map((s) => s.id),
      promptsDir, rolePrompts,
    };
  }

  const runsRoot = resolve(root, opts.runsRoot ?? "runs");
  const runId = opts.runId ?? newRunId(spec.id);
  const runDir = join(runsRoot, runId);
  const profile = opts.profile ?? "analagent";
  const dshBin = opts.dshBin ?? process.env.DSH_BIN ?? "dsh";
  // Prefer an explicit/ambient DSH_HOME; otherwise use the repo-local isolated
  // home when it exists, so the plugin can run experiments without wrapper scripts.
  const dshHome = opts.dshHome ?? process.env.DSH_HOME
    ?? (existsSync(join(root, ".dsh-home")) ? join(root, ".dsh-home") : null);
  let goal = null;
  let goalPath = null;
  let goalErrors = [];
  if (spec.goal_file) {
    goalPath = resolve(root, spec.goal_file);
    if (!existsSync(goalPath)) throw new Error(`goal_file not found: ${spec.goal_file}`);
    try {
      goal = YAML.parse(readFileSync(goalPath, "utf8"));
    } catch (parseErr) {
      throw new Error(`goal_file is not valid YAML: ${parseErr.message}`);
    }
    goalErrors = validateGoal(goal);
    if (goalErrors.length) throw new Error(`invalid goal: ${goalErrors.join("; ")}`);
  }
  const maxToolCalls = Number(spec.budget?.max_tool_calls ?? 0) || null;
  const maxRevisionRounds = Number(spec.budget?.max_revision_rounds ?? goal?.budget?.max_revision_rounds ?? 0);
  if (goal && goal.budget?.max_revision_rounds !== undefined
      && goal.budget.max_revision_rounds !== maxRevisionRounds) {
    throw new Error(`spec.budget.max_revision_rounds=${maxRevisionRounds} 与 goal.budget=${goal.budget.max_revision_rounds} 不一致`);
  }
  const vars = {
    RUN_ID: runId, RUN_DIR: runDir, ROOT: root, RUNS_ROOT: runsRoot, PROFILE: profile,
  };

  mkdirSync(join(runDir, "roles"), { recursive: true });
  mkdirSync(join(runDir, "steps"), { recursive: true });
  mkdirSync(join(runDir, "prompts"), { recursive: true });
  mkdirSync(join(runDir, "responses"), { recursive: true });

  const meta = {
    schema: "analagent/plugin-run/v1",
    run_id: runId,
    experiment_id: spec.id,
    goal_id: spec.goal_id ?? null,
    task_type: spec.task_type ?? null,
    condition: spec.condition ?? null,
    state_id: opts.stateId ?? spec.state_id ?? null,
    asset_bundle_id: opts.assetBundleId ?? spec.asset_bundle_id ?? null,
    created_at: new Date().toISOString(),
    completed_at: null,
    status: "running",
    profile,
    dsh_version: opts.dshVersion ?? dshVersion(dshBin),
    dsh_home: dshHome,
    node_version: process.version,
    tools_mode: "native",
    permission_mode: "workspace-write",
    session_lifespan: "cold",
    preset_commit: null,
    role_prompts_dir: promptsDir,
    model: opts.model ?? spec.model ?? {
      provider: "deepseek-official", model: "deepseek-flash", temperature: null,
    },
    budget: spec.budget ?? {},
    arm: spec.arm ?? null,
    inputs: buildInputs(root, spec, specPath),
    goal_file: goalPath ? relative(root, goalPath) : null,
    goal: goal ? {
      goal_id: goal.goal_id,
      task_type: goal.task_type,
      n_classes: goal.n_classes,
      sha256: sha256File(goalPath),
    } : null,
    plan: null,
    plan_commit: null,
    report: null,
    report_digest: null,
    report_signed: false,
    report_signature_path: null,
    step_order: orderedSteps.map((s) => s.id),
    steps: [],
    roles: [],
    asset_gates: [],
    reviewers_invoked: [],
    vote: null,
    gate: null,
    revision: {
      max_revision_rounds: maxRevisionRounds,
      rounds: [],
      findings: [],
      n_revisions: 0,
      exhausted: false,
    },
    failures: [],
    wall_clock_s: null,
    n_events: 0,
  };
  writeJson(join(runDir, "meta.json"), meta);

  const transcript = [];
  let seq = 0;
  const append = (entry) => {
    const row = { seq: seq++, at: new Date().toISOString(), ...entry };
    transcript.push(row);
    appendFileSync(join(runDir, "transcript.jsonl"), JSON.stringify(row) + "\n");
  };

  const ctx = {
    root, runDir, runId, profile, dshBin, dshHome, promptsDir, vars, maxToolCalls, goal,
    meta, append, usageTotal: zeroUsage(), calls: { tool_calls: 0, llm_calls: 0 },
    roleTurns: new Map(),
  };
  const started = Date.now();
  let failed = false;
  let internalError = null;

  try {
    let baseVote = null;
    for (const step of orderedSteps) {
      if (step.kind === "command") {
        const failure = await executeCommandStep(step, ctx, { round: 1 });
        if (failure) { failed = true; break; }
      } else if (step.kind === "role") {
        const result = await executeRoleStep(step, ctx, { round: 1 });
        if (result.failure) { failed = true; break; }
      } else if (step.kind === "plan") {
        const failure = await executePlanStep(step, ctx, { round: 1 });
        if (failure) { failed = true; break; }
      } else if (step.kind === "report") {
        const failure = await executeReportStep(step, ctx, { round: 1 });
        if (failure) { failed = true; break; }
      } else if (step.kind === "vote") {
        const result = await executeVoteStep(step, ctx, { round: 1 });
        if (result.failure) { failed = true; break; }
        baseVote = result.vote;
      } else if (step.kind === "asset") {
        const failure = await executeAssetStep(step, ctx, { round: 1 });
        if (failure) { failed = true; break; }
      } else {
        throw new Error(`unknown step kind: ${step.kind}`);
      }
    }
    if (!failed && baseVote) {
      const revisionFailure = await runRevisionRounds(ctx, orderedSteps, baseVote, maxRevisionRounds);
      if (revisionFailure) failed = true;
    }
  } catch (err) {
    failed = true;
    internalError = String(err?.stack ?? err);
    meta.failures.push({ type: "internal_error", detail: String(err?.message ?? err) });
    append({ kind: "run-error", message: String(err?.message ?? err) });
  } finally {
    meta.status = failed ? "failed" : "completed";
    meta.completed_at = new Date().toISOString();
    meta.wall_clock_s = (Date.now() - started) / 1000;
    meta.n_events = transcript.length;
    meta.usage = ctx.usageTotal;
    meta.n_tool_calls = ctx.calls.tool_calls;
    if (meta.vote) {
      meta.gate = {
        passed: meta.vote.passed,
        exhausted: meta.revision.exhausted,
        max_revision_rounds: maxRevisionRounds,
        review_rounds: meta.revision.rounds.length,
      };
    }
    if (!failed && meta.vote?.passed && meta.report) {
      const reportPath = join(runDir, meta.report.path);
      if (existsSync(reportPath)) {
        const report = JSON.parse(readFileSync(reportPath, "utf8"));
        writeFileSync(join(runDir, "report.md"), renderReportMarkdown(report));
        const signature = {
          schema: "analagent/report-signature/v1",
          run_id: runId,
          report_path: meta.report.path,
          report_digest: sha256File(reportPath),
          signed_by: "vote",
          vote_round: meta.vote.round,
          signed_at: new Date().toISOString(),
        };
        writeJson(join(runDir, "report.signature.json"), signature);
        meta.report = { ...meta.report, signed: true, signature_path: "report.signature.json" };
        meta.report_digest = signature.report_digest;
        meta.report_signed = true;
        meta.report_signature_path = "report.signature.json";
        meta.report_signed_at = signature.signed_at;
      }
    }
    writeJson(join(runDir, "meta.json"), meta);
    const metrics = {
      run_id: runId,
      experiment_id: spec.id,
      status: meta.status,
      wall_clock_s: meta.wall_clock_s,
      n_steps: meta.steps.length,
      n_role_steps: meta.steps.filter((s) => s.kind === "role").length,
      n_command_steps: meta.steps.filter((s) => s.kind === "command").length,
      n_vote_steps: meta.steps.filter((s) => s.kind === "vote").length,
      n_asset_steps: meta.steps.filter((s) => s.kind === "asset").length,
      asset_gate_passed: meta.asset_gates.length === 0
        ? null : meta.asset_gates.every((gate) => gate.passed),
      n_revision_rounds: meta.revision.n_revisions,
      n_llm_calls: ctx.calls.llm_calls,
      n_tool_calls: ctx.calls.tool_calls,
      tokens: ctx.usageTotal,
      reviewers_invoked: meta.reviewers_invoked.length,
      vote_passed: meta.vote?.passed ?? null,
      gate_passed: meta.gate?.passed ?? null,
      revision_exhausted: meta.revision.exhausted,
      n_failures: meta.failures.length,
      failures: meta.failures.map((f) => f.type),
      internal_error: internalError,
    };
    writeJson(join(runDir, "metrics.json"), metrics);
  }

  return {
    runId,
    runDir,
    status: meta.status,
    wallClockS: meta.wall_clock_s,
    usage: ctx.usageTotal,
    nToolCalls: ctx.calls.tool_calls,
    failures: meta.failures,
    vote: meta.vote,
    revision: meta.revision,
    report: meta.report,
    reportDigest: meta.report_digest,
    assetGates: meta.asset_gates,
  };
}
