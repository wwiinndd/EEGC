#!/usr/bin/env node
// ANALAgent experiment environment CLI (v0).
//
//   analagent run --spec experiments/EXP-003-.../items/spec.yaml [--run-id ...]
//   analagent status --run-id <id>
//   analagent report --run-id <id>
//   analagent cost
//
// Exit codes: 0 = completed, 1 = run failed, 2 = usage / spec error.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { runExperiment } from "../lib/runner.js";
import { DEFAULT_PROMPTS_DIR, listBuiltinRoles } from "../lib/roles.js";

function usage() {
  return `Usage:
  analagent run --spec <spec.yaml> [--run-id <id>] [--root <dir>] [--profile <name>]
                [--dsh-home <dir>] [--prompts-dir <dir>] [--dry-run] [--json]
  analagent status --run-id <id> [--root <dir>] [--json]
  analagent report --run-id <id> [--artifacts <subdir>] [--root <dir>] [--json]
  analagent roles [--prompts-dir <dir>] [--json]
  analagent cost [--root <dir>] [--json]

Environment:
  ANALAGENT_PROMPTS_DIR
  DSH_HOME, DEEPSEEK_API_KEY, DSH_BIN, ANALAGENT_ROOT
`;
}

function parseArgs(argv) {
  const out = { _: [] };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (!a.startsWith("--")) { out._.push(a); continue; }
    const key = a.slice(2);
    if (["json", "dry-run", "help"].includes(key)) { out[key] = true; continue; }
    const value = argv[i + 1];
    if (value === undefined || value.startsWith("--")) throw new Error(`缺少 --${key} 的值`);
    out[key] = value;
    i += 1;
  }
  return out;
}

const ROOT = resolve(process.env.ANALAGENT_ROOT ?? process.cwd());

function runsDir(args) {
  return resolve(args.root ?? ROOT, args["runs-root"] ?? "runs");
}

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

function metricValue(report, name) {
  const metrics = report?.metrics;
  if (Array.isArray(metrics)) {
    return metrics.find((item) => item.name === name)?.value ?? null;
  }
  return metrics?.[name] ?? null;
}

function print(value, json) {
  if (json) process.stdout.write(JSON.stringify(value, null, 2) + "\n");
  else if (typeof value === "string") process.stdout.write(value + "\n");
  else process.stdout.write(JSON.stringify(value, null, 2) + "\n");
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const cmd = args._[0];
  if (!cmd || cmd === "help" || args.help) {
    process.stdout.write(usage());
    return 0;
  }

  if (cmd === "run") {
    if (!args.spec) throw new Error("run 需要 --spec");
    const result = await runExperiment(resolve(args.root ?? ROOT, args.spec), {
      root: args.root ?? ROOT,
      runsRoot: args["runs-root"] ?? "runs",
      runId: args["run-id"],
      profile: args.profile,
      dshHome: args["dsh-home"],
      dshBin: args["dsh-bin"] ?? process.env.DSH_BIN,
      promptsDir: args["prompts-dir"] ?? process.env.ANALAGENT_PROMPTS_DIR,
      dryRun: Boolean(args["dry-run"]),
    });
    print(result, args.json);
    return result.dryRun || result.status === "completed" ? 0 : 1;
  }

  if (cmd === "roles") {
    const promptsDir = resolve(args["prompts-dir"] ?? process.env.ANALAGENT_PROMPTS_DIR ?? DEFAULT_PROMPTS_DIR);
    const roles = listBuiltinRoles(promptsDir);
    const out = {
      prompts_dir: promptsDir,
      roles: roles.map(({ role, source, sha256, file_sha256, path, title }) => ({
        role, source, sha256, file_sha256, path, title,
      })),
    };
    if (args.json) print(out, true);
    else print([
      `prompts: ${promptsDir}`,
      ...roles.map((r) => `${r.role}	${r.sha256.slice(0, 12)}…	${r.title}`),
    ].join("\n"), false);
    return 0;
  }

  if (cmd === "status") {
    if (!args["run-id"]) throw new Error("status 需要 --run-id");
    const p = join(runsDir(args), args["run-id"], "meta.json");
    if (!existsSync(p)) throw new Error(`run not found: ${args["run-id"]}`);
    print(readJson(p), args.json);
    return 0;
  }

  if (cmd === "report") {
    if (!args["run-id"]) throw new Error("report 需要 --run-id");
    const runDir = join(runsDir(args), args["run-id"]);
    const metaPath = join(runDir, "meta.json");
    if (!existsSync(metaPath)) throw new Error(`run not found: ${args["run-id"]}`);
    const meta = readJson(metaPath);
    const pluginMetrics = existsSync(join(runDir, "metrics.json")) ? readJson(join(runDir, "metrics.json")) : null;

    // Numeric pipeline artifacts may live in a subdir (e.g. pipeline/) so the
    // experiment container keeps its own meta/metrics intact.
    const candidates = [
      args.artifacts ? join(runDir, args.artifacts) : null,
      join(runDir, "pipeline"),
      runDir,
    ].filter(Boolean);
    const pipelineDir = candidates.find((d) => existsSync(join(d, "metrics.json")) && existsSync(join(d, "report.json")));
    const pipeline = pipelineDir ? {
      dir: pipelineDir,
      metrics: readJson(join(pipelineDir, "metrics.json")),
      report: existsSync(join(pipelineDir, "report.json")) ? readJson(join(pipelineDir, "report.json")) : null,
      meta: existsSync(join(pipelineDir, "meta.json")) ? readJson(join(pipelineDir, "meta.json")) : null,
    } : null;

    const gateStep = (meta.steps ?? []).find((step) => step.id === "gate"
      || (step.args ?? []).some((a) => String(a).includes("check_min_gate")));
    let gate = null;
    if (gateStep) {
      const logPath = join(runDir, "steps", `${gateStep.id}.stdout.log`);
      const log = existsSync(logPath) ? readFileSync(logPath, "utf8") : "";
      const summary = log.split("\n").find((line) => line.startsWith("SUMMARY:")) ?? null;
      gate = { step: gateStep.id, code: gateStep.code, summary };
    }

    const result = {
      run_id: meta.run_id,
      experiment_id: meta.experiment_id,
      status: meta.status,
      wall_clock_s: meta.wall_clock_s,
      arm: meta.arm ?? null,
      inputs: meta.inputs ?? null,
      experiment: pluginMetrics ? {
        n_llm_calls: pluginMetrics.n_llm_calls,
        n_tool_calls: pluginMetrics.n_tool_calls,
        tokens: pluginMetrics.tokens,
        n_failures: pluginMetrics.n_failures,
      } : null,
      pipeline: pipeline ? {
        dir: pipeline.dir,
        run_id: pipeline.metrics.run_id ?? pipeline.meta?.run_id ?? null,
        n_trials: pipeline.report?.n_trials ?? pipeline.metrics.n_predictions ?? null,
        n_subjects: pipeline.report?.n_subjects ?? pipeline.meta?.dataset?.n_subjects ?? null,
        balanced_accuracy: metricValue(pipeline.report, "balanced_accuracy"),
        macro_f1: metricValue(pipeline.report, "macro_f1"),
        coverage: metricValue(pipeline.report, "coverage"),
        n_failures: pipeline.metrics.n_failures ?? null,
      } : null,
      gate,
      reviewers_invoked: meta.reviewers_invoked ?? null,
      gate: meta.gate ?? null,
      asset_gate: (meta.asset_gates ?? []).map((gate) => ({
        step: gate.id,
        passed: gate.passed,
        manifest_count: gate.manifest_count,
        run_test: gate.run_test,
        errors: gate.errors,
      })),
      revision: meta.revision ? {
        max_revision_rounds: meta.revision.max_revision_rounds,
        n_revisions: meta.revision.n_revisions,
        review_rounds: meta.revision.rounds?.length ?? null,
        exhausted: meta.revision.exhausted,
        on_exhausted: meta.revision.on_exhausted ?? null,
      } : null,
      vote: meta.vote ? {
        round: meta.vote.round,
        passed: meta.vote.passed,
        pass_count: meta.vote.pass_count,
        n_reviewers: meta.vote.n_reviewers,
        blocked_by_severity: meta.vote.blocked_by_severity,
        disagreement: meta.vote.disagreement,
      } : null,
    };
    if (!args.json) {
      const lines = [
        `run: ${result.run_id}  status: ${result.status}  wall: ${result.wall_clock_s}s`,
        `experiment: ${result.experiment_id}  arm: ${result.arm?.id ?? "—"}`,
      ];
      if (result.pipeline) {
        lines.push(`pipeline: BA=${result.pipeline.balanced_accuracy} F1=${result.pipeline.macro_f1} coverage=${result.pipeline.coverage} n=${result.pipeline.n_trials}`);
      }
      if (result.vote) {
        lines.push(`vote: ${result.vote.passed ? "PASS" : "FAIL"} round=${result.vote.round} pass=${result.vote.pass_count}/${result.vote.n_reviewers} reviewers=${(result.reviewers_invoked ?? []).join(",")}`);
      }
      if (result.revision) {
        lines.push(`revision: ${result.revision.n_revisions}/${result.revision.max_revision_rounds} rounds=${result.revision.review_rounds} exhausted=${result.revision.exhausted}`);
      }
      if (gate) lines.push(`gate: ${gate.summary ?? `exit ${gate.code}`}`);
      if (result.asset_gate.length > 0) {
        lines.push(`asset gate: ${result.asset_gate.every((g) => g.passed) ? "PASS" : "FAIL"} `
          + `(${result.asset_gate.map((g) => `${g.step}:${g.passed ? "pass" : "fail"}`).join(", ")})`);
      }
      print(lines.join("\n"), false);
    } else {
      print(result, true);
    }
    return result.status === "completed" ? 0 : 1;
  }

  if (cmd === "cost") {
    const dir = runsDir(args);
    if (!existsSync(dir)) { print([], args.json); return 0; }
    const rows = readdirSync(dir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => {
        const metaPath = join(dir, d.name, "meta.json");
        const metricsPath = join(dir, d.name, "metrics.json");
        if (!existsSync(metaPath)) return null;
        const meta = readJson(metaPath);
        const metrics = existsSync(metricsPath) ? readJson(metricsPath) : null;
        return {
          run_id: meta.run_id ?? d.name,
          experiment_id: meta.experiment_id ?? null,
          status: meta.status ?? null,
          wall_clock_s: meta.wall_clock_s ?? null,
          n_llm_calls: metrics?.n_llm_calls ?? meta.usage?.llm_calls ?? null,
          n_tool_calls: metrics?.n_tool_calls ?? meta.n_tool_calls ?? null,
          total_tokens: metrics?.tokens?.total_tokens ?? meta.usage?.total_tokens ?? null,
          n_failures: meta.failures?.length ?? null,
        };
      })
      .filter(Boolean)
      .sort((a, b) => String(a.run_id).localeCompare(String(b.run_id)));
    print(rows, args.json);
    return 0;
  }

  throw new Error(`unknown command: ${cmd}`);
}

main().then((code) => process.exit(code)).catch((err) => {
  process.stderr.write(`analagent: ${err.message}\n\n${usage()}`);
  process.exit(2);
});
