import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { runExperiment } from "./runner.js";
import { DEFAULT_PROMPTS_DIR, listBuiltinRoles, resolveRolePrompt } from "./roles.js";

export const name = "analagent-core";
export const inject = ["tools"];

function tool(name, description, params, outputType, execute) {
  const properties = {};
  const required = [];
  for (const [key, spec] of Object.entries(params ?? {})) {
    properties[key] = { ...spec };
    if (properties[key].required) { required.push(key); delete properties[key].required; }
  }
  return {
    name, description, parameters: { type: "object", properties, required, additionalProperties: false },
    output: { schema: { type: outputType }, render: (_a, v) => [{ type: "text", text: JSON.stringify(v) }] },
    execute,
  };
}

export function apply(ctx, config = {}) {
  const defaults = {
    root: process.env.ANALAGENT_ROOT ?? process.cwd(), runsRoot: "runs", profile: "analagent",
    dshBin: process.env.DSH_BIN ?? "dsh", dshHome: process.env.DSH_HOME,
    promptsDir: process.env.ANALAGENT_PROMPTS_DIR ?? DEFAULT_PROMPTS_DIR,
    ...config,
  };
  const api = {
    async run(specPath, opts = {}) {
      return runExperiment(resolve(defaults.root, specPath), { ...defaults, ...opts });
    },
    status(runId) {
      const p = join(resolve(defaults.root, defaults.runsRoot), runId, "meta.json");
      if (!existsSync(p)) return null;
      return JSON.parse(readFileSync(p, "utf8"));
    },
    roles() {
      return {
        prompts_dir: defaults.promptsDir,
        roles: listBuiltinRoles(defaults.promptsDir),
      };
    },
    rolePrompt(role) {
      const rp = resolveRolePrompt({
        root: defaults.root, role, promptsDir: defaults.promptsDir,
      });
      return { role, ...rp };
    },
    cost() {
      const dir = resolve(defaults.root, defaults.runsRoot);
      if (!existsSync(dir)) return [];
      return readdirSync(dir, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => {
        const p = join(dir, d.name, "meta.json");
        if (!existsSync(p)) return null;
        const m = JSON.parse(readFileSync(p, "utf8"));
        return {
          run_id: m.run_id, experiment_id: m.experiment_id, wall_clock_s: m.wall_clock_s,
          status: m.status, n_llm_calls: m.usage?.llm_calls ?? null,
          total_tokens: m.usage?.total_tokens ?? null, n_tool_calls: m.n_tool_calls ?? null,
        };
      }).filter(Boolean);
    },
  };
  ctx.provide("analagent", api);

  ctx.tools.register(tool(
    "analagent_run",
    "运行一个 analagent/experiment/v1 实验 spec（command/role/plan/report/vote/asset step + depends_on DAG）。"
      + " 角色 step 可省略 role_prompt_file，使用插件内置的 captain/carpenter/sailor0-2 prompt。",
    {
      experiment: { type: "string", required: true, description: "spec 路径" },
      dry_run: { type: "boolean", description: "只校验 spec 与 role prompt，不执行" },
      run_id: { type: "string", description: "指定 run_id（默认按 spec.id + 时间生成）" },
      profile: { type: "string", description: "DSH profile（默认 analagent）" },
      dsh_home: { type: "string", description: "隔离 DSH_HOME" },
      prompts_dir: { type: "string", description: "覆盖内置角色 prompt 目录" },
    },
    "object",
    async (args) => api.run(args.experiment, {
      dryRun: Boolean(args.dry_run),
      runId: args.run_id,
      profile: args.profile,
      dshHome: args.dsh_home,
      promptsDir: args.prompts_dir,
    }),
  ));
  ctx.tools.register(tool(
    "analagent_roles",
    "列出插件内置的 agent 角色与 prompt hash；给 role 时返回该角色的 prompt 全文。",
    {
      role: { type: "string", description: "角色名（captain/carpenter/sailor0/sailor1/sailor2）" },
    },
    "object",
    async (args) => {
      if (args.role) return api.rolePrompt(args.role);
      return api.roles();
    },
  ));
  ctx.tools.register(tool(
    "analagent_status",
    "读取一个 analagent run 的 meta.json。",
    { run_id: { type: "string", required: true } },
    "object",
    async (args) => {
      const m = api.status(args.run_id);
      if (!m) throw new Error(`run not found: ${args.run_id}`);
      return m;
    },
  ));
  ctx.tools.register(tool(
    "analagent_cost",
    "列出 runs/ 下的 run 级成本摘要。",
    {},
    "array",
    async () => api.cost(),
  ));
}
