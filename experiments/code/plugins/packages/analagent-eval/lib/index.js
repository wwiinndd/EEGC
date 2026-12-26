import { spawn } from "node:child_process";
import { resolve } from "node:path";

export const name = "analagent-eval";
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

function run(command, args, cwd) {
  return new Promise((resolvePromise) => {
    const child = spawn(command, args, { cwd, shell: false });
    let stdout = "", stderr = "";
    child.stdout.on("data", (c) => { stdout += c; });
    child.stderr.on("data", (c) => { stderr += c; });
    child.on("close", (code) => resolvePromise({ code, stdout, stderr }));
  });
}

export function apply(ctx, config = {}) {
  const root = config.root ?? process.env.ANALAGENT_ROOT ?? process.cwd();
  const runsRoot = config.runsRoot ?? "runs";
  const python = config.python ?? "python3";
  ctx.tools.register(tool(
    "analagent_eval",
    "对一个 run 跑最小门禁（check_min_gate.py）并返回结果。",
    {
      run_id: { type: "string", required: true },
      subset: { type: "string", description: "subset manifest 路径" },
    },
    "object",
    async (args) => {
      const subset = resolve(root, args.subset ?? "data/subsets/smoke-bnci2014-004-s3.json");
      const runDir = resolve(root, runsRoot, args.run_id);
      const r = await run(python, ["tools/check_min_gate.py", "--subset", subset, "--run", runDir], root);
      return { code: r.code, stdout: r.stdout, stderr: r.stderr };
    },
  ));
}
