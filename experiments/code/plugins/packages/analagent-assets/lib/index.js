import { existsSync, readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import { basicErrors, bundleHash, loadManifest } from "./hash.js";

export const name = "analagent-assets";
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

function shaFile(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

export function validateManifest(path, root = process.cwd()) {
  const data = loadManifest(path);
  const errors = basicErrors(data);
  if (!errors.length) {
    for (const asset of data.assets) {
      const assetPath = resolve(root, asset.path);
      if (!existsSync(assetPath)) errors.push(`asset ${asset.id}: 文件不存在 ${assetPath}`);
      else if (shaFile(assetPath) !== String(asset.sha256).replace(/^sha256:/, "")) {
        errors.push(`asset ${asset.id}: sha256 不符`);
      }
    }
  }
  return { id: data.id, hash: errors.length ? null : bundleHash(data), errors };
}

export function apply(ctx, config = {}) {
  const root = config.root ?? process.env.ANALAGENT_ROOT ?? process.cwd();
  ctx.tools.register(tool(
    "analagent_asset_hash",
    "计算 asset_bundle/v1 manifest 的确定性 sha256 hash。",
    { manifest: { type: "string", required: true, description: "manifest 路径" } },
    "object",
    async (args) => {
      const manifest = resolve(root, args.manifest);
      const data = loadManifest(manifest);
      const errors = basicErrors(data);
      if (errors.length) throw new Error(errors.join("; "));
      return { id: data.id, hash: bundleHash(data) };
    },
  ));
  ctx.tools.register(tool(
    "analagent_asset_validate",
    "校验 asset_bundle/v1 manifest 的结构、文件与 sha256。",
    { manifest: { type: "string", required: true, description: "manifest 路径" } },
    "object",
    async (args) => validateManifest(resolve(root, args.manifest), root),
  ));
}
