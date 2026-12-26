// asset_bundle/v1 canonical hash — must stay byte-compatible with tools/resolve_state.py.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import YAML from "yaml";

const ASSET_HASH_KEYS = ["id", "type", "path", "sha256", "entrypoint", "license", "data_ids"];

export function canonicalJson(value) {
  return JSON.stringify(sortDeep(value));
}

function sortDeep(value) {
  if (Array.isArray(value)) return value.map(sortDeep);
  if (value && typeof value === "object") {
    const out = {};
    for (const key of Object.keys(value).sort()) out[key] = sortDeep(value[key]);
    return out;
  }
  return value;
}

export function normalizeSha(value) {
  return String(value).startsWith("sha256:") ? String(value).slice(7) : String(value);
}

export function bundlePayload(data) {
  const assets = [...data.assets]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map((a) => {
      const item = {};
      for (const key of ASSET_HASH_KEYS) if (a[key] !== undefined) item[key] = a[key];
      item.sha256 = normalizeSha(item.sha256);
      if (item.data_ids) item.data_ids = [...new Set(item.data_ids)].sort();
      return item;
    });
  const parents = [...(data.parent_bundles ?? [])]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map((p) => ({ id: p.id, hash: p.hash }));
  return {
    schema: data.schema,
    kind: data.kind,
    generated_by: data.generated_by,
    generation_phase: data.generation_phase,
    parent_bundles: parents,
    source_refs: [...new Set(data.source_refs ?? [])].sort(),
    data_scope: [...new Set(data.data_scope ?? [])].sort(),
    assets,
    review: { status: data.review.status },
  };
}

export function hashCanonical(value) {
  return "sha256:" + createHash("sha256").update(Buffer.from(canonicalJson(value), "utf8")).digest("hex");
}

export function bundleHash(data) {
  return hashCanonical(bundlePayload(data));
}

export function loadManifest(path) {
  return YAML.parse(readFileSync(path, "utf8"));
}

export function basicErrors(data) {
  const errors = [];
  if (data?.schema !== "asset_bundle/v1") errors.push("schema 必须是 asset_bundle/v1");
  if (!data?.id) errors.push("缺 id");
  if (!Array.isArray(data?.assets) || data.assets.length === 0) errors.push("assets 必须非空");
  const ids = (data?.assets ?? []).map((a) => a.id);
  const dup = ids.filter((id, i) => ids.indexOf(id) !== i);
  if (dup.length) errors.push(`assets.id 重复: ${[...new Set(dup)].join(", ")}`);
  if (!data?.review?.status) errors.push("缺 review.status");
  return errors;
}
