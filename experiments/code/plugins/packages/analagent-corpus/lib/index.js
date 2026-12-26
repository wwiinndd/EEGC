import { resolve } from "node:path";
import { loadChunks, queryChunks } from "./query.js";

export const name = "analagent-corpus";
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
  // Roles run with cwd = runs/<run_id>/roles/<role>/, so relative data paths
  // must be anchored at the experiment root (set by @analagent/core).
  const root = config.root ?? process.env.ANALAGENT_ROOT ?? process.cwd();
  const defaultIndex = resolve(root, config.indexPath ?? "corpus/index/chunks.jsonl");
  ctx.tools.register(tool(
    "analagent_corpus_query",
    "在 AB-A0 的离线语料索引中检索；返回 doc_id/页码/片段。",
    {
      query: { type: "string", required: true, description: "检索词" },
      top_k: { type: "integer", description: "返回条数（默认 5）" },
      index: { type: "string", description: "chunks.jsonl 路径（相对实验根）" },
    },
    "array",
    async (args) => {
      const indexPath = args.index ? resolve(root, args.index) : defaultIndex;
      const rows = loadChunks(indexPath);
      return queryChunks(rows, args.query, args.top_k ?? 5).map(({ score, row }) => ({
        score, doc_id: row.doc_id, page: row.page, title: row.title, snippet: row.text.slice(0, 600),
      }));
    },
  ));
}
