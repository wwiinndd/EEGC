// Built-in role prompts for the ANALAgent plugin.
//
// The plugin is the canonical home of the five agent roles:
// captain / carpenter / sailor0 / sailor1 / sailor2.
// Specs may omit `role_prompt_file`; the runner then resolves
// `<promptsDir>/<role>.md`, where promptsDir defaults to this package's
// `prompts/` directory. Explicit paths remain supported for experiments that
// need to pin a different prompt revision.
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_PROMPTS_DIR = join(HERE, "..", "prompts");

const ROLE_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

export function sha256Text(text) {
  return createHash("sha256").update(String(text), "utf8").digest("hex");
}

export function sha256File(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

export function assertRoleName(role) {
  if (typeof role !== "string" || !ROLE_RE.test(role) || role.includes("..")) {
    throw new Error(`非法角色名: ${JSON.stringify(role)}（只允许字母/数字/._-，且不能含 ..）`);
  }
}

function promptTitle(text, fallback) {
  const line = String(text).split(/\r?\n/).find((l) => /^#\s+/.test(l.trim()));
  return line ? line.trim().replace(/^#\s+/, "") : fallback;
}

export function listBuiltinRoles(promptsDir = DEFAULT_PROMPTS_DIR) {
  if (!existsSync(promptsDir)) return [];
  return readdirSync(promptsDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".md"))
    .map((entry) => {
      const role = entry.name.slice(0, -3);
      const path = join(promptsDir, entry.name);
      const text = readFileSync(path, "utf8");
      return {
        role,
        path,
        source: `builtin:${role}`,
        sha256: sha256Text(text.trimEnd()),
        file_sha256: sha256File(path),
        title: promptTitle(text, role),
      };
    })
    .sort((a, b) => a.role.localeCompare(b.role));
}

/**
 * Resolve the role prompt for one role step.
 *
 * @param {object} opts
 * @param {string} opts.root        Experiment root (for explicit relative paths).
 * @param {string} opts.role        Role name, also the cwd subdirectory.
 * @param {string} [opts.rolePromptFile] Explicit repo-relative prompt path.
 * @param {string} [opts.promptsDir] Built-in prompt directory.
 * @returns {{text:string, sha256:string, source:string, path:string, builtin:boolean}}
 */
export function resolveRolePrompt({
  root = process.cwd(),
  role,
  rolePromptFile,
  promptsDir = DEFAULT_PROMPTS_DIR,
} = {}) {
  assertRoleName(role);
  if (rolePromptFile) {
    const path = resolve(root, rolePromptFile);
    if (!existsSync(path)) {
      const err = new Error(`角色 prompt 不存在: ${rolePromptFile}`);
      err.failureType = "missing_role_prompt";
      throw err;
    }
    const text = readFileSync(path, "utf8").trimEnd();
    return {
      text,
      sha256: sha256Text(text),
      file_sha256: sha256File(path),
      source: rolePromptFile,
      path,
      builtin: false,
    };
  }
  const path = join(promptsDir, `${role}.md`);
  if (!existsSync(path)) {
    const available = listBuiltinRoles(promptsDir).map((item) => item.role);
    const err = new Error(
      `角色 ${role} 没有内置 prompt；可用: ${available.join(", ") || "(none)"}；`
        + "或给该 step 提供 role_prompt_file",
    );
    err.failureType = "missing_role_prompt";
    throw err;
  }
  const text = readFileSync(path, "utf8").trimEnd();
  return {
    text,
    sha256: sha256Text(text),
    file_sha256: sha256File(path),
    source: `builtin:${role}`,
    path,
    builtin: true,
  };
}
