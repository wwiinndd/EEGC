"use strict";
/* Headless smoke test for src/asa/ui/web/app.js.
 *
 * A tiny DOM/fetch shim exercises the real browser script (no external deps):
 * tab rendering, topology/votes/rounds, blocking-approval modal, native picker
 * bridge, asset detail/export/delete, storage usage/limit/clear, analysis and
 * preprocessing-only requests. Run: node tests/ui_smoke.js
 */
const fs = require("fs");
const path = require("path");
const vm = require("vm");

class ClassList {
  constructor() { this.set = new Set(); }
  add(...names) { names.forEach((n) => this.set.add(n)); }
  remove(...names) { names.forEach((n) => this.set.delete(n)); }
  contains(name) { return this.set.has(name); }
  toggle(name, force) {
    const on = force === undefined ? !this.set.has(name) : !!force;
    if (on) this.set.add(name); else this.set.delete(name);
    return on;
  }
}

class Element {
  constructor(tag, id) {
    this.tagName = tag || "div";
    this.id = id || "";
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.classList = new ClassList();
    this._text = "";
    this.innerHTML = "";
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.placeholder = "";
    this.options = [];
    this.onclick = null;
    this.onchange = null;
    this._childrenBySelector = {};
    this._attrs = {};
    this.checked = false;
  }
  set textContent(v) { this._text = v === null || v === undefined ? "" : String(v); this.children = []; }
  get textContent() {
    if (this._text) return this._text;
    return [this._html || "", ...this.children.map((c) => c.textContent)]
      .filter(Boolean).join(" ");
  }
  set innerHTML(v) {
    this._html = v === null || v === undefined ? "" : String(v);
    this._text = "";
    if (!this._html) this.children = [];
  }
  get innerHTML() { return this._html || ""; }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(type, fn) { this["on" + type] = fn; }
  listener(type) { return this["on" + type]; }
  setAttribute(name, value) { this._attrs[name] = String(value); }
  getAttribute(name) { return Object.prototype.hasOwnProperty.call(this._attrs, name) ? this._attrs[name] : null; }
  focus() { this.focused = true; }
  querySelector(sel) {
    if (!this._childrenBySelector[sel]) this._childrenBySelector[sel] = new Element("small", "");
    return this._childrenBySelector[sel];
  }
  querySelectorAll() { return []; }
}

const registry = new Map();
function el(id) {
  if (!registry.has(id)) registry.set(id, new Element("div", id));
  return registry.get(id);
}
function makeSelect(id, values, current) {
  const e = el(id);
  e.options = values.map((v) => ({ value: v, disabled: false }));
  e.value = current || values[0];
  return e;
}

const storageParts = [
  { value: "runs", checked: true },
  { value: "cache", checked: true },
  { value: "history", checked: true },
  { value: "imports", checked: true },
  { value: "assets", checked: false },
];

const calls = [];
let API_HINT = "";
let DATA_ROOT = "/tmp/root";
let STORAGE_MAX = 54;
const eventListeners = {};
function usage(overrides) {
  return Object.assign({
    ok: true, data_root: DATA_ROOT, limit_gb: 5, limit_bytes: 5 * 1024 ** 3,
    used_bytes: 1024 ** 3, used_gb: 1, over_limit: false,
    disk_available: true, disk_total_gb: 100, disk_used_gb: 40, disk_free_gb: 60,
    recommended_fraction: 0.9, recommended_limit_gb: STORAGE_MAX,
    max_limit_gb: STORAGE_MAX, max_limit_bytes: STORAGE_MAX * 1024 ** 3,
    config_limit_gb: null, effective_limit_gb: 5,
    limit_source: "recommended_default", limit_warning: null,
    requested_limit_gb: null, over_recommended: false,
    over_max: false, adopt_available: false,
    categories: { runs: { bytes: 1024 ** 3, files: 3 }, assets: { bytes: 2048, files: 2 } },
    ledger_lines: 4,
  }, overrides || {});
}

const asset = {
  name: "demo", version: "1", asset_class: "full", ba: 0.81, auc: 0.9, n: 40,
  license: null, adaptation: "none", requires_batch: false,
  apply_modes: ["batch", "single", "segment"], size_bytes: 2048, n_files: 2,
  path: "/tmp/root/assets/demo",
};

const knowledgePack = {
  layer: "base", pack_id: "demo-base", title: "Demo Base", version: 1,
  version_str: "1.0.0", content_hash: "abcdef0123456789",
  base_pack_id: null, base_version: null, n_entries: 2, license: "CC-BY-4.0",
  path: "/tmp/root/knowledge/packs/demo-base",
};

function respond(method, payload) {
  switch (method) {
    case "state":
      return { status: "idle", phase: "idle", round: 0, rounds_total: 0, rounds_remaining: 0,
               message: "", ba: null, error: null, agents: {}, votes: {}, pending_approval: null };
    case "get_settings":
      return { data_root: DATA_ROOT, base_url: "https://api.deepseek.com", model: "deepseek-chat",
               storage_limit_gb: null, auto_approve: true, language: "zh", help_seen: true,
               api_key: "", api_key_hint: API_HINT };
    case "list_assets":
      return [asset];
    case "list_knowledge_packs":
      return { ok: true, root: "/tmp/root/knowledge",
               exports_dir: "/tmp/root/knowledge/exports", packs: [knowledgePack] };
    case "export_knowledge_pack":
      return { ok: true, path: "/tmp/root/knowledge/exports/demo-base-1.0.0.zip",
               result: { path: "/tmp/root/knowledge/exports/demo-base-1.0.0.zip",
                         layer: payload.layer, pack_id: payload.pack_id,
                         version: 1, version_str: "1.0.0",
                         license: payload.license || "CC-BY-4.0", n_files: 5,
                         total_bytes: 1024, content_hash: "abcdef0123456789",
                         manifest_sha256: "1234567890abcdef" } };
    case "import_knowledge_pack":
      if (payload.src === "/tmp/bad-knowledge.zip") {
        return { ok: false, code: "F-002",
                 message: "knowledge MANIFEST content_hash mismatch",
                 detail: { reason: "HASH_MISMATCH" } };
      }
      if (payload.on_conflict === "reject") {
        return { ok: false, code: "F-042",
                 message: "knowledge pack already exists: demo-base",
                 detail: { reason: "VERSION_CONFLICT", pack_id: "demo-base" } };
      }
      return { ok: true, result: {
        pack_id: "demo-base", requested_pack_id: "demo-base", renamed: false,
        layer: "base", version: 1, version_str: "1.0.0", license: "CC-BY-4.0",
        n_files: 5, content_hash: "abcdef0123456789",
        dir: "/tmp/root/knowledge/packs/demo-base" } };
    case "storage_report":
      return Object.assign(usage(), {
        exports: {
          rows: [{ schema: "asa.exports/v1", kind: "asset", source_path: "/tmp/root/assets/demo",
                   export_path: "/tmp/root/exports/demo-1.zip", flow_id: "FLOW-1",
                   size: 2048, sha256: "abcdef0123456789", actor: "user" }],
          check: { ok: [{ path: "/tmp/root/exports/demo-1.zip" }], missing: [], changed: [],
                   all_ok: true },
          current_flow: "FLOW-1", count: 1,
          current: [{ kind: "asset", export_path: "/tmp/root/exports/demo-1.zip" }],
        },
        apply_outputs: [
          { path: "/tmp/root/runs/apply/half", flow_id: "FLOW-1", state: "start" },
          { path: "/tmp/root/runs/apply/done", flow_id: "FLOW-1", state: "done" },
        ],
        flows: [{ flow_id: "FLOW-1", dir: "/tmp/root/runs/flows/FLOW-1", phase: "interrupted",
                  finalized_status: "interrupted", finalized_at: "2026-12-01T00:00:00Z",
                  reason: "normal shutdown", deleted_files: 4, deleted_bytes: 4096,
                  kept_exports: 1, apply: { kept: ["/tmp/root/runs/apply/done"],
                  deleted: ["/tmp/root/runs/apply/half"] }, flow_dir_bytes: 2048,
                  flow_dir_files: 2, is_current: false, exports: 1, exported_sources: 1,
                  apply_outputs: [{ path: "/tmp/root/runs/apply/half", state: "start",
                                    flow_id: "FLOW-1" }] }],
        interrupted: ["FLOW-1"],
        last_finalize: { status: "interrupted", deleted_files: 4, deleted_bytes: 4096,
                         kept_exports: ["/tmp/root/exports/demo-1.zip"],
                         apply: { kept: ["/tmp/root/runs/apply/done"],
                                  deleted: ["/tmp/root/runs/apply/half"] },
                         deleted: ["/tmp/root/runs/flows/FLOW-1/logs/x"] },
      });
    case "recovery_report":
      return { ok: true, has_changes: true,
               recovery: { reaped: { interrupted: ["FLOW-1"], killed: [] },
                           apply: { kept: ["/tmp/root/runs/apply/done"],
                                    deleted: ["/tmp/root/runs/apply/half"] },
                           recover: { removed_tmp: ["/tmp/x.tmp"], released_locks: ["/tmp/lock"] } },
               reaped: { interrupted: ["FLOW-1"], killed: [] },
               apply: { kept: ["/tmp/root/runs/apply/done"],
                        deleted: ["/tmp/root/runs/apply/half"] },
               recover: { removed_tmp: ["/tmp/x.tmp"], released_locks: ["/tmp/lock"] },
               finalized: [{ flow_id: "FLOW-1", finalized_status: "interrupted",
                             deleted_files: 4, deleted_bytes: 4096, kept_exports: 1,
                             reason: "normal shutdown" }],
               interrupted: [],
               apply_outputs: [{ path: "/tmp/root/runs/apply/half", state: "start" }],
               last_finalize: null };
    case "list_flows":
      return [{ flow_id: "FLOW-1", phase: "interrupted", finalized_status: "interrupted",
                exports: 1, apply_outputs: [] }];
    case "cleanup_apply_outputs":
      return { ok: true, result: { kept: ["/tmp/root/runs/apply/done"],
                                   deleted: ["/tmp/root/runs/apply/half"], changed: true },
               apply_outputs: [{ path: "/tmp/root/runs/apply/done", state: "done" }] };
    case "reset_preview":
      return { ok: true, flow_id: "FLOW-1",
               flow: { phase: "interrupted", finalized_status: "interrupted" },
               archive: { path_hint: "/tmp/root/history/FLOW-1-<timestamp>.zip",
                          files: 3, bytes: 300, entries: [], skipped: [], assets: [] },
               delete: [{ kind: "flow_dir", path: "/tmp/root/runs/flows/FLOW-1",
                          bytes: 2048, files: 2 },
                        { kind: "asset", path: "/tmp/root/assets/unexported",
                          bytes: 1024, files: 1 }],
               delete_bytes: 3072, delete_files: 3,
               keep: [{ kind: "export", path: "/tmp/root/exports/demo-1.zip" }],
               shared_keep: ["cache", "knowledge", "exports"],
               exports: [], apply_outputs: [], warning: "重置不可撤销" };
    case "reset_flow":
      return { ok: true, result: { status: "reset", deleted_files: 3, deleted_bytes: 3072,
                                   archive: { path: "/tmp/root/history/FLOW-1-1.zip" } } };
    case "choose_path":
      return { ok: true, path: "/tmp/picked" };
    case "asset_detail":
      return { ok: true, detail: Object.assign({ files: [{ path: "asset.json", size: 12 }],
               validation: { protocol: "holdout", selection: "dev inner-CV",
                             evaluation_kind: "holdout",
                             metrics: { balanced_accuracy: 0.81, auc: 0.9 } },
               raw: { schema_version: "asa.asset/v1", name: "demo",
                      validation: { protocol: "holdout", selection: "dev inner-CV",
                                    metrics: { balanced_accuracy: 0.81 } } } }, asset) };
    case "export_asset":
      return { ok: true, path: "/tmp/out.zip", result: { path: "/tmp/out.zip", n_files: 2 } };
    case "import_asset":
      return { ok: true, result: { name: payload.name || "imported", version: "1",
                                   dir: "/tmp/root/assets/imported", license: payload.license,
                                   imported_from: { source: payload.src } } };
    case "delete_asset":
      return { ok: true, deleted: payload.path, bytes: 2048, n_files: 2 };
    case "set_storage_limit":
      if (payload.storage_limit_gb === null || payload.storage_limit_gb === "") {
        return usage({ limit_gb: STORAGE_MAX, effective_limit_gb: STORAGE_MAX,
                       config_limit_gb: null, limit_source: "recommended_default" });
      }
      return usage({ limit_gb: payload.storage_limit_gb,
                     effective_limit_gb: payload.storage_limit_gb,
                     config_limit_gb: payload.storage_limit_gb,
                     limit_source: "explicit",
                     requested_limit_gb: payload.storage_limit_gb });
    case "adopt_storage_max":
      return usage({ limit_gb: 54, effective_limit_gb: 54, config_limit_gb: 54,
                     limit_source: "explicit", over_max: false,
                     adopt_available: false, adopted: true, saved: true,
                     storage_limit_gb: 54 });
    case "clear_storage":
      return { ok: true, result: { deleted_bytes: 4096, deleted_files: 2, parts: payload.parts },
               usage: usage({ used_bytes: 0, categories: {} }) };
    case "inspect_windows":
      return { ok: true, result: { units: [{ unit_id: "u1", subject: "s1", n_windows: 3 }] } };
    case "apply":
      if (payload.input === "/tmp/busy") {
        return { ok: false, code: "F-323", message: "另一个操作正在进行：build",
                 detail: { reason: "BUSY" } };
      }
      return { ok: true, out: "/tmp/apply", report: {
        status: "ok", n_units: 2, n_windows: 6, mode: "batch",
        external_evaluation: { enabled: true, role: "reference", n_matched: 2, n_unmatched: 0,
                               n_unknown_class: 0, metrics: { balanced_accuracy: 0.8, kappa: 0.6,
                               roc_auc: 0.9, ci_method: "subject_bootstrap" } },
        units: [{ unit_id: "u1", subject: "s1", n_windows: 3, predicted: "normal",
                  predicted_code: "1", confidence: 0.8, reference_label: "1" },
                { unit_id: "u2", subject: "s2", n_windows: 3, predicted: "abnormal",
                  predicted_code: "0", confidence: 0.7, reference_label: "0" }] } };
    case "only_preprocess":
      return { ok: true, out: "/tmp/prep", report: {
        status: "partial", n_ok: 2, n_units: 2, n_windows: 6, n_errors: 1,
        errors: [{ unit_id: "bad" }], export: { path: "/tmp/exported" } } };
    case "decide_approval":
      return { ok: true, decision: payload };
    case "inspect":
      return { ok: true, format: "array_npz", units: 27, subjects: 9,
               classes: ["0", "1"], sfreq: 200, channels: ["C3", "C4", "Cz", "Pz"],
               sample_units: ["0", "1"], import: { source_path: payload.path,
               already_registered: false } };
    case "import_data":
      return { ok: true, import: { source_path: payload.src, kind: payload.kind } };
    case "preprocess_import":
      return { ok: true, summary: { src: payload.src, out_dir: "/tmp/root/runs/import-preprocess/wiz1",
               n_units: 27, n_windows: 27, dims: [4, 400], sfreq: 200,
               labels_from_table: 0, labels_path: "/tmp/root/runs/import-preprocess/wiz1/labels.csv" },
               result: { out_dir: "/tmp/root/runs/import-preprocess/wiz1" },
               labels_path: "/tmp/root/runs/import-preprocess/wiz1/labels.csv",
               import: { source_path: payload.src } };
    case "validate_preprocessed":
      return { ok: true, valid: true,
               summary: { path: payload.path, n_units: 27, n_windows: 27,
                          dims: [4, 400], sfreq: 200,
                          manifest_sha256: "abcdef0123456789", report_sha256: "1234567890abcdef" },
               labels: { table_labels: 27, n_missing: 0, missing: [] },
               checks: { shape: true, units: true, labels: true } };
    case "build_preprocessed":
      return { ok: true, message: "started", flow_id: "FLOW-WIZ",
               split_mode: payload.split_mode, input_type: "preprocessed" };
    case "build":
      return { ok: true, message: "started", flow_id: "FLOW-WIZ",
               split_mode: payload.split_mode, input_type: "raw" };
    case "cancel_build":
      return { ok: true, interrupted: true, flow_id: "FLOW-RUN",
               cleanup: { deleted_files: 2, deleted_bytes: 2048, kept_exports: 1 } };
    case "save_settings":
      if (payload && payload.api_key) {
        API_HINT = "***" + String(payload.api_key).slice(-4);
      }
      if (payload && payload.data_root) {
        DATA_ROOT = payload.data_root;
        // Simulate another disk with a smaller maximum for the sync test.
        STORAGE_MAX = String(payload.data_root).includes("small-disk") ? 7 : 54;
      }
      return respond("get_settings");
    default:
      return { ok: true };
  }
}

const sandbox = {};
sandbox.window = sandbox;
sandbox.__ASA_NO_AUTOBOOT__ = true;
sandbox.console = console;
sandbox.setTimeout = setTimeout;
sandbox.clearTimeout = clearTimeout;
sandbox.setInterval = () => 0;
sandbox.clearInterval = () => {};
sandbox.Promise = Promise;
sandbox.confirm = () => true;
sandbox.addEventListener = (type, fn) => { (eventListeners[type] = eventListeners[type] || []).push(fn); };
sandbox.fetch = async (url, opts) => {
  const method = String(url).replace(/^\/api\//, "");
  const payload = opts && opts.body ? JSON.parse(opts.body) : {};
  calls.push({ method, payload });
  return { json: async () => respond(method, payload) };
};
const tabButtons = ["build", "apply", "assets"].map((name) => {
  const e = el(`tab-${name}`);
  e.dataset.tab = name;
  return e;
});
const panelElements = ["build", "apply", "assets"].map((name) => el(`tab-${name}-panel`));
const modalElements = ["help", "settings", "approval", "asset-detail", "asset-export",
                       "asset-import", "export-all", "knowledge-export", "knowledge-import",
                       "recovery", "reset", "import-wizard"]
  .map((name) => el(`modal-${name}`));
const helpBlocks = ["start", "build", "apply", "assets"].map((name) => el(`help-${name}`));
const modalButtons = ["help", "settings"].map((name) => {
  const e = el(`btn-${name}`);
  e.dataset.modal = name;
  return e;
});
const closeButtons = ["help", "settings", "approval", "asset-detail", "asset-export",
                      "asset-import", "export-all", "knowledge-export", "knowledge-import",
                      "recovery", "reset", "import-wizard"].map((name) => {
  const e = el(`close-${name}`);
  e.dataset.close = name;
  return e;
});
const subtabButtons = ["start", "build", "apply", "assets"].map((name) => {
  const e = el(`subtab-${name}`);
  e.dataset.sub = name;
  return e;
});
const docListeners = {};
sandbox.document = {
  body: el("body"),
  querySelector(sel) {
    if (sel.startsWith("#")) return el(sel.slice(1));
    if (sel.startsWith(".node[data-agent=")) {
      const name = sel.match(/data-agent="([^"]+)"/)[1];
      const e = el(`node-${name}`);
      e.dataset.agent = name;
      return e;
    }
    return el(`q-${sel}`);
  },
  querySelectorAll(sel) {
    if (sel === ".storage-part") return storageParts;
    if (sel === "[data-tab]" || sel === ".tab") return tabButtons;
    if (sel === ".panel") return panelElements;
    if (sel === "[data-modal]") return modalButtons;
    if (sel === "[data-close]") return closeButtons;
    if (sel === ".subtab") return subtabButtons;
    if (sel === ".modal") return modalElements;
    return [];
  },
  addEventListener(type, fn) { (docListeners[type] = docListeners[type] || []).push(fn); },
  createElement(tag) { return new Element(tag, ""); },
};

modalElements.forEach((m) => { m.classList.add("hidden"); m.style.display = "none"; });
el("tab-build-panel").classList.add("active");
el("tab-build").classList.add("active");
el("build-result").classList.add("hidden");
el("apply-result").classList.add("hidden");

// selects used by the UI
makeSelect("apply-asset", [], "");
makeSelect("apply-mode", ["batch", "single", "segment"], "batch");
makeSelect("apply-op", ["analysis", "preprocess"], "analysis");
makeSelect("export-format", ["zip", "dir"], "zip");
makeSelect("split-mode", ["manual", "kfold", "loso"], "manual");
makeSelect("build-input-type", ["raw"], "raw");
makeSelect("import-src-type", ["auto", "array_npz", "array_npy", "eeglab", "bids", "raw"], "auto");
makeSelect("import-split-mode", ["manual", "kfold", "loso"], "manual");
makeSelect("profile-unit", ["auto", "recording", "trial", "epoch"], "auto");
makeSelect("profile-array", ["passthrough", "single"], "passthrough");

const code = fs.readFileSync(path.join(__dirname, "..", "src", "asa", "ui", "web", "app.js"), "utf8");
vm.runInNewContext(code, sandbox, { filename: "app.js" });
const asa = sandbox.__ASA__;
const document = sandbox.document;

function assert(cond, msg) {
  if (!cond) throw new Error("FAIL: " + msg);
  console.log("ok:", msg);
}
function last(method) {
  for (let i = calls.length - 1; i >= 0; i--) if (calls[i].method === method) return calls[i];
  return null;
}
async function tick() { await new Promise((r) => setTimeout(r, 30)); }

(async function main() {
  await tick();
  assert(typeof asa === "object" && asa, "app.js exposes window.__ASA__");
  await asa.init();
  assert(calls.some((c) => c.method === "recovery_report"), "init reads the startup recovery report");
  assert(calls.some((c) => c.method === "list_assets"), "init lists assets");
  assert(calls.some((c) => c.method === "storage_report"), "init reads storage usage");
  assert(!el("modal-recovery").classList.contains("hidden"), "startup reaper result opens the recovery modal");
  assert(el("recovery-summary").textContent.includes("中断 flow"), "recovery summary shows what was interrupted");
  assert(el("recovery-finalized").children.length >= 1, "recovery modal lists finalized/cleanup rows");
  asa.dismissRecovery();
  assert(el("modal-recovery").classList.contains("hidden"), "recovery modal can be dismissed");
  await asa.loadSettings();
  assert(calls.some((c) => c.method === "get_settings"), "settings load on demand");

  // true modal dialogs: top-bar buttons, overlay, Esc, no tab-panel residue
  const activeTab = tabButtons.find((b) => b.classList.contains("active"));
  assert(activeTab && activeTab.dataset.tab === "build", "build tab starts active");
  el("btn-help").onclick();
  assert(!el("modal-help").classList.contains("hidden") &&
         el("modal-help").style.display === "flex" &&
         el("modal-help").getAttribute("aria-hidden") === "false",
         "help top-bar button opens a real modal overlay");
  assert(document.body.classList.contains("modal-open"), "modal locks background scroll");
  assert(tabButtons.filter((b) => b.classList.contains("active")).length === 1 &&
         tabButtons.find((b) => b.classList.contains("active")).dataset.tab === "build",
         "opening help does not change the active tab");
  assert(panelElements.filter((p) => p.classList.contains("active")).length === 1,
         "no stale tab panel remains active while the modal is open");
  el("close-help").onclick();
  assert(el("modal-help").classList.contains("hidden") && !document.body.classList.contains("modal-open"),
         "help close button hides the overlay and unlocks scroll");

  el("btn-settings").onclick();
  await tick();
  assert(!el("modal-settings").classList.contains("hidden"), "settings top-bar button opens the modal");
  el("btn-settings").onclick();  // open again; must not duplicate
  assert(asa.visibleModals().length === 1, "only one modal instance is visible");
  const escEvent = { key: "Escape", prevented: false, stopped: false,
                     preventDefault() { this.prevented = true; },
                     stopPropagation() { this.stopped = true; } };
  (docListeners.keydown || []).forEach((fn) => fn(escEvent));
  assert(el("modal-settings").classList.contains("hidden") &&
         escEvent.prevented, "Escape closes the top modal");
  el("btn-settings").onclick();
  await tick();
  el("modal-settings").onclick({ target: el("modal-settings") });
  assert(el("modal-settings").classList.contains("hidden"),
         "clicking the backdrop closes the modal");

  // interrupted status + R96 cleanup summary (t11)
  asa.renderState({ status: "interrupted", phase: "interrupted", round: 0, rounds_total: 1,
                    rounds_remaining: 0, message: "interrupted by normal shutdown",
                    flow_id: "FLOW-1", agents: {}, votes: {}, pending_approval: null,
                    cleanup: { status: "interrupted", deleted_files: 4, deleted_bytes: 4096,
                               kept_exports: ["/tmp/root/exports/demo-1.zip"],
                               apply: { kept: ["/tmp/root/runs/apply/done"],
                                        deleted: ["/tmp/root/runs/apply/half"] },
                               reason: "normal shutdown" } });
  assert(el("phase-label").textContent.includes("已中断"), "interrupted phase is visible");
  assert(el("build-result").innerHTML.includes("任务已中断"), "interrupted result card is shown");
  assert(el("build-result").innerHTML.includes("删除 4 个文件") &&
         el("build-result").innerHTML.includes("保留已导出 1"),
         "cleanup summary shows deleted vs kept counts");
  assert(el("build-result").innerHTML.includes("FLOW-1"), "interrupted flow id is visible");

  // close guard: beforeunload warns while a job is active
  asa.renderState({ status: "running", phase: "build", round: 0, rounds_total: 2,
                    rounds_remaining: 1, agents: {}, votes: {}, pending_approval: null });
  const unloadEvent = { prevented: false, returnValue: null,
                        preventDefault() { this.prevented = true; } };
  const unloadMessage = asa.beforeUnloadHandler(unloadEvent);
  assert((eventListeners.beforeunload || []).length === 1,
         "browser fallback registers the beforeunload guard");
  assert(unloadEvent.prevented && unloadEvent.returnValue === unloadMessage,
         "beforeunload warns while the job is running (cancel/wait prompt)");
  assert(asa.jobActive({ status: "running" }) && !asa.jobActive({ status: "done" }),
         "jobActive reflects running/pending only");

  // split protocol form: manual vs kfold vs LOSO conditional inputs
  assert(!el("train-path-row").classList.contains("hidden") &&
         !el("val-path-row").classList.contains("hidden") &&
         el("data-path-row").classList.contains("hidden") &&
         el("split-k-row").classList.contains("hidden"),
         "manual protocol shows train+val, hides single-data/k");
  el("split-mode").value = "kfold";
  asa.updateSplitForm();
  assert(el("train-path-row").classList.contains("hidden") &&
         el("val-path-row").classList.contains("hidden"),
         "kfold hides the manual train/val paths");
  assert(!el("data-path-row").classList.contains("hidden") &&
         !el("split-k-row").classList.contains("hidden") &&
         !el("split-seed-row").classList.contains("hidden"),
         "kfold shows single dataset + k + seed");
  el("data-path").value = "/tmp/dataset";
  el("split-k").value = "3";
  el("split-seed").value = "7";
  el("asset-name").value = "split-demo";
  const kfoldReq = asa.buildRequest();
  assert(kfoldReq.split_mode === "kfold" && kfoldReq.data === "/tmp/dataset" &&
         kfoldReq.k === 3 && kfoldReq.seed === 7,
         "kfold build request carries data/k/seed");
  assert(!asa.validateBuildRequest(kfoldReq), "kfold request validates");

  el("split-mode").value = "loso";
  asa.updateSplitForm();
  assert(!el("data-path-row").classList.contains("hidden") &&
         el("train-path-row").classList.contains("hidden") &&
         el("split-k-row").classList.contains("hidden"),
         "LOSO shows only the single dataset path");
  const losoReq = asa.buildRequest();
  assert(losoReq.split_mode === "loso" && losoReq.data === "/tmp/dataset" && !("k" in losoReq),
         "LOSO request has data and no k");

  el("split-mode").value = "manual";
  asa.updateSplitForm();
  el("train-path").value = "";
  el("val-path").value = "";
  el("asset-name").value = "split-demo";
  const manualReq = asa.buildRequest();
  assert(asa.validateBuildRequest(manualReq).includes("train 与 val"),
         "manual request without paths is rejected");
  el("split-mode").value = "kfold";
  asa.updateSplitForm();
  el("data-path").value = "";
  const badKfold = asa.buildRequest();
  assert(asa.validateBuildRequest(badKfold).includes("数据集路径"),
         "kfold request without data is rejected");
  el("data-path").value = "/tmp/dataset";
  el("split-k").value = "1";
  assert(asa.validateBuildRequest(asa.buildRequest()).includes("≥ 2"),
         "kfold k<2 is rejected in the UI");
  el("split-k").value = "3";
  const buildRes = await asa.startBuild();
  assert(buildRes && buildRes.ok, "kfold startBuild reaches the service");
  assert(last("build").payload.split_mode === "kfold" &&
         last("build").payload.data === "/tmp/dataset" &&
         last("build").payload.k === 3,
         "build API receives the kfold protocol payload");

  // storage lifecycle: flows, export ledger, cleanable apply outputs
  await asa.loadStorage();
  assert(el("storage-used").textContent.includes("1.00 GB") &&
         el("storage-limit").textContent.includes("54.00 GB") &&
         el("storage-effective").textContent.includes("5.00 GB"),
         "storage shows used / dynamic max / effective limit");
  assert(el("disk-total").textContent.includes("100 GB") &&
         el("disk-free").textContent.includes("60.00 GB"),
         "storage shows disk total and free");
  assert(el("storage-recommended").textContent.includes("54.00 GB"),
         "storage shows the 90%-of-free-disk maximum");
  assert(el("storage-fill").style.width === "2%" &&
         el("disk-fill").style.width === "40%",
         "used/max and disk usage progress bars are driven by data");
  assert(el("storage-limit-hint").textContent.includes("最大上限") &&
         el("storage-limit-hint").textContent.includes("54.00"),
         "limit hint shows the dynamic maximum");
  assert(el("btn-adopt-max-storage").classList.contains("hidden"),
         "adopt button is hidden while the config is within the maximum");
  // config > max: visible warning + adopt button; adopting persists via service
  asa.renderStorage(usage({ config_limit_gb: 999, effective_limit_gb: 54,
                            limit_gb: 54, limit_source: "clamped_to_max",
                            over_max: true, adopt_available: true,
                            limit_warning: "configured 999 GB exceeds the dynamic maximum 54 GB; clamped" }));
  assert(el("storage-limit-warning").textContent.includes("超过当前最大上限") &&
         el("storage-limit-warning").textContent.includes("未改写配置"),
         "config > max shows a visible warning");
  assert(!el("btn-adopt-max-storage").classList.contains("hidden"),
         "config > max reveals the adopt-max button");
  assert(String(el("storage-limit-input").value) === "999",
         "the clamped config is still shown (not silently rewritten)");
  el("btn-adopt-max-storage").onclick();
  await tick();
  assert(last("adopt_storage_max"), "adopt button calls /api/adopt_storage_max");
  assert(el("btn-adopt-max-storage").classList.contains("hidden"),
         "adopt button hides after the config adopts the maximum");
  await asa.loadStorage();

  assert(el("flow-list").textContent.includes("FLOW-1"), "storage page lists task flows");
  assert(el("flow-list").textContent.includes("重置"), "each flow exposes a reset action");
  assert(el("export-status-summary").textContent.includes("台账校验 正常"),
         "storage page shows export-ledger check status");
  assert(el("export-status").textContent.includes("可核对") &&
         el("export-status").textContent.includes("demo-1.zip"),
         "export ledger rows show source/target and status");
  assert(el("cleanable").textContent.includes("半成品") &&
         el("cleanable").textContent.includes("/tmp/root/runs/apply/half"),
         "storage page lists cleanable half-written apply outputs");
  assert(el("last-finalize").textContent.includes("删除 4 个文件"),
         "last cleanup summary is visible on the storage page");
  await asa.cleanupApplyOutputs();
  assert(last("cleanup_apply_outputs") && last("cleanup_apply_outputs").payload.flow_id === undefined,
         "cleanup button calls /api/cleanup_apply_outputs");
  assert(el("cleanable").textContent.includes("清理结果"), "cleanup result is reported");

  // reset: manifest preview + second confirmation
  await asa.openResetPreview("FLOW-1");
  assert(!el("modal-reset").classList.contains("hidden"), "reset manifest modal opens");
  assert(el("reset-archive").innerHTML.includes("history") &&
         el("reset-archive").innerHTML.includes("3 个小文件"),
         "reset preview shows the archive zip plan first");
  assert(el("reset-delete").innerHTML.includes("flow_dir") &&
         el("reset-delete").innerHTML.includes("unexported"),
         "reset preview lists the delete manifest");
  assert(el("reset-keep").innerHTML.includes("demo-1.zip") &&
         el("reset-keep").innerHTML.includes("共享目录保留"),
         "reset preview lists kept exports/shared dirs");
  assert(el("btn-confirm-reset").disabled === true, "confirm is disabled before the checkbox");
  el("reset-confirm").checked = true;
  asa.updateResetConfirm();
  assert(el("btn-confirm-reset").disabled === false, "checkbox enables the second confirmation");
  await asa.confirmReset();
  const resetCall = last("reset_flow");
  assert(resetCall && resetCall.payload.flow_id === "FLOW-1" && resetCall.payload.confirmed === true,
         "confirmed reset calls /api/reset_flow with confirmed=true");
  assert(el("reset-msg").textContent.includes("已归档"), "reset result shows the archive path");

  // topology: independent per-node states in analysis/verification lanes + result
  const runningDetails = {
    supervisor: { state: "closed", activity: "交接后关闭", round: 0, rounds_total: 2 },
    coordinator: { state: "working", activity: "Coordinator analysis", round: 0, rounds_total: 2 },
    analyst: { state: "waiting", activity: "", round: 0, rounds_total: 2 },
    evidence: { state: "waiting", activity: "", round: 0, rounds_total: 2 },
    method: { state: "waiting", activity: "", round: 0, rounds_total: 2 },
    build: { state: "waiting", activity: "", round: 0, rounds_total: 2 },
    result: { state: "waiting", activity: "", round: 0, rounds_total: 2 },
  };
  asa.renderTopology({ status: "running", phase: "analysis", agent_details: runningDetails,
                       votes: { evidence: "pass", method: "pass" } });
  assert(document.querySelector('.node[data-agent="supervisor"]').classList.contains("closed"),
         "supervisor shows its own closed state after handoff");
  assert(document.querySelector('.node[data-agent="coordinator"]').classList.contains("working") &&
         document.querySelector('.node[data-agent="coordinator"]')
           .querySelector(".node-activity").textContent.includes("Coordinator analysis"),
         "coordinator shows its own working state + current activity");
  assert(document.querySelector('.node[data-agent="analyst"]').classList.contains("waiting") &&
         document.querySelector('.node[data-agent="evidence"]').classList.contains("waiting") &&
         document.querySelector('.node[data-agent="method"]').classList.contains("waiting"),
         "analysis and verification lane nodes have independent waiting states");
  assert(document.querySelector('.node[data-node="build"]').classList.contains("waiting"),
         "build node waits until the build phase");
  assert(el("topo-active").textContent.includes("Coordinator"), "topology header names the active node");
  assert(el("topo-votes").textContent.includes("evidence: pass"), "votes are rendered");

  const doneDetails = JSON.parse(JSON.stringify(runningDetails));
  for (const role of ["coordinator", "analyst", "evidence", "method"]) {
    doneDetails[role] = { state: "done", activity: "完成", round: 0, rounds_total: 2 };
  }
  doneDetails.build = { state: "done", activity: "构建完成", round: 1, rounds_total: 2 };
  doneDetails.result = { state: "done", activity: "构建完成", asset_name: "tuab-hgb",
                         ba: 0.8100, round: 1, rounds_total: 2 };
  asa.renderTopology({ status: "done", phase: "done", agent_details: doneDetails,
                       votes: { evidence: "pass", method: "pass" } });
  assert(document.querySelector('.node[data-agent="evidence"]').classList.contains("done") &&
         document.querySelector('.node[data-agent="method"]').classList.contains("done"),
         "audit nodes show done, never an aggregated closed state");
  const resultNode = document.querySelector('.node[data-node="result"]');
  assert(resultNode.classList.contains("done") &&
         resultNode.querySelector(".node-result-asset").textContent.includes("tuab-hgb") &&
         resultNode.querySelector(".node-result-ba").textContent.includes("0.8100"),
         "result node shows asset name + BA + status");
  assert(document.querySelector('.node[data-node="build"]').classList.contains("done"),
         "build node shows done after completion");

  // build result card: view/export/reset actions
  asa.renderState({ status: "done", phase: "done", round: 1, rounds_total: 2,
                    rounds_remaining: 0, message: "build finished",
                    asset: "/tmp/root/assets/demo", ba: 0.81, flow_id: "FLOW-1",
                    agent_details: doneDetails, votes: { evidence: "pass", method: "pass" } });
  assert(!el("build-result").classList.contains("hidden") &&
         el("build-result").innerHTML.includes("查看资产") &&
         el("build-result").innerHTML.includes("导出资产") &&
         el("build-result").innerHTML.includes("重置本次 flow"),
         "build success card exposes view/export/reset actions");
  el("btn-result-view-asset").onclick();
  await tick();
  assert(last("asset_detail") && last("asset_detail").payload.path === "/tmp/root/assets/demo",
         "result card view opens asset detail");
  el("btn-result-export-asset").onclick();
  assert(!el("modal-asset-export").classList.contains("hidden"),
         "result card export opens the export modal");
  el("close-asset-export").onclick();
  el("btn-result-reset-flow").onclick();
  await tick();
  assert(last("reset_preview") && last("reset_preview").payload.flow_id === "FLOW-1",
         "result card reset reuses reset_preview with the current flow_id");
  assert(!el("modal-reset").classList.contains("hidden"), "result reset opens the confirm modal");
  el("close-reset").onclick();

  // export-all uses a modal with destination/progress/results (no window.prompt)
  el("btn-export-all").onclick();
  assert(!el("modal-export-all").classList.contains("hidden"), "export-all opens a modal");
  assert(el("export-all-summary").textContent.includes("1 个资产"),
         "export-all modal lists the asset count");
  el("export-all-dest").value = "/tmp/export-all";
  await asa.doExportAll();
  assert(last("export_asset").payload.dest === "/tmp/export-all",
         "export-all passes the chosen destination");
  assert(el("export-all-status").textContent.includes("完成：1 成功 / 0 失败"),
         "export-all shows success/failure counts");
  assert(el("export-all-fill").style.width === "100%", "export-all progress reaches 100%");
  assert(el("export-all-list").textContent.includes("成功"), "export-all lists per-asset results");
  el("close-export-all").onclick();

  // asset import UI regression
  asa.openAssetImport();
  el("import-src").value = "/tmp/out.zip";
  el("import-name").value = "imported";
  el("import-license").value = "Apache-2.0";
  await asa.doImport();
  assert(last("import_asset") && last("import_asset").payload.src === "/tmp/out.zip",
         "asset import UI calls /api/import_asset");
  assert(el("import-msg").textContent.includes("已导入"), "asset import shows success");

  // knowledge pack card (R25/R40): list rows + export/import modals + errors
  await asa.refreshKnowledge();
  assert(el("knowledge-body").textContent.includes("demo-base") &&
         el("knowledge-body").textContent.includes("CC-BY-4.0") &&
         el("knowledge-body").textContent.includes("2"),
         "knowledge card lists layer/pack/version/license/entries");
  const knowledgeExportBtn = asa.knowledgeActions()[0];
  assert(knowledgeExportBtn && knowledgeExportBtn.el.textContent === "导出",
         "knowledge rows expose an export action");
  knowledgeExportBtn.el.onclick();
  assert(!el("modal-knowledge-export").classList.contains("hidden"),
         "knowledge export opens a modal");
  el("knowledge-export-dest").value = "/tmp/knowledge-exports";
  await asa.doKnowledgeExport();
  assert(last("export_knowledge_pack") &&
         last("export_knowledge_pack").payload.layer === "base" &&
         last("export_knowledge_pack").payload.pack_id === "demo-base" &&
         last("export_knowledge_pack").payload.dest === "/tmp/knowledge-exports",
         "knowledge export calls /api/export_knowledge_pack with layer/pack/dest");
  assert(el("knowledge-export-msg").textContent.includes("已导出") &&
         el("knowledge-export-result").textContent.includes("manifest_sha256"),
         "knowledge export shows the saved zip + manifest hash");
  el("close-knowledge-export").onclick();

  el("btn-import-knowledge").onclick();
  assert(!el("modal-knowledge-import").classList.contains("hidden"),
         "knowledge import opens a modal");
  assert(el("btn-do-knowledge-import").disabled === true,
         "knowledge import is disabled without a source path");
  el("knowledge-import-src").value = "/tmp/out.zip";
  asa.refreshActionState();
  assert(el("btn-do-knowledge-import").disabled === false,
         "knowledge import enables once a source is filled");
  const kImportsBefore = calls.filter((c) => c.method === "import_knowledge_pack").length;
  const kImport1 = asa.doKnowledgeImport();
  const kImport2 = asa.doKnowledgeImport();  // double click must import once
  await Promise.all([kImport1, kImport2]);
  assert(calls.filter((c) => c.method === "import_knowledge_pack").length ===
         kImportsBefore + 1, "double-click on knowledge import runs exactly once");
  assert(last("import_knowledge_pack").payload.on_conflict === "rename",
         "knowledge import sends the default rename policy");
  assert(el("knowledge-import-msg").textContent.includes("已导入"),
         "knowledge import shows success");
  el("knowledge-import-src").value = "/tmp/bad-knowledge.zip";
  asa.refreshActionState();
  await asa.doKnowledgeImport();
  assert(el("knowledge-import-msg").textContent.includes("F-002"),
         "knowledge import surfaces the F-002 error code");
  el("close-knowledge-import").onclick();

  asa.renderState({ status: "running", phase: "build", round: 1, rounds_total: 5,
                    rounds_remaining: 3, message: "building", ba: 0.7,
                    agents: {}, votes: {}, pending_approval: null });
  assert(el("btn-import-knowledge").disabled === true &&
         asa.knowledgeActions()[0].el.disabled === true &&
         el("knowledge-action-hint").textContent.includes("已禁用"),
         "running locks knowledge export/import and explains why");
  asa.renderState({ status: "idle", phase: "idle", agents: {}, votes: {},
                    pending_approval: null });
  assert(asa.knowledgeActions()[0].el.disabled === false,
         "idle restores the knowledge export action");

  asa.renderState({ status: "running", phase: "build", round: 1, rounds_total: 5,
                    rounds_remaining: 3, message: "building", ba: 0.7, agents: {}, votes: {} });
  assert(el("round-label").textContent.includes("已完成 1 / 4") &&
         el("round-label").textContent.includes("剩余 3"), "optimization rounds shown as done/remaining");
  asa.renderState({ status: "running", phase: "starting", round: 0, rounds_total: 1,
                    rounds_remaining: 0, agents: {}, votes: {} });
  assert(el("round-label").textContent.includes("未开启自动优化"), "N=0 shows auto-optimization off");

  // blocking approval modal + decision
  const proposal = { task_card: { task_id: "t1" }, preprocessing: { bandpass: [0.1, 40] } };
  asa.renderState({ status: "running", phase: "awaiting_approval", round: 0, rounds_total: 1,
                    rounds_remaining: 0, agents: {}, votes: {},
                    pending_approval: { proposal, artifacts: [] } });
  assert(!el("modal-approval").classList.contains("hidden"), "approval modal opens while backend blocks");
  assert(el("approval-task-card").textContent.includes("t1"), "approval shows the task card");
  assert(el("approval-preprocessing").textContent.includes("bandpass"), "approval shows preprocessing");
  await asa.decideApproval(true);
  assert(last("decide_approval") && last("decide_approval").payload.approved === true,
         "approve calls /api/decide_approval");
  assert(el("modal-approval").classList.contains("hidden"), "approval modal closes after decision");
  asa.renderState({ status: "running", phase: "awaiting_approval", round: 0, rounds_total: 1,
                    agents: {}, votes: {}, pending_approval: { proposal, artifacts: [] } });
  assert(el("modal-approval").classList.contains("hidden"),
         "a just-decided approval is not reopened by the next poll");
  asa.renderState({ status: "running", phase: "analysis", round: 0, rounds_total: 1,
                    agents: {}, votes: {}, pending_approval: null });

  // native picker bridge fills the path field
  el("train-path").value = "";
  await asa.chooseInto("train-path", "file", "data");
  assert(last("choose_path").payload.kind === "file", "picker asks choose_path kind=file");
  assert(el("train-path").value === "/tmp/picked", "picker result fills the input");

  // assets: detail / export / delete
  await asa.refreshAssets();
  assert(el("apply-asset").children.length >= 1, "asset list populates the apply selector");
  asa.openAssetDetail(asset.path);
  await tick();
  assert(el("detail-json").textContent.includes("asa.asset/v1"), "asset detail renders asset.json");
  assert(el("detail-summary").children.length >= 8, "asset detail shows summary metrics");
  asa.openAssetExport(asset.path);
  el("export-dest").value = "/tmp/exports";
  el("export-license").value = "CC-BY-4.0";
  await asa.doExport();
  const exp = last("export_asset");
  assert(exp && exp.payload.archive === true && exp.payload.license === "CC-BY-4.0",
         "export uses zip + license");
  await asa.deleteAsset(asset.path);
  assert(last("delete_asset") && last("delete_asset").payload.path === asset.path,
         "delete calls /api/delete_asset");

  // storage usage / limit / one-click clear
  await asa.loadStorage();
  assert(el("storage-summary").textContent.includes("已用"), "storage shows usage");
  assert(el("storage-fill").style.width === "2%", "storage bar reflects used/max usage");
  // settings modal: recommendation + validation; invalid input never crashes
  el("btn-settings").onclick();
  await tick();
  assert(el("set-storage-recommended").textContent.includes("54.00 GB"),
         "settings shows the recommended limit");
  assert(el("set-storage").value === "", "default-managed limit is shown as empty");
  el("set-storage").value = "999";
  await asa.saveSettings();
  assert(el("modal-settings").classList.contains("hidden") === false,
         "invalid storage limit keeps the settings modal open");
  assert(el("settings-msg").textContent.includes("超过最大上限") &&
         el("settings-msg").textContent.includes("54.00"),
         "over-max input shows a visible error with the dynamic maximum");
  el("set-storage").value = "Infinity";
  await asa.saveSettings();
  assert(el("settings-msg").textContent.includes("有限数值"), "Infinity is rejected by the UI");
  el("set-storage").value = "abc";
  await asa.saveSettings();
  assert(el("settings-msg").textContent.includes("请输入数字"), "non-numeric input is rejected");
  el("set-storage").value = "7";
  await asa.saveSettings();
  assert(el("modal-settings").classList.contains("hidden"), "valid settings save closes the modal");
  assert(el("settings-msg").textContent.includes("已保存"), "save success is visible");
  assert(last("set_storage_limit").payload.storage_limit_gb === 7, "valid settings limit is saved");

  // storage page: same validation, no API call on bad input, clear-to-recommended
  await asa.loadStorage();
  const callsBeforeBad = calls.length;
  el("storage-limit-input").value = "1e309";
  await asa.saveStorageLimit();
  assert(calls.length === callsBeforeBad, "infinite limit is rejected before the API call");
  assert(el("storage-msg").textContent.includes("有限数值"), "infinite limit error is visible");
  el("storage-limit-input").value = "999";
  await asa.saveStorageLimit();
  assert(calls.length === callsBeforeBad, "over-recommended limit is rejected before the API call");
  assert(el("storage-msg").textContent.includes("超过最大上限"), "over-max storage error is visible");
  el("storage-limit-input").value = "7";
  await asa.saveStorageLimit();
  assert(last("set_storage_limit").payload.storage_limit_gb === 7, "storage limit is saved");
  el("storage-limit-input").value = "";
  await asa.saveStorageLimit();
  assert(last("set_storage_limit").payload.storage_limit_gb === null,
         "empty limit means use the recommended value");
  storageParts[4].checked = true;
  await asa.clearSelectedStorage();
  const clr = last("clear_storage");
  assert(clr && clr.payload.parts.includes("assets"), "clear sends selected storage parts");
  assert(el("storage-msg").textContent.includes("已清理"), "clear reports freed bytes");

  // analysis apply with reference evaluation
  el("apply-asset").value = asset.path;
  el("apply-input").value = "/tmp/in.npz";
  el("apply-op").value = "analysis";
  el("apply-labels").value = "/tmp/labels.csv";
  await asa.runApply();
  assert(last("apply").payload.labels_path === "/tmp/labels.csv", "analysis sends reference labels");
  assert(el("apply-result").innerHTML.includes("参考评估"), "analysis renders reference metrics");
  assert(el("apply-result").innerHTML.includes("逐文件判断") &&
         el("apply-result").innerHTML.includes("u1"),
         "analysis renders per-file decisions");

  // preprocessing-only entry
  el("apply-op").value = "preprocess";
  el("apply-export-dir").value = "/tmp/exported";
  await asa.runApply();
  assert(last("only_preprocess") && last("only_preprocess").payload.export_dir === "/tmp/exported",
         "preprocessing-only calls /api/only_preprocess with export dir");
  assert(el("apply-result").innerHTML.includes("仅预处理完成"), "preprocessing-only result is rendered");

  // window inspection for segment mode
  await asa.inspectWindows();
  assert(last("inspect_windows") && last("inspect_windows").payload.input === "/tmp/in.npz",
         "segment mode can inspect window counts");
  assert(el("apply-result").innerHTML.includes("u1"), "window inspection lists units");

  /* ---- T2: UI state machine, R7 approval input, R59/R60 wizard, R88 ----
   * Matrix source: docs/design/ui-state-machine.md §4/§5.  These assertions
   * only use window.__ASA__ so they stay integration-level. */
  asa.renderState({ status: "idle", phase: "idle", round: 0, rounds_total: 1,
                    rounds_remaining: 0, agents: {}, votes: {}, pending_approval: null });
  asa.applySettingsSnapshot({ api_key_hint: "" });
  el("split-mode").value = "manual";
  el("asset-name").value = "";
  el("train-path").value = "";
  el("val-path").value = "";
  el("build-input-type").value = "raw";
  asa.updateSplitForm();
  assert(el("btn-build").disabled === true, "build disabled while required fields are empty");
  assert(el("build-action-hint").textContent.includes("资产名称"),
         "disabled build explains the missing field inline");
  el("asset-name").value = "smoke-asset";
  el("train-path").value = "/tmp/train.npz";
  el("val-path").value = "/tmp/val.npz";
  asa.updateSplitForm();
  // Browsing a path must recompute the matrix immediately (no need to touch
  // another field such as 任务族 to enable 检查数据).
  el("train-path").value = "";
  await asa.chooseInto("train-path", "file", "data");
  assert(el("btn-inspect-data").disabled === false,
         "picking a path enables 检查数据 without another field interaction");
  el("train-path").value = "/tmp/train.npz";
  asa.refreshActionState();
  assert(el("btn-build").disabled === true &&
         el("build-action-hint").textContent.includes("API Key"),
         "missing API key keeps build disabled and explains why (D4)");
  assert(!el("btn-goto-settings").classList.contains("hidden"),
         "missing API key shows the go-to-settings shortcut (D4)");
  // Wizard opener is widened to 1.5x its measured natural width.
  el("btn-open-import-wizard").scrollWidth = 100;
  el("btn-open-import-wizard").getBoundingClientRect = () => ({ width: 100 });
  assert(asa.importWizardWidth(100) === 150,
         "wizard width helper = 1.5x natural");
  assert(asa.importWizardWidth(10) === 140,
         "wizard width never goes below the CSS 140px floor");
  assert(asa.widenImportWizardButton() === 150,
         "wizard button width multiplier = 1.5x natural");
  assert(el("btn-open-import-wizard").style.minWidth === "150px",
         "wizard button min-width applied");
  assert(/^\[\d{2}:\d{2}:\d{2}/.test(asa.stampLogLine("x")),
         "build log lines carry a timestamp");
  assert(asa.applyProgressPlan(50, 1).duration === 520 &&
         asa.applyProgressPlan(50, 1).pct === 2,
         "<=50 files: per-file share with slow ease-out");
  assert(asa.applyProgressPlan(100, 1).duration === 140 &&
         asa.applyProgressPlan(100, 1).pct === 1,
         "51-200 files: direct percentage with quick animation");
  assert(asa.applyProgressPlan(300, 2).pct === 0.5 &&
         asa.applyProgressPlan(300, 2).duration === 80,
         ">200 files: 0.5% steps");
  // Tab activation re-reads the settings snapshot: an API key configured in
  // Settings (or externally) must hide the shortcut without an extra click.
  API_HINT = "***abcd";
  await asa.showTab("build");
  assert(asa.hasApiKey() && el("btn-goto-settings").classList.contains("hidden"),
         "tab switch refreshes the API key hint and hides the shortcut");
  assert(el("btn-build").disabled === false,
         "refreshed key enables build after a tab switch");
  API_HINT = "";
  await asa.showTab("build");
  assert(!asa.hasApiKey() && !el("btn-goto-settings").classList.contains("hidden"),
         "clearing the key again shows the shortcut after a tab switch");
  // Saving the key updates the gate immediately (the original stale-state bug).
  el("set-key").value = "sk-smoke-9999";
  await asa.saveSettings();
  assert(asa.hasApiKey() && el("btn-goto-settings").classList.contains("hidden"),
         "saving an API key hides the shortcut immediately (D4)");
  API_HINT = "***abcd";
  asa.applySettingsSnapshot({ api_key_hint: "***abcd" });
  assert(el("btn-build").disabled === false,
         "valid form + configured key enables build");
  // A data-path edit can move the data root to another disk: the storage
  // maximum/limit hints must follow it without reopening the modal.
  DATA_ROOT = "/tmp/root";
  STORAGE_MAX = 54;
  await asa.loadSettings();
  assert(el("set-storage-recommended").textContent.includes("54"),
         "settings shows the current disk maximum");
  el("set-root").value = "/tmp/small-disk/data";
  await asa.saveSettings();
  assert(el("set-storage-recommended").textContent.includes("7"),
         "saving a data path on another disk refreshes the max limit hint");
  DATA_ROOT = "/tmp/root";
  STORAGE_MAX = 54;
  asa.applySettingsSnapshot({ data_root: DATA_ROOT });
  el("split-mode").value = "kfold";
  asa.updateSplitForm();
  el("data-path").value = "/tmp/dataset";
  el("split-k").value = "1";
  asa.refreshActionState();
  assert(el("btn-build").disabled === true &&
         el("build-action-hint").textContent.includes("≥ 2"),
         "kfold k=1 disables build");
  el("split-k").value = "5";
  asa.refreshActionState();
  assert(el("btn-build").disabled === false, "kfold k=5 enables build again");

  // building mode: every write is locked, cancel is the only way out (D1/D2/D3).
  await asa.refreshAssets();
  asa.renderState({ status: "running", phase: "build", round: 1, rounds_total: 2,
                    rounds_remaining: 1, message: "building", agents: {}, votes: {},
                    pending_approval: null, flow_id: "FLOW-RUN" });
  for (const id of ["btn-build", "btn-apply", "btn-inspect-windows", "btn-import-asset",
                    "btn-export-all", "btn-save-storage", "btn-clear-storage",
                    "btn-save-settings", "btn-open-import-wizard",
                    "btn-reset-current-flow"]) {
    assert(el(id).disabled === true, "building locks " + id);
  }
  for (const id of ["train-path", "val-path", "asset-name", "build-labels",
                    "set-base", "set-key"]) {
    assert(el(id).disabled === true, "building disables write input " + id);
  }
  assert(el("btn-cancel-build").disabled === false, "building enables cancel (D3)");
  assert(storageParts.every((p) => p.disabled === true),
         "building disables storage cleanup selection (R41)");
  assert(asa.assetActions().length > 0 &&
         asa.assetActions().every((a) => a.el.disabled === true),
         "building locks asset detail/export/delete (D2 whole-page lock)");
  asa.showTab("apply");
  assert(el("tab-apply").classList.contains("active") &&
         !el("tab-build").classList.contains("active"),
         "read-only tab switching stays available while building (D1)");
  asa.showTab("build");
  await asa.cancelBuild();
  assert(last("cancel_build"), "cancel calls /api/cancel_build");
  assert(el("toast").textContent.includes("已取消") || el("toast").textContent.includes("interrupted"),
         "cancel reports the interrupted semantics");

  // done restores the matrix.
  asa.renderState({ status: "done", phase: "done", round: 1, rounds_total: 2,
                    rounds_remaining: 0, message: "build finished", ba: 0.81,
                    asset: "/tmp/root/assets/demo", flow_id: "FLOW-1",
                    agents: {}, votes: {}, pending_approval: null });
  assert(el("btn-build").disabled === false && el("btn-apply").disabled === false,
         "done restores build/apply buttons");
  assert(el("train-path").disabled === false && el("set-base").disabled === false,
         "done re-enables write inputs");
  assert(el("btn-reset-current-flow").disabled === false,
         "done exposes 重置任务 for the finished flow");
  assert(storageParts.every((p) => p.disabled === false),
         "idle restores storage cleanup selection");
  assert(asa.assetActions().every((a) => a.el.disabled === false),
         "done restores asset row actions");

  // awaiting approval: blocking modal + locked writes + R7 question (D5/R7).
  const proposal2 = { task_card: { task_id: "t2" }, preprocessing: { bandpass: [0.1, 40] } };
  asa.renderState({ status: "running", phase: "awaiting_approval", round: 0, rounds_total: 1,
                    rounds_remaining: 0, agents: {}, votes: {}, flow_id: "FLOW-RUN",
                    pending_approval: { proposal: proposal2, artifacts: [] } });
  assert(!el("modal-approval").classList.contains("hidden"),
         "pending_approval opens the blocking modal");
  assert(el("btn-approve").disabled === false && el("btn-reject").disabled === false,
         "approval buttons available while awaiting");
  assert(el("btn-save-settings").disabled === true &&
         el("btn-build").disabled === true,
         "awaiting approval locks the other writes");
  el("approval-question").value = "请增加 50Hz 陷波并说明窗长";
  await asa.decideApproval(false);
  assert(last("decide_approval").payload.approved === false &&
         last("decide_approval").payload.question === "请增加 50Hz 陷波并说明窗长" &&
         last("decide_approval").payload.abandon === false,
         "reject sends the user question to the supervisor gate (R7)");
  assert(el("modal-approval").classList.contains("hidden"),
         "reject closes the approval modal");
  asa.renderState({ status: "running", phase: "analysis", agents: {}, votes: {},
                    pending_approval: null });
  asa.renderState({ status: "running", phase: "awaiting_approval", agents: {}, votes: {},
                    pending_approval: { proposal: proposal2, artifacts: [] } });
  await asa.decideApproval(false, { abandon: true });
  assert(last("decide_approval").payload.abandon === true,
         "abandon sends F-092 semantics");
  // submitting: approval buttons lock until the gate responds.
  asa.renderState({ status: "running", phase: "awaiting_approval", agents: {}, votes: {},
                    pending_approval: { proposal: proposal2, artifacts: [] } });
  asa.renderState({ status: "running", phase: "analysis", agents: {}, votes: {},
                    pending_approval: null });
  asa.renderState({ status: "running", phase: "awaiting_approval", agents: {}, votes: {},
                    pending_approval: { proposal: proposal2, artifacts: [] } });
  asa.inflight().approval = true;
  asa.refreshActionState();
  assert(el("btn-approve").disabled === true && el("btn-reject").disabled === true &&
         el("btn-abandon").disabled === true,
         "approval buttons lock while the decision is being submitted");
  asa.inflight().approval = false;
  asa.refreshActionState();

  // timeout: pending disappears without a local decision -> modal closes + toast.
  asa.renderState({ status: "running", phase: "analysis", agents: {}, votes: {},
                    pending_approval: null });
  asa.renderState({ status: "running", phase: "awaiting_approval", agents: {}, votes: {},
                    pending_approval: { proposal: proposal2, artifacts: [] } });
  assert(!el("modal-approval").classList.contains("hidden"), "approval reopens for the new gate");
  asa.renderState({ status: "running", phase: "build", agents: {}, votes: {},
                    pending_approval: null });
  assert(el("modal-approval").classList.contains("hidden") &&
         el("toast").textContent.includes("审批超时"),
         "gate disappearing on timeout closes the modal and toasts (D5)");

  // offline mode (state poll fails twice): every write is locked (matrix row 7).
  asa.renderState({ status: "idle", phase: "idle", agents: {}, votes: {},
                    pending_approval: null });
  asa.setStateFailures(2);
  assert(el("btn-build").disabled === true && el("btn-apply").disabled === true &&
         el("btn-import-asset").disabled === true && el("btn-save-settings").disabled === true &&
         el("btn-cancel-build").disabled === true &&
         el("btn-import-knowledge").disabled === true &&
         asa.knowledgeActions()[0].el.disabled === true,
         "offline locks every write (state failures >= 2)");
  asa.setStateFailures(0);
  assert(el("btn-build").disabled === false,
         "recovered state leaves offline mode (" + asa.currentMode() + " / " +
         el("build-action-hint").textContent + ")");

  // F-323 BUSY response: toast + state refresh.
  asa.renderState({ status: "idle", phase: "idle", agents: {}, votes: {},
                    pending_approval: null });
  el("apply-op").value = "analysis";
  el("apply-mode").value = "batch";
  el("apply-asset").value = asset.path;
  el("apply-input").value = "/tmp/busy";
  await asa.runApply();
  assert(el("toast").textContent.includes("F-323"),
         "F-323 response is surfaced as a toast");

  // R88: internal validation vocabulary is hidden from the asset detail.
  await asa.refreshAssets();
  asa.openAssetDetail(asset.path);
  await tick();
  assert(!el("detail-json").textContent.includes("dev inner-CV") &&
         !el("detail-json").textContent.includes("\"protocol\"") &&
         !el("detail-json").textContent.includes("\"selection\""),
         "asset detail hides validation.protocol/selection (R88)");
  assert(el("detail-json").textContent.includes("balanced_accuracy"),
         "asset detail still shows the public metrics");

  // R59/R60 import wizard: requirements -> Agent full-flow build.
  asa.openImportWizard();
  assert(!el("modal-import-wizard").classList.contains("hidden"),
         "wizard opens as a modal");
  assert(el("btn-import-next").disabled === true,
         "step 1 next is disabled before a successful inspect");
  el("import-data-src").value = "/tmp/ext.npz";
  asa.refreshActionState();
  await asa.wizardScan();
  assert(last("inspect") && last("import_data"),
         "step 1 inspects the source and registers the imports pointer (R63)");
  assert(el("import-scan-summary").textContent.includes("27"),
         "step 1 shows the inspect summary");
  assert(el("btn-import-next").disabled === false, "step 1 next enables after inspect");
  await asa.wizardNext();
  assert(!el("import-step-2").classList.contains("hidden"),
         "wizard moves to the label step");
  assert(el("btn-import-next").disabled === true,
         "step 2 next disabled until a label source is chosen");
  el("import-labels").value = "/tmp/labels.csv";
  asa.refreshActionState();
  assert(el("btn-import-next").disabled === false, "label table satisfies step 2");
  await asa.wizardNext();
  assert(!el("import-step-3").classList.contains("hidden"),
         "wizard moves to the requirements step");
  assert(el("btn-import-next").disabled === true,
         "step 3 next disabled until a task brief is provided");
  el("import-task-brief").value = "TUAB abnormal/normal, explainable baseline";
  el("import-task-brief").oninput();
  el("import-req-bandpass").value = "0.1-40";
  el("import-req-window-max").value = "10";
  el("import-req-channels").value = "FP1,F3,C3";
  el("import-req-channels").oninput();
  asa.refreshActionState();
  assert(el("btn-import-next").disabled === false, "requirements unlock the build step");
  await asa.wizardNext();
  assert(!el("import-step-4").classList.contains("hidden"), "wizard reaches the build step");
  el("import-split-mode").value = "manual";
  asa.refreshActionState();
  assert(el("btn-import-build").disabled === true,
         "build disabled without an asset name");
  el("import-asset-name").value = "wiz-asset";
  el("import-agent-val-src").value = "/tmp/val";
  asa.refreshActionState();
  assert(el("btn-import-build").disabled === false,
         "filled agent build fields enable the wizard build");
  const buildCallsBefore = calls.filter((c) => c.method === "build").length;
  const first = asa.wizardBuild();
  const second = asa.wizardBuild();  // double click must not start a second job
  await Promise.all([first, second]);
  assert(calls.filter((c) => c.method === "build").length === buildCallsBefore + 1,
         "double-click on the wizard build starts exactly one job");
  const wizCall = last("build");
  assert(wizCall && wizCall.payload.input_type === "raw" &&
         wizCall.payload.train === "/tmp/ext.npz" &&
         wizCall.payload.val === "/tmp/val" &&
         wizCall.payload.profile.requirements.preprocessing.hard.window_s_max === 10 &&
         wizCall.payload.profile.requirements.preprocessing.hard.bandpass_hz[0] === 0.1,
         "wizard build starts agent flow with structured requirements");
  assert(el("modal-import-wizard").classList.contains("hidden"),
         "wizard closes after starting the build");

  console.log("UI SMOKE ALL OK (" + calls.length + " API calls)");
})().catch((err) => {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
});
