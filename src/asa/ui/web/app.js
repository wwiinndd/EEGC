/* ASA Studio UI (pywebview js_api or dev HTTP /api/<method>). */
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

async function call(method, payload = {}) {
  let res;
  if (window.pywebview && window.pywebview.api && window.pywebview.api[method]) {
    res = await window.pywebview.api[method](payload);
  } else {
    const r = await fetch(`/api/${method}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    res = await r.json();
  }
  // D6: a second tab / direct API call may lose the race -> F-323 BUSY.
  if (res && res.ok === false && res.code === "F-323") {
    toast("F-323 另一个操作正在进行，已刷新状态", true);
    if (method !== "state" && pollTimer === null) setTimeout(poll, 0);
  }
  return res;
}

function toast(msg, isErr = false) {
  const t = $("#toast");
  if (!t) return;
  t.textContent = msg;
  t.classList.toggle("err", isErr);
  t.classList.remove("hidden");
  setTimeout(() => t.classList.add("hidden"), 4000);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmt(v) {
  return v === null || v === undefined ? "—" : Number(v).toFixed(4);
}

let LAST_STORAGE = null;
let STORAGE_ROOT = null;   // data root the storage snapshot was taken from
let LAST_SETTINGS = null;
let LAST_JOB = null;

/* Every form control that feeds a write request.  While a job/write runs the
 * controls themselves are disabled (not just the submit buttons); navigation,
 * list refreshes and the approval decision stay usable. */
const WRITE_INPUT_IDS = [
  "asset-name", "auto-rounds", "improvement", "train-path", "val-path", "data-path",
  "split-k", "split-seed", "build-labels", "profile-dataset", "profile-task-family",
  "profile-unit", "profile-array", "profile-notes", "apply-input", "apply-out",
  "apply-labels", "apply-unit", "apply-window", "apply-export-dir",
  "storage-limit-input", "set-base", "set-model", "set-root", "set-storage",
  "set-language", "set-auto-approve", "set-key", "set-agent-max-output", "set-agent-max-versions",
  "import-data-src", "import-labels", "import-has-labels", "import-task-brief",
  "import-req-bandpass", "import-req-notch", "import-req-resample", "import-req-window-max",
  "import-req-channels", "import-req-forbidden", "import-req-preferences",
  "import-keep", "import-asset-name", "import-k", "import-seed",
  "import-agent-val-src", "import-agent-rounds",
  "approval-question", "knowledge-import-src", "knowledge-import-license",
  "reset-confirm", "reset-export-dest", "export-dest", "knowledge-export-dest",
];

function setWriteInputsLocked(locked) {
  for (const id of WRITE_INPUT_IDS) {
    if (id === "approval-question") continue;  // typing the re-check question is allowed
    const el = $(`#${id}`);
    if (el) el.disabled = locked;
  }
  for (const btn of $$("[data-pick-into]")) btn.disabled = locked;
}

function currentFlowId() {
  return (LAST_JOB && LAST_JOB.flow_id) || null;
}

/* The wizard opener is widened to 1.5x its natural (content) width.  CSS cannot
 * multiply an intrinsic width, so measure a hidden clone with `width:max-content`
 * (the live button may itself be constrained by the form grid) and keep the CSS
 * 140px fallback as the floor.  Re-measure after fonts load and on resize. */
function importWizardWidth(natural) {
  return Math.max(140, Math.ceil(Number(natural || 0) * 1.5));
}

function measureImportWizardWidth(btn) {
  try {
    if (typeof btn.cloneNode === "function" && document.body &&
        typeof document.body.appendChild === "function") {
      const clone = btn.cloneNode(true);
      clone.removeAttribute("id");
      clone.style.cssText = "position:fixed;left:-10000px;top:0;visibility:hidden;" +
        "width:max-content;max-width:none;min-width:0;";
      document.body.appendChild(clone);
      const natural = Math.ceil(clone.getBoundingClientRect().width) || 0;
      if (typeof clone.remove === "function") clone.remove();
      if (natural > 0) return natural;
    }
    const previous = btn.style.minWidth;
    btn.style.minWidth = "0";
    const natural = Math.max(Math.ceil(btn.getBoundingClientRect().width) || 0,
                             Number(btn.scrollWidth) || 0);
    btn.style.minWidth = previous;
    return natural;
  } catch (_err) {
    return 0;
  }
}

function widenImportWizardButton() {
  const btn = $("#btn-open-import-wizard");
  if (!btn || typeof btn.getBoundingClientRect !== "function") return null;
  const apply = () => {
    const natural = measureImportWizardWidth(btn);
    if (!natural) return null;
    const target = importWizardWidth(natural);
    btn.style.minWidth = `${target}px`;
    return target;
  };
  const target = apply();
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", apply, { passive: true });
  }
  if (typeof document !== "undefined" && document.fonts &&
      typeof document.fonts.ready === "object" && document.fonts.ready.then) {
    document.fonts.ready.then(apply).catch(() => {});
  }
  return target;
}

/* ---------------- UI state machine (docs/design/ui-state-machine.md v1.0) ----------------
 *
 * Single source of truth: refreshActionState() derives the global mode from the
 * backend job + local in-flight write flags + poll health, validates every form,
 * and sets disabled/aria-disabled/title for the whole button matrix (§5).
 * Handlers never write ``btn.disabled`` themselves.
 */
const INFLIGHT = { build: false, apply: false, import: false, maintenance: false,
                   export: false, settings: false, approval: false };
let STATE_FAILURES = 0;
let CURRENT_MODE = "idle";
let CLEANABLE_COUNT = 0;
let LOG_LINES = [];
let LOG_LAST_RAW = "";
let LOG_STARTED_AT = 0;
let INSPECT_SUMMARY = null;
const ASSET_ACTIONS = [];
const KNOWLEDGE_ACTIONS = [];
const FLOW_ACTIONS = [];

function inflightKind() {
  if (INFLIGHT.build) return "building";
  if (INFLIGHT.apply) return "applying";
  if (INFLIGHT.import) return "importing";
  if (INFLIGHT.maintenance) return "maintaining";
  if (INFLIGHT.export) return "exporting";
  return null;
}

function deriveMode() {
  if (STATE_FAILURES >= 2) return "offline";
  if (LAST_JOB && LAST_JOB.pending_approval) return "awaiting";
  if (LAST_JOB && LAST_JOB.status === "running") return "building";
  return inflightKind() || "idle";
}

function hasApiKey() {
  return !!(LAST_SETTINGS && LAST_SETTINGS.api_key_hint);
}

function fieldValue(id) {
  const el = $(`#${id}`);
  return el ? String(el.value || "").trim() : "";
}

function checkboxValue(id, fallback) {
  const el = $(`#${id}`);
  return el ? !!el.checked : !!fallback;
}

function buildFormState() {
  const mode = $("#split-mode") ? $("#split-mode").value : "manual";
  const inputType = $("#build-input-type") ? $("#build-input-type").value : "raw";
  const name = fieldValue("asset-name");
  const errors = [];
  const fail = (m) => { errors.push(m); };
  if (!name) fail("请填写资产名称");
  else if (name.length > 64) fail("资产名称需 ≤ 64 字符");
  else if (/[\\/]/.test(name)) fail("资产名称不能含路径分隔符");
  if (mode === "manual") {
    if (!fieldValue("train-path") || !fieldValue("val-path")) {
      fail(inputType === "preprocessed"
        ? "manual 协议需要 train 与 val 两个三件套目录"
        : "manual 协议需要 train 与 val 两个路径");
    }
  } else {
    if (!fieldValue("data-path")) fail(`${mode.toUpperCase()} 协议需要一个数据集路径`);
    if (mode === "kfold") {
      const k = Number(fieldValue("split-k"));
      if (!Number.isInteger(k) || k < 2) fail("kfold 的 k 必须是 ≥ 2 的整数");
    }
  }
  if (mode !== "manual") {
    const seed = fieldValue("split-seed");
    if (seed !== "" && !Number.isInteger(Number(seed))) fail("随机种子必须是整数");
  }
  const rounds = Number($("#auto-rounds") ? $("#auto-rounds").value : 0);
  if (!Number.isInteger(rounds) || rounds < 0) fail("优化轮数必须是 ≥ 0 的整数");
  const improvement = fieldValue("improvement");
  if (improvement !== "" && !(Number(improvement) >= 0 && Number(improvement) <= 1)) {
    fail("提升阈值需在 0–1 之间");
  }
  const apiKey = hasApiKey();
  return { ok: errors.length === 0, errors, mode, inputType, name, apiKey,
           reason: errors[0] || "" };
}

function applyFormState() {
  const op = $("#apply-op") ? $("#apply-op").value : "analysis";
  const mode = $("#apply-mode") ? $("#apply-mode").value : "batch";
  const asset = $("#apply-asset") ? $("#apply-asset").value : "";
  const input = fieldValue("apply-input");
  const errors = [];
  if (!asset) errors.push("请选择一个资产");
  if (!input) errors.push("请填写输入路径");
  if (op === "analysis" && mode === "segment") {
    const w = fieldValue("apply-window");
    if (w === "" || !Number.isInteger(Number(w)) || Number(w) < 0) {
      errors.push("单段模式需要 ≥ 0 的窗口序号");
    }
  }
  const labels = fieldValue("apply-labels");
  if (op === "analysis" && labels && !/\.(csv|tsv|tab)$/i.test(labels)) {
    errors.push("参考标签表需为 CSV/TSV");
  }
  return { ok: errors.length === 0, errors, op, mode, reason: errors[0] || "" };
}

function settingsFormState() {
  const base = fieldValue("set-base");
  const errors = [];
  if (base && !/^https?:\/\//i.test(base)) errors.push("Base URL 需以 http(s):// 开头");
  const parsed = parseStorageLimit($("#set-storage") ? $("#set-storage").value : "");
  if (!parsed.ok) errors.push(parsed.error);
  const rawBudget = $("#set-agent-max-output") ? $("#set-agent-max-output").value : "";
  const budget = rawBudget === "" ? 80000 : Number(rawBudget);
  if (!Number.isInteger(budget) || budget < 1000) {
    errors.push("单次输出 token 上限必须是 ≥ 1000 的整数");
  }
  const rawVersions = $("#set-agent-max-versions") ? $("#set-agent-max-versions").value : "";
  const versions = rawVersions === "" ? 4 : Number(rawVersions);
  if (!Number.isInteger(versions) || versions < 1 || versions > 10) {
    errors.push("审计轮数上限必须是 1–10 的整数");
  }
  return { ok: errors.length === 0, errors, reason: errors[0] || "" };
}

function storageFormState() {
  const parsed = parseStorageLimit($("#storage-limit-input") ? $("#storage-limit-input").value : "");
  const parts = selectedStorageParts();
  return { limitOk: parsed.ok, limitError: parsed.error, parts, partsOk: parts.length > 0 };
}

function setAction(el, enabled, reason) {
  if (!el) return;
  el.disabled = !enabled;
  if (el.setAttribute) el.setAttribute("aria-disabled", enabled ? "false" : "true");
  if (el.classList) el.classList.toggle("is-disabled", !enabled);
  el.title = enabled ? "" : (reason || "当前不可用");
  if (el.dataset) el.dataset.disabledReason = enabled ? "" : (reason || "当前不可用");
}

function refreshActionState() {
  CURRENT_MODE = deriveMode();
  const mode = CURRENT_MODE;
  const idle = mode === "idle";
  const offline = mode === "offline";
  const build = buildFormState();
  const apply = applyFormState();
  const settings = settingsFormState();
  const storage = storageFormState();
  const busyReason = offline ? "后端无响应（离线）：写操作已锁定"
    : mode === "awaiting" ? "等待审批：请先批准/拒绝/放弃"
    : mode === "building" ? "任务运行中：写操作已锁定（可取消任务）"
    : mode === "applying" ? "应用/检查进行中"
    : mode === "importing" ? "导入进行中"
    : mode === "maintaining" ? "维护操作进行中"
    : mode === "exporting" ? "导出进行中"
    : "";
  const writeReason = (formReason) => (idle ? (formReason || "") : busyReason);

  // ---- build page ----
  const buildKeyOk = build.apiKey || build.inputType === "preprocessed";
  const buildReason = !build.ok ? build.reason
    : (!buildKeyOk ? "未配置 API Key：请到设置填写" : "");
  setAction($("#btn-build"), idle && build.ok && buildKeyOk, writeReason(buildReason));
  setAction($("#btn-cancel-build"),
            (mode === "building" || mode === "awaiting") && !offline,
            offline ? busyReason : "当前没有可取消的任务");
  const goto = $("#btn-goto-settings");
  if (goto && goto.classList) {
    goto.classList.toggle("hidden", !(idle && !build.apiKey && build.inputType !== "preprocessed"));
  }
  if ($("#build-action-hint")) {
    if (!idle) setMessage($("#build-action-hint"), busyReason, true);
    else if (buildReason) setMessage($("#build-action-hint"), buildReason, false);
    else setMessage($("#build-action-hint"), "", false);
  }
  setAction($("#btn-inspect-data"), idle && !!currentBuildPath(),
            idle ? "请先填写数据路径" : busyReason);
  setAction($("#btn-open-import-wizard"), idle, busyReason);
  setAction($("#btn-reset-current-flow"),
            idle && !!currentFlowId(),
            idle ? "当前没有可重置的任务 flow（先构建或导入一次）" : busyReason);

  // ---- apply page ----
  setAction($("#btn-apply"), idle && apply.ok, writeReason(apply.reason));
  setAction($("#btn-inspect-windows"), idle && apply.ok, writeReason(apply.reason));
  if ($("#apply-action-hint")) {
    if (!idle) setMessage($("#apply-action-hint"), busyReason, true);
    else if (!apply.ok) setMessage($("#apply-action-hint"), apply.reason, false);
    else setMessage($("#apply-action-hint"), "", false);
  }

  // ---- assets / storage page (D2: busy locks the whole asset area) ----
  setAction($("#btn-import-asset"), idle, busyReason);
  setAction($("#btn-export-all"), idle, busyReason);
  setAction($("#btn-save-storage"), idle && storage.limitOk,
            writeReason(storage.limitOk ? "" : storage.limitError));
  setAction($("#btn-use-recommended-storage"), idle, busyReason);
  setAction($("#btn-use-recommended-settings"), idle, busyReason);
  setAction($("#btn-adopt-max-storage"), idle, busyReason);
  setAction($("#btn-adopt-max-settings"), idle, busyReason);
  setAction($("#btn-clear-storage"), idle && storage.partsOk,
            writeReason(storage.partsOk ? "" : "请至少选择一个清理范围"));
  setAction($("#btn-cleanup-apply"), idle && CLEANABLE_COUNT > 0,
            writeReason(CLEANABLE_COUNT > 0 ? "" : "没有未完成的应用输出"));
  setAction($("#btn-confirm-reset"),
            idle && !!RESET_FLOW && checkboxValue("reset-confirm", false),
            writeReason(!RESET_FLOW ? "请先查看重置清单" : "请勾选确认"));
  setAction($("#btn-export-reset-preprocess"),
            idle && !!RESET_FLOW && checkboxValue("reset-confirm", false)
              && !!fieldValue("reset-export-dest"),
            writeReason(!RESET_FLOW ? "请先查看重置清单"
              : (!checkboxValue("reset-confirm", false) ? "请勾选确认" : "请选择导出目录")));
  for (const box of $$(".storage-part")) box.disabled = !idle;  // R41: no cleanup selection while running
  for (const entry of ASSET_ACTIONS) setAction(entry.el, idle, busyReason);
  setAction($("#btn-import-knowledge"), idle, busyReason);
  for (const entry of KNOWLEDGE_ACTIONS) setAction(entry.el, idle, busyReason);
  setAction($("#btn-do-knowledge-export"), idle, busyReason);
  setAction($("#btn-do-knowledge-import"), idle && !!fieldValue("knowledge-import-src"),
            writeReason(fieldValue("knowledge-import-src") ? "" : "请填写知识包 zip 或目录"));
  for (const entry of FLOW_ACTIONS) setAction(entry.el, idle, busyReason);
  for (const entry of RESULT_ACTIONS) setAction(entry.el, idle && !offline, busyReason);
  if ($("#assets-action-hint")) {
    setMessage($("#assets-action-hint"),
               idle ? "" : `${busyReason}；资产页列表只读可见，详情/导出/删除/导入已禁用`, !idle);
  }
  if ($("#knowledge-action-hint")) {
    setMessage($("#knowledge-action-hint"),
               idle ? "" : `${busyReason}；知识包列表只读可见，导出/导入已禁用`, !idle);
  }
  if ($("#storage-action-hint")) {
    setMessage($("#storage-action-hint"), idle ? "" : busyReason, !idle);
  }

  // ---- settings ----
  setAction($("#btn-save-settings"), idle && settings.ok, writeReason(settings.reason));
  if ($("#btn-save-settings") && !idle) {
    $("#btn-save-settings").title = busyReason;
  }

  // ---- approval gate (D5/R7) ----
  const approvalReady = mode === "awaiting" && !INFLIGHT.approval;
  setAction($("#btn-approve"), approvalReady,
            mode === "awaiting" ? "正在提交审批…" : "当前没有待审批项");
  setAction($("#btn-reject"), approvalReady,
            mode === "awaiting" ? "正在提交审批…" : "当前没有待审批项");
  setAction($("#btn-abandon"), approvalReady,
            mode === "awaiting" ? "正在提交审批…" : "当前没有待审批项");

  // ---- import wizard ----
  refreshWizardActions();
  // Write inputs are disabled directly; hints stay as the explanation.
  setWriteInputsLocked(!idle);

  if (typeof document !== "undefined" && document.body && document.body.classList) {
    document.body.classList.toggle("offline", offline);
  }
  return mode;
}

function fmtBytes(n) {
  const v = Number(n) || 0;
  if (v >= 1024 ** 3) return `${(v / 1024 ** 3).toFixed(2)} GB`;
  if (v >= 1024 ** 2) return `${(v / 1024 ** 2).toFixed(1)} MB`;
  if (v >= 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${v} B`;
}

/* ---------------- tabs / modals ---------------- */
let SETTINGS_REFRESH = null;

/* Re-read the cheap server-derived settings snapshot (API key hint / model /
 * data root) without touching user input.  Tab activation uses it as a light
 * "page refresh": settings may have changed in the modal or externally, and
 * gating buttons must not stay stale until the user clicks them. */
async function refreshSettingsSnapshot() {
  if (SETTINGS_REFRESH) return SETTINGS_REFRESH;
  SETTINGS_REFRESH = (async () => {
    try {
      const s = await call("get_settings");
      if (s && typeof s === "object" && "api_key_hint" in s) {
        applySettingsSnapshot(s);
        const keyInput = $("#set-key");
        if (keyInput && !keyInput.value) {
          keyInput.placeholder = s.api_key_hint
            ? `已配置 ${s.api_key_hint}，留空不修改` : "未配置";
        }
      }
    } catch (_err) {
      /* best-effort: keep the last known snapshot */
    }
    return LAST_SETTINGS;
  })();
  try {
    return await SETTINGS_REFRESH;
  } finally {
    SETTINGS_REFRESH = null;
  }
}

function showTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.remove("active"));
  const panel = $(`#tab-${name}`);
  if (panel) panel.classList.add("active");
  // Help/settings are modal dialogs, never tab panels: opening them must not
  // leave a stale panel or steal the active tab.
  const refresh = refreshSettingsSnapshot();
  if (name === "assets") { refreshAssets(); loadStorage(); refreshKnowledge(); }
  // The apply asset selector is populated by refreshAssets(); refresh on entry
  // too so a startup race or an asset created elsewhere cannot leave it empty.
  if (name === "apply") { refreshAssets(); }
  return refresh;
}
const MODAL_STACK = [];

function visibleModals() {
  return $$(".modal").filter((el) => !el.classList.contains("hidden") && el.style.display !== "none");
}

function syncModalChrome() {
  const open = visibleModals().length > 0;
  const body = typeof document !== "undefined" ? document.body : null;
  if (body && body.classList) body.classList.toggle("modal-open", open);
}

function openModal(name) {
  const el = $(`#modal-${name}`);
  if (!el) return false;
  el.classList.remove("hidden");
  // Inline display makes the overlay independent from stale cached CSS.
  el.style.display = "flex";
  el.setAttribute("aria-hidden", "false");
  if (!MODAL_STACK.includes(name)) MODAL_STACK.push(name);
  syncModalChrome();
  if (name === "settings") loadSettings();
  if (name === "help") setHelpTab("start");
  const target = el.querySelector("[data-autofocus], .modal-close");
  if (target && typeof target.focus === "function") {
    try { target.focus(); } catch (_e) { /* focus is best-effort */ }
  }
  return true;
}

function closeModal(name) {
  const el = $(`#modal-${name}`);
  if (!el) return false;
  el.classList.add("hidden");
  el.style.display = "none";
  el.setAttribute("aria-hidden", "true");
  const idx = MODAL_STACK.indexOf(name);
  if (idx >= 0) MODAL_STACK.splice(idx, 1);
  syncModalChrome();
  if (name === "help") markHelpSeen();
  return true;
}

function closeTopModal() {
  const visible = visibleModals();
  if (!visible.length) return false;
  // Prefer the explicit stack (handles nested/stacked dialogs), fall back to DOM order.
  for (let i = MODAL_STACK.length - 1; i >= 0; i--) {
    const el = $(`#modal-${MODAL_STACK[i]}`);
    if (el && !el.classList.contains("hidden")) {
      closeModal(MODAL_STACK[i]);
      return true;
    }
  }
  const name = visible[visible.length - 1].id.replace(/^modal-/, "");
  closeModal(name);
  return true;
}

function modalKeydown(event) {
  if (!event) return;
  if (event.key === "Escape" || event.key === "Esc" || event.keyCode === 27) {
    if (closeTopModal()) {
      if (event.preventDefault) event.preventDefault();
      if (event.stopPropagation) event.stopPropagation();
    }
  }
}
function setHelpTab(name) {
  $$(".subtab").forEach((b) => b.classList.toggle("active", b.dataset.sub === name));
  for (const block of ["start", "build", "apply", "assets"]) {
    const el = $(`#help-${block}`);
    if (el) el.classList.toggle("hidden", block !== name);
  }
}

function bindChrome() {
  $$("[data-tab]").forEach((btn) => { btn.onclick = () => showTab(btn.dataset.tab); });
  $$("[data-modal]").forEach((btn) => {
    btn.onclick = (event) => {
      if (event && event.preventDefault) event.preventDefault();
      openModal(btn.dataset.modal);
    };
  });
  $$("[data-close]").forEach((btn) => { btn.onclick = () => closeModal(btn.dataset.close); });
  $$(".subtab").forEach((btn) => { btn.onclick = () => setHelpTab(btn.dataset.sub); });
  $$(".modal").forEach((m) => {
    m.addEventListener("click", (e) => {
      if (e.target === m) {
        const name = m.id.replace(/^modal-/, "");
        closeModal(name);
      }
    });
  });
  if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
    document.addEventListener("keydown", modalKeydown);
  }
}

/* ---------------- file/directory pickers ---------------- */
async function pickPath({ kind = "file", purpose = "data", title = "" } = {}) {
  const res = await call("choose_path", { kind, purpose, title });
  if (!res || !res.ok) {
    if (res && res.cancelled) return null;
    toast((res && res.message) || "无法选择路径", true);
    return null;
  }
  return res.path || (res.paths && res.paths[0]) || null;
}

async function chooseInto(inputId, kind, purpose) {
  const input = $(`#${inputId}`);
  if (!input) return null;
  const path = await pickPath({ kind, purpose: purpose || "data" });
  if (path) {
    input.value = path;
    // File pickers set values programmatically: recompute the button matrix
    // immediately so "检查数据"/wizard scan enable without touching another field.
    refreshActionState();
  }
  return path;
}

function bindPickers() {
  $$("[data-pick-into]").forEach((btn) => {
    btn.onclick = () => chooseInto(btn.dataset.pickInto, btn.dataset.pickKind || "file",
                                   btn.dataset.pickPurpose || "data");
  });
}

/* ---------------- settings ---------------- */
function setMessage(el, text, isErr = false) {
  if (!el) return;
  el.textContent = text || "";
  el.classList.toggle("warn", !!text && !isErr);
  el.classList.toggle("error", !!isErr);
  el.style.color = isErr ? "var(--err)" : (text ? "var(--warn)" : "");
}

function storageMax(u) {
  const v = Number(u && (u.max_limit_gb ?? u.recommended_limit_gb));
  return Number.isFinite(v) && v > 0 ? v : null;
}

function setAdoptButtons(u) {
  const show = !!(u && (u.over_max || u.adopt_available));
  for (const id of ["btn-adopt-max-storage", "btn-adopt-max-settings"]) {
    const btn = $(`#${id}`);
    if (btn) btn.classList.toggle("hidden", !show);
  }
}

function renderStorageHints(u) {
  const maxGb = storageMax(u);
  const free = Number(u && u.disk_free_gb);
  const maxText = maxGb == null
    ? "最大上限不可用（磁盘信息读取失败）"
    : `最大上限 ${fmtGb(maxGb)} GB` +
      (Number.isFinite(free) ? `（磁盘剩余 ${fmtGb(free)} GB 的 90%）` : "");
  const hint = $("#storage-limit-hint");
  if (hint) {
    const source = u && u.limit_source ? ` · 当前来源：${u.limit_source}` : "";
    hint.textContent = maxText + source;
  }
  const settingsHint = $("#set-storage-recommended");
  if (settingsHint) settingsHint.textContent = maxText;
  const warning = $("#storage-limit-warning");
  if (warning) {
    const bits = [];
    if (u && u.limit_warning) bits.push(u.limit_warning);
    if (u && u.over_max) {
      const cfg = Number(u.config_limit_gb);
      bits.push(`配置上限 ${fmtGb(cfg)} GB 超过当前最大上限 ${fmtGb(maxGb)} GB；` +
                "已按最大上限生效但未改写配置，请点“采用最大上限”。");
    } else if (u && u.config_limit_gb !== null && u.config_limit_gb !== undefined) {
      bits.push(`配置上限 ${fmtGb(Number(u.config_limit_gb))} GB（生效 ${fmtGb(Number(u.effective_limit_gb ?? u.limit_gb))} GB）。`);
    }
    if (u && u.over_limit) bits.push("存储已超限：新的构建/预处理会被阻止。");
    setMessage(warning, bits.join("；"), !!bits.length);
  }
  setAdoptButtons(u);
}

function fmtGb(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n >= 100 ? n.toFixed(0) : n.toFixed(2);
}

function parseStorageLimit(raw) {
  const text = String(raw === null || raw === undefined ? "" : raw).trim();
  if (!text) return { ok: true, value: null, recommended: true };
  const value = Number(text);
  if (/^[+-]?(?:Infinity|NaN)$/i.test(text)) {
    return { ok: false, error: "存储上限必须是有限数值，不能是 Infinity/NaN" };
  }
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(text)) {
    return { ok: false, error: "请输入数字（GB）；留空表示使用最大上限" };
  }
  if (!Number.isFinite(value)) return { ok: false, error: "存储上限必须是有限数值，不能是 Infinity/NaN" };
  if (value <= 0) return { ok: false, error: "存储上限必须大于 0" };
  if (value > 8e9) return { ok: false, error: "存储上限数值过大（最大 8e9 GB）" };
  const maxGb = storageMax(LAST_STORAGE);
  if (maxGb != null && value > maxGb + 1e-9) {
    const free = LAST_STORAGE && LAST_STORAGE.disk_free_gb;
    return {
      ok: false,
      error: `存储上限 ${fmtGb(value)} GB 超过最大上限 ${fmtGb(maxGb)} GB` +
        (free != null ? `（磁盘剩余 ${fmtGb(free)} GB 的 90%）` : "") +
        "；请使用最大上限或先清理磁盘",
    };
  }
  return { ok: true, value };
}

async function loadSettings() {
  const s = await call("get_settings");
  if (!s) return s;
  LAST_SETTINGS = s;
  $("#set-base").value = s.base_url || "";
  $("#set-model").value = s.model || "";
  $("#set-root").value = s.data_root || "";
  if ($("#set-storage")) {
    // Empty means "use the dynamic maximum", so a default-managed limit is
    // shown as an empty field with a maximum hint.
    $("#set-storage").value = s.storage_limit_gb === null || s.storage_limit_gb === undefined
      ? "" : s.storage_limit_gb;
  }
  if ($("#set-language")) $("#set-language").value = s.language || "zh";
  if ($("#set-auto-approve")) $("#set-auto-approve").checked = s.auto_approve !== false;
  $("#set-key").value = "";
  $("#set-key").placeholder = s.api_key_hint ? `已配置 ${s.api_key_hint}，留空不修改` : "未配置";
  // The dynamic maximum depends on the data root's disk. Refetch when the root
  // changed (including "data path" edits made in this modal), otherwise reuse.
  if (!LAST_STORAGE || STORAGE_ROOT !== (s.data_root || "")) {
    const rep = await call("storage_report");
    if (rep && rep.ok) {
      LAST_STORAGE = rep;
      STORAGE_ROOT = rep.data_root || s.data_root || "";
    }
  }
  if (LAST_STORAGE) renderStorageHints(LAST_STORAGE);
  refreshActionState();
  return s;
}

function applySettingsSnapshot(snapshot) {
  LAST_SETTINGS = Object.assign({}, LAST_SETTINGS || {}, snapshot || {});
  refreshActionState();
  return LAST_SETTINGS;
}

async function saveSettings() {
  if (INFLIGHT.settings) return { ok: false, message: "already saving" };
  INFLIGHT.settings = true;
  refreshActionState();
  try {
    return await saveSettingsInner();
  } finally {
    INFLIGHT.settings = false;
    refreshActionState();
  }
}

async function saveSettingsInner() {
  const settingsForm = settingsFormState();
  if (!settingsForm.ok) {
    setMessage($("#settings-msg"), settingsForm.reason, true);
    toast(settingsForm.reason, true);
    return { ok: false, code: "F-001", message: settingsForm.reason };
  }
  const raw = $("#set-storage") ? $("#set-storage").value : "";
  const parsed = parseStorageLimit(raw);
  if (!parsed.ok) {
    setMessage($("#settings-msg"), parsed.error, true);
    toast(parsed.error, true);
    return { ok: false, code: "F-001", message: parsed.error };
  }
  const patch = {
    base_url: $("#set-base").value.trim(),
    model: $("#set-model").value.trim(),
    data_root: $("#set-root").value.trim(),
    auto_approve: $("#set-auto-approve") ? $("#set-auto-approve").checked : true,
    language: $("#set-language") ? $("#set-language").value : "zh",
    agent_max_output_tokens: Number($("#set-agent-max-output")
      ? $("#set-agent-max-output").value : 80000),
    agent_max_versions: Number($("#set-agent-max-versions")
      ? $("#set-agent-max-versions").value : 4),
  };
  const key = $("#set-key").value.trim();
  if (key) patch.api_key = key;
  const rootChanged = !!(patch.data_root && patch.data_root !==
                         ((LAST_SETTINGS && LAST_SETTINGS.data_root) || ""));
  const saved = await call("save_settings", patch);
  // Refresh the snapshot immediately: the "go to settings" shortcut and the
  // build gate read LAST_SETTINGS.api_key_hint, and must update without
  // waiting for another tab switch / manual reload.
  if (saved && typeof saved === "object" && "api_key_hint" in saved) {
    applySettingsSnapshot(saved);
  }
  const limitRes = await call("set_storage_limit",
                              { storage_limit_gb: parsed.value });
  // A different data root can live on a different disk: refresh the storage
  // snapshot so the max/limit hints follow the new path, not the old disk.
  let storageSnapshot = limitRes;
  if (rootChanged) {
    const fresh = await call("storage_report");
    if (fresh && fresh.ok) storageSnapshot = fresh;
  }
  if (!limitRes || !limitRes.ok) {
    if (storageSnapshot && storageSnapshot.ok) {
      LAST_STORAGE = storageSnapshot;
      STORAGE_ROOT = storageSnapshot.data_root || patch.data_root || STORAGE_ROOT;
      renderStorageHints(LAST_STORAGE);
    }
    const maxGb = (LAST_STORAGE && storageMax(LAST_STORAGE))
      ?? (limitRes && (limitRes.max_limit_gb
        ?? (limitRes.detail && limitRes.detail.max_limit_gb)
        ?? limitRes.recommended_limit_gb));
    const msg = `${(limitRes && limitRes.message) || "存储上限保存失败"}` +
      (maxGb != null ? `（最大上限 ${fmtGb(maxGb)} GB）` : "");
    setMessage($("#settings-msg"), msg, true);
    toast(msg, true);
    return limitRes;
  }
  LAST_STORAGE = storageSnapshot;
  STORAGE_ROOT = storageSnapshot.data_root || patch.data_root || STORAGE_ROOT;
  renderStorageHints(LAST_STORAGE);
  setMessage($("#settings-msg"), "已保存", false);
  toast("设置已保存");
  closeModal("settings");
  loadStorage();
  return { ok: true, settings: patch, storage: limitRes };
}

function useRecommendedStorage(which) {
  const maxGb = storageMax(LAST_STORAGE);
  if (maxGb == null) {
    toast("暂时无法读取当前最大上限，请点“刷新”后重试", true);
    return null;
  }
  const value = String(Number(maxGb.toFixed(3)));
  const input = which === "settings" ? $("#set-storage") : $("#storage-limit-input");
  if (input) input.value = value;
  toast(`已填入最大上限 ${value} GB`);
  return value;
}

async function adoptStorageMax() {
  if (INFLIGHT.maintenance) return { ok: false, message: "maintenance already running" };
  INFLIGHT.maintenance = true;
  refreshActionState();
  let res;
  try {
    res = await call("adopt_storage_max", {});
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
  if (!res || !res.ok) {
    const msg = (res && res.message) || "采用最大上限失败";
    setMessage($("#storage-msg"), msg, true);
    setMessage($("#settings-msg"), msg, true);
    toast(msg, true);
    return res;
  }
  LAST_STORAGE = res;
  STORAGE_ROOT = res.data_root || STORAGE_ROOT;
  renderStorage(res);
  if ($("#set-storage")) {
    $("#set-storage").value = res.config_limit_gb ?? res.max_limit_gb ?? "";
  }
  renderStorageHints(res);
  setMessage($("#storage-msg"), `已采用最大上限 ${fmtGb(res.max_limit_gb)} GB`, false);
  setMessage($("#settings-msg"), `已采用最大上限 ${fmtGb(res.max_limit_gb)} GB`, false);
  toast("已采用当前最大上限");
  return res;
}

/* ---------------- assets ---------------- */
let ASSETS = [];
let EXPORT_TARGET = null;

async function refreshAssets() {
  const rows = (await call("list_assets")) || [];
  ASSETS = Array.isArray(rows) ? rows : [];
  ASSET_ACTIONS.length = 0;
  const body = $("#assets-body");
  const sel = $("#apply-asset");
  if (body) body.innerHTML = "";
  if (sel) sel.innerHTML = "";
  if (!ASSETS.length) {
    if (body) body.innerHTML = `<tr><td colspan="8" class="muted">暂无资产</td></tr>`;
    updateApplyHints();
    refreshActionState();
    return;
  }
  for (const a of ASSETS) {
    if (body) {
      const tr = document.createElement("tr");
      for (const v of [a.name, a.version, a.asset_class, fmt(a.ba), fmt(a.auc),
                       a.n ?? "", fmtBytes(a.size_bytes)]) {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      }
      const act = document.createElement("td");
      act.className = "asset-actions";
      const detail = document.createElement("button");
      detail.className = "ghost small";
      detail.textContent = "详情";
      detail.onclick = () => openAssetDetail(a.path);
      const exp = document.createElement("button");
      exp.className = "ghost small";
      exp.textContent = "导出";
      exp.onclick = () => openAssetExport(a.path);
      const del = document.createElement("button");
      del.className = "ghost small danger";
      del.textContent = "删除";
      del.onclick = () => deleteAsset(a.path);
      act.appendChild(detail);
      act.appendChild(exp);
      act.appendChild(del);
      ASSET_ACTIONS.push({ el: detail, name: a.name }, { el: exp, name: a.name },
                         { el: del, name: a.name });
      tr.appendChild(act);
      body.appendChild(tr);
    }
    if (sel) {
      const opt = document.createElement("option");
      opt.value = a.path || a.name;
      opt.textContent = `${a.name} (${a.asset_class || "full"}, BA ${fmt(a.ba)})`;
      sel.appendChild(opt);
    }
  }
  updateApplyHints();
}

function assetByRef(ref) {
  return ASSETS.find((a) => a.path === ref || a.name === ref) || null;
}

function currentAsset() {
  const sel = $("#apply-asset");
  return sel ? assetByRef(sel.value) : null;
}

function updateApplyHints() {
  const op = $("#apply-op") ? $("#apply-op").value : "analysis";
  const mode = $("#apply-mode");
  const asset = currentAsset();
  const batchOnly = !!(asset && asset.requires_batch);
  if (mode) {
    Array.from(mode.options || []).forEach((opt) => {
      opt.disabled = op === "analysis" && batchOnly && opt.value !== "batch";
    });
    if (op === "analysis" && batchOnly && mode.value !== "batch") mode.value = "batch";
  }
  if ($("#labels-row")) $("#labels-row").classList.toggle("hidden", op !== "analysis");
  if ($("#export-row")) $("#export-row").classList.toggle("hidden", op !== "preprocess");
  const hint = $("#apply-hint");
  if (!hint) return;
  if (!asset) {
    hint.textContent = "请选择一个资产。";
  } else if (op === "analysis" && batchOnly) {
    const why = (asset.feature_scope === "batch")
      ? "特征统计在批次上计算" : `受试者自适应（${asset.adaptation || "batch"}）`;
    hint.textContent = `资产 ${asset.name} 需要批量输入：${why}，只能批量应用。`;
  } else if (op === "preprocess") {
    hint.textContent = "仅预处理：只接受原生 EDF/BDF/SET（单文件或目录），不加载模型、不预测。";
  } else {
    hint.textContent = `资产 ${asset.name} 可用于 ${(asset.apply_modes || ["batch", "single", "segment"]).join(" / ")}。`;
  }
  refreshActionState();
}

const R88_HIDDEN_VALIDATION = ["protocol", "selection", "evaluation_kind", "n_folds",
  "val_reuse", "val_ratio", "dev", "dev_cv_ba", "split", "split_mode"];

function sanitizeAssetDetail(detail) {
  // R88: the asset page never exposes internal validation/split vocabulary.
  if (!detail || typeof detail !== "object") return detail;
  const d = JSON.parse(JSON.stringify(detail));
  const strip = (obj) => {
    if (!obj || typeof obj !== "object") return obj;
    for (const key of Object.keys(obj)) {
      if (R88_HIDDEN_VALIDATION.includes(key)) { delete obj[key]; continue; }
      strip(obj[key]);
    }
    return obj;
  };
  if (d.validation && typeof d.validation === "object") {
    d.validation = { metrics: d.validation.metrics || {} };
  }
  if (d.raw && typeof d.raw === "object" && d.raw.validation) {
    d.raw.validation = { metrics: d.raw.validation.metrics || {} };
  }
  strip(d.raw);
  return d;
}

function labelsText(labels) {
  const entries = Object.entries(labels || {});
  if (!entries.length) return "—";
  return entries.map(([code, name]) => `${code}=${name}`).join(" · ");
}

function openAssetDetail(path) {
  call("asset_detail", { path }).then((res) => {
    if (!res || !res.ok) { toast((res && res.message) || "无法读取资产", true); return; }
    const d = sanitizeAssetDetail(res.detail);
    const box = $("#detail-summary");
    if (box) {
      box.innerHTML = "";
      const items = [
        ["名称", d.name], ["版本", d.version], ["类型", d.asset_class],
        ["BA", fmt(d.validation && d.validation.metrics && d.validation.metrics.balanced_accuracy)],
        ["AUC", fmt(d.validation && d.validation.metrics && (d.validation.metrics.auc ?? d.validation.metrics.roc_auc))],
        ["自适应", (d.adaptation && d.adaptation.kind) || "none"],
        ["标签映射", labelsText(d.labels)],
        ["可用模式", (d.apply_modes || []).join(" / ")],
        ["大小", fmtBytes(d.size_bytes)], ["文件数", d.n_files],
      ];
      for (const [k, v] of items) {
        const div = document.createElement("div");
        div.className = "metric";
        div.innerHTML = `<span class="muted">${escapeHtml(k)}</span><b>${escapeHtml(String(v ?? "—"))}</b>`;
        box.appendChild(div);
      }
    }
    if ($("#detail-title")) $("#detail-title").textContent = `资产详情：${d.name}`;
    if ($("#detail-files")) $("#detail-files").textContent = (d.files || []).map((f) => `${f.path}  (${fmtBytes(f.size)})`).join("\n");
    if ($("#detail-json")) $("#detail-json").textContent = JSON.stringify(d.raw || d, null, 2);
    openModal("asset-detail");
  });
}

function openAssetExport(path) {
  EXPORT_TARGET = path;
  const a = assetByRef(path);
  if ($("#export-asset-name")) $("#export-asset-name").textContent = a ? `导出 ${a.name} (v${a.version})` : String(path);
  if ($("#export-dest")) $("#export-dest").value = "";
  if ($("#export-license")) $("#export-license").value = (a && a.license) || "";
  if ($("#export-result")) $("#export-result").classList.add("hidden");
  if ($("#export-msg")) $("#export-msg").textContent = "";
  openModal("asset-export");
}

async function doExport() {
  if (INFLIGHT.export) return { ok: false, message: "export already running" };
  if (!EXPORT_TARGET) return;
  const req = {
    path: EXPORT_TARGET,
    dest: $("#export-dest") ? $("#export-dest").value.trim() : "",
    archive: ($("#export-format") ? $("#export-format").value : "zip") !== "dir",
    license: $("#export-license") ? $("#export-license").value.trim() : "",
  };
  INFLIGHT.export = true;
  refreshActionState();
  let res;
  try {
    res = await call("export_asset", req);
  } finally {
    INFLIGHT.export = false;
    refreshActionState();
  }
  if ($("#export-result")) $("#export-result").classList.remove("hidden");
  if (!res || !res.ok) {
    if ($("#export-msg")) $("#export-msg").textContent = `${(res && res.code) || ""} ${(res && res.message) || ""}`;
    toast((res && res.message) || "导出失败", true);
    return;
  }
  if ($("#export-result")) $("#export-result").textContent = JSON.stringify(res.result, null, 2);
  if ($("#export-msg")) $("#export-msg").textContent = `已导出：${res.path}`;
  toast("资产已导出");
  loadStorage();
}

function openAssetImport() {
  if ($("#import-src")) $("#import-src").value = "";
  if ($("#import-name")) $("#import-name").value = "";
  if ($("#import-license")) $("#import-license").value = "";
  if ($("#import-result")) $("#import-result").classList.add("hidden");
  if ($("#import-msg")) $("#import-msg").textContent = "";
  openModal("asset-import");
}

async function doImport() {
  if (INFLIGHT.import) return { ok: false, message: "import already running" };
  const req = {
    src: $("#import-src") ? $("#import-src").value.trim() : "",
    name: $("#import-name") ? $("#import-name").value.trim() : "",
    license: $("#import-license") ? $("#import-license").value.trim() : "",
  };
  if (!req.src) { toast("请填写资产来源路径", true); return; }
  INFLIGHT.import = true;
  refreshActionState();
  let res;
  try {
    res = await call("import_asset", req);
  } finally {
    INFLIGHT.import = false;
    refreshActionState();
  }
  if ($("#import-result")) $("#import-result").classList.remove("hidden");
  if (!res || !res.ok) {
    if ($("#import-msg")) $("#import-msg").textContent = `${(res && res.code) || ""} ${(res && res.message) || ""}`;
    toast((res && res.message) || "导入失败", true);
    return;
  }
  if ($("#import-result")) $("#import-result").textContent = JSON.stringify(res.result, null, 2);
  if ($("#import-msg")) $("#import-msg").textContent = `已导入：${res.result.name} (v${res.result.version})`;
  toast("资产已导入");
  refreshAssets();
  loadStorage();
}

function openExportAll() {
  if (!ASSETS.length) { toast("暂无资产可导出", true); return false; }
  if ($("#export-all-summary")) {
    $("#export-all-summary").textContent =
      `共 ${ASSETS.length} 个资产；逐个导出为 zip（含 MANIFEST + sha256），不覆盖已有文件。`;
  }
  if ($("#export-all-dest")) $("#export-all-dest").value = "";
  if ($("#export-all-fill")) $("#export-all-fill").style.width = "0%";
  if ($("#export-all-status")) $("#export-all-status").textContent = `0 / ${ASSETS.length}`;
  if ($("#export-all-list")) $("#export-all-list").innerHTML = "";
  if ($("#export-all-msg")) $("#export-all-msg").textContent = "";
  openModal("export-all");
  refreshActionState();
  return true;
}

async function doExportAll() {
  if (INFLIGHT.export) return { ok: false, message: "export already running" };
  if (!ASSETS.length) { toast("暂无资产可导出", true); return; }
  INFLIGHT.export = true;
  refreshActionState();
  try {
  const dest = $("#export-all-dest") ? $("#export-all-dest").value.trim() : "";
  const items = ASSETS.slice();
  const box = $("#export-all-list");
  if (box) box.innerHTML = "";
  let ok = 0, fail = 0;
  for (let i = 0; i < items.length; i++) {
    const a = items[i];
    if ($("#export-all-status")) $("#export-all-status").textContent = `正在导出 ${i + 1} / ${items.length}`;
    if ($("#export-all-fill")) $("#export-all-fill").style.width = `${Math.round((i / items.length) * 100)}%`;
    const res = await call("export_asset", { path: a.path, dest: dest || null, archive: true });
    const success = !!(res && res.ok);
    if (success) ok++; else fail++;
    if (box) {
      const row = document.createElement("div");
      row.className = "list-row";
      row.innerHTML = `<div><b>${escapeHtml(a.name)}</b>
        <span class="tag ${success ? "ok" : "err"}">${success ? "成功" : "失败"}</span>
        <div class="meta">${escapeHtml(success ? (res.path || "") : ((res && res.message) || "导出失败"))}</div></div>`;
      box.appendChild(row);
    }
  }
  if ($("#export-all-fill")) $("#export-all-fill").style.width = "100%";
  if ($("#export-all-status")) $("#export-all-status").textContent = `完成：${ok} 成功 / ${fail} 失败`;
  const msg = `导出全部完成：${ok} 成功，${fail} 失败` + (dest ? `；目标 ${dest}` : "；目标 数据根 exports/");
  if ($("#export-all-msg")) $("#export-all-msg").textContent = msg;
  toast(msg, fail > 0);
  loadStorage();
  return { ok: fail === 0, exported: ok, failed: fail };
  } finally {
    INFLIGHT.export = false;
    refreshActionState();
  }
}

async function deleteAsset(path) {
  if (INFLIGHT.maintenance) return { ok: false, message: "maintenance already running" };
  const a = assetByRef(path);
  const name = a ? a.name : path;
  const ok = window.confirm ? window.confirm(`删除资产 ${name}？\n只删除数据根 assets/ 下的目录，已导出的副本不受影响。`) : true;
  if (!ok) return;
  INFLIGHT.maintenance = true;
  refreshActionState();
  let res;
  try {
    res = await call("delete_asset", { path });
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
  if (!res || !res.ok) { toast((res && res.message) || "删除失败", true); return; }
  toast("资产已删除");
  refreshAssets();
  loadStorage();
}

/* ---------------- knowledge packs (R25/R40) ---------------- */
let KNOWLEDGE = [];
let KNOWLEDGE_TARGET = null;

function knowledgeVersionLabel(p) {
  const version = Number(p && p.version);
  if (version === 0) return "legacy";
  const label = p && p.version_str;
  const suffix = label && String(label) !== String(version) ? ` (${label})` : "";
  return `v${version}${suffix}`;
}

function renderKnowledge(packs) {
  KNOWLEDGE = Array.isArray(packs) ? packs : [];
  KNOWLEDGE_ACTIONS.length = 0;
  const body = $("#knowledge-body");
  if (!body) return;
  body.innerHTML = "";
  if (!KNOWLEDGE.length) {
    body.innerHTML = `<tr><td colspan="6" class="muted">暂无知识包：数据根 knowledge/ 下没有 base/overlay 包。</td></tr>`;
    return;
  }
  for (const p of KNOWLEDGE) {
    const tr = document.createElement("tr");
    for (const value of [p.layer, p.pack_id, knowledgeVersionLabel(p),
                         p.license || "—", p.n_entries ?? 0]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    }
    const act = document.createElement("td");
    act.className = "asset-actions";
    const exp = document.createElement("button");
    exp.className = "ghost small";
    exp.textContent = "导出";
    exp.onclick = () => openKnowledgeExport(p);
    act.appendChild(exp);
    KNOWLEDGE_ACTIONS.push({ el: exp, pack_id: p.pack_id });
    tr.appendChild(act);
    body.appendChild(tr);
  }
}

async function refreshKnowledge() {
  const res = await call("list_knowledge_packs");
  if (!res || !res.ok) {
    renderKnowledge([]);
    if ($("#knowledge-msg")) {
      setMessage($("#knowledge-msg"),
                 `${(res && res.code) || ""} ${(res && res.message) || "无法读取知识包"}`.trim(), true);
    }
    refreshActionState();
    return res;
  }
  renderKnowledge(res.packs);
  if ($("#knowledge-msg")) setMessage($("#knowledge-msg"), "", false);
  refreshActionState();
  return res;
}

function openKnowledgeExport(pack) {
  KNOWLEDGE_TARGET = pack;
  if ($("#knowledge-export-label")) {
    $("#knowledge-export-label").textContent =
      `导出 ${pack.layer} 知识包 ${pack.pack_id} ${knowledgeVersionLabel(pack)}（zip，含 MANIFEST + sha256）`;
  }
  if ($("#knowledge-export-dest")) $("#knowledge-export-dest").value = "";
  if ($("#knowledge-export-license")) $("#knowledge-export-license").value = pack.license || "";
  if ($("#knowledge-export-result")) $("#knowledge-export-result").classList.add("hidden");
  if ($("#knowledge-export-msg")) setMessage($("#knowledge-export-msg"), "", false);
  openModal("knowledge-export");
  refreshActionState();
}

async function doKnowledgeExport() {
  if (INFLIGHT.export) return { ok: false, message: "export already running" };
  if (!KNOWLEDGE_TARGET) return { ok: false, message: "没有选择知识包" };
  const target = KNOWLEDGE_TARGET;
  const req = {
    layer: target.layer,
    pack_id: target.pack_id,
    version: target.version,
    dest: $("#knowledge-export-dest") ? $("#knowledge-export-dest").value.trim() : "",
    license: $("#knowledge-export-license") ? $("#knowledge-export-license").value.trim() : "",
  };
  INFLIGHT.export = true;
  refreshActionState();
  let res;
  try {
    res = await call("export_knowledge_pack", req);
  } finally {
    INFLIGHT.export = false;
    refreshActionState();
  }
  if (!res || !res.ok) {
    const msg = `${(res && res.code) || ""} ${(res && res.message) || "导出失败"}`.trim();
    if ($("#knowledge-export-msg")) setMessage($("#knowledge-export-msg"), msg, true);
    toast(msg, true);
    return res;
  }
  const out = res.result || {};
  if ($("#knowledge-export-result")) {
    $("#knowledge-export-result").classList.remove("hidden");
    $("#knowledge-export-result").textContent = JSON.stringify({
      path: out.path, layer: out.layer, pack_id: out.pack_id,
      version: out.version, version_str: out.version_str, license: out.license,
      n_files: out.n_files, total_bytes: out.total_bytes,
      content_hash: out.content_hash, manifest_sha256: out.manifest_sha256,
    }, null, 2);
  }
  const msg = `已导出：${out.path}（${out.n_files || 0} 个文件）`;
  if ($("#knowledge-export-msg")) setMessage($("#knowledge-export-msg"), msg, false);
  if ($("#knowledge-msg")) setMessage($("#knowledge-msg"), msg, false);
  toast("知识包已导出");
  loadStorage();
  return res;
}

function openKnowledgeImport() {
  if ($("#knowledge-import-src")) $("#knowledge-import-src").value = "";
  if ($("#knowledge-import-license")) $("#knowledge-import-license").value = "";
  if ($("#knowledge-import-conflict")) $("#knowledge-import-conflict").value = "rename";
  if ($("#knowledge-import-result")) $("#knowledge-import-result").classList.add("hidden");
  if ($("#knowledge-import-msg")) setMessage($("#knowledge-import-msg"), "", false);
  openModal("knowledge-import");
  refreshActionState();
}

async function doKnowledgeImport() {
  if (INFLIGHT.import) return { ok: false, message: "import already running" };
  const req = {
    src: $("#knowledge-import-src") ? $("#knowledge-import-src").value.trim() : "",
    on_conflict: $("#knowledge-import-conflict") ? $("#knowledge-import-conflict").value : "rename",
    license: $("#knowledge-import-license") ? $("#knowledge-import-license").value.trim() : "",
  };
  if (!req.src) { toast("请填写知识包 zip 或目录", true); return { ok: false, message: "src required" }; }
  INFLIGHT.import = true;
  refreshActionState();
  let res;
  try {
    res = await call("import_knowledge_pack", req);
  } finally {
    INFLIGHT.import = false;
    refreshActionState();
  }
  if (!res || !res.ok) {
    const msg = `${(res && res.code) || ""} ${(res && res.message) || "导入失败"}`.trim();
    if ($("#knowledge-import-result")) $("#knowledge-import-result").classList.add("hidden");
    if ($("#knowledge-import-msg")) setMessage($("#knowledge-import-msg"), msg, true);
    toast(msg, true);
    return res;
  }
  const out = res.result || {};
  if ($("#knowledge-import-result")) {
    $("#knowledge-import-result").classList.remove("hidden");
    $("#knowledge-import-result").textContent = JSON.stringify({
      pack_id: out.pack_id, requested_pack_id: out.requested_pack_id,
      renamed: out.renamed, layer: out.layer, version: out.version,
      version_str: out.version_str, license: out.license, n_files: out.n_files,
      content_hash: out.content_hash, dir: out.dir,
    }, null, 2);
  }
  const renamed = out.renamed
    ? `（原名 ${out.requested_pack_id}，重名已保存为 ${out.pack_id}）` : "";
  const msg = `已导入 ${out.pack_id}（${out.layer} ${knowledgeVersionLabel(out)}）${renamed}`;
  if ($("#knowledge-import-msg")) setMessage($("#knowledge-import-msg"), msg, false);
  if ($("#knowledge-msg")) setMessage($("#knowledge-msg"), msg, false);
  toast("知识包已导入");
  refreshKnowledge();
  loadStorage();
  return res;
}

/* ---------------- storage ---------------- */
async function loadStorage() {
  const res = await call("storage_report");
  if (!res || !res.ok) { if ($("#storage-summary")) $("#storage-summary").textContent = (res && res.message) || "无法读取存储"; return; }
  renderStorage(res);
}

function renderStorage(u) {
  if (!u) return;
  LAST_STORAGE = u;
  STORAGE_ROOT = u.data_root || STORAGE_ROOT;
  const used = Number(u.used_bytes) || 0;
  const maxGb = storageMax(u);
  const maxBytes = Number(u.max_limit_bytes)
    || (maxGb != null ? Math.round(maxGb * 1024 ** 3) : 0);
  const effectiveGb = Number(u.effective_limit_gb ?? u.limit_gb);
  const pct = maxBytes ? Math.min(100, Math.round((used / maxBytes) * 100)) : 0;
  const diskTotal = Number(u.disk_total_gb);
  const diskFree = Number(u.disk_free_gb);
  const diskUsedGb = Number.isFinite(diskTotal) && Number.isFinite(diskFree)
    ? Math.max(0, diskTotal - diskFree) : null;
  const diskPct = Number.isFinite(diskTotal) && diskTotal > 0 && diskUsedGb != null
    ? Math.min(100, Math.round((diskUsedGb / diskTotal) * 100)) : 0;
  const configGb = u.config_limit_gb === null || u.config_limit_gb === undefined
    ? null : Number(u.config_limit_gb);
  if ($("#storage-summary")) {
    const diskText = u.disk_available === false
      ? "磁盘信息不可用（使用回退最大上限）"
      : `磁盘 ${fmtGb(diskUsedGb)} / ${fmtGb(diskTotal)} GB，剩余 ${fmtGb(diskFree)} GB`;
    $("#storage-summary").textContent =
      `已用 ${fmtBytes(used)} / 最大上限 ${maxGb == null ? "—" : fmtGb(maxGb)} GB（${pct}%）· ` +
      `生效上限 ${Number.isFinite(effectiveGb) ? fmtGb(effectiveGb) : "—"} GB · ${diskText} · ` +
      `最大上限 = 磁盘剩余 × 90%` +
      (u.over_max ? " · 配置超过最大上限（已夹紧生效）" : "") +
      (u.over_limit ? " · 已超限，新的构建/预处理会被阻止" : "") +
      `；数据根：${u.data_root}`;
  }
  if ($("#storage-fill")) $("#storage-fill").style.width = `${pct}%`;
  if ($("#storage-pct")) $("#storage-pct").textContent = `${pct}%`;
  if ($("#disk-fill")) $("#disk-fill").style.width = `${diskPct}%`;
  if ($("#disk-pct")) $("#disk-pct").textContent = Number.isFinite(diskTotal) ? `${diskPct}%` : "—";
  if ($("#storage-used")) $("#storage-used").textContent = fmtBytes(used);
  if ($("#storage-limit")) $("#storage-limit").textContent = maxGb == null ? "—" : `${fmtGb(maxGb)} GB`;
  if ($("#storage-effective")) $("#storage-effective").textContent = Number.isFinite(effectiveGb) ? `${fmtGb(effectiveGb)} GB` : "—";
  if ($("#disk-total")) $("#disk-total").textContent = Number.isFinite(diskTotal) ? `${fmtGb(diskTotal)} GB` : "—";
  if ($("#disk-free")) $("#disk-free").textContent = Number.isFinite(diskFree) ? `${fmtGb(diskFree)} GB` : "—";
  if ($("#storage-recommended")) $("#storage-recommended").textContent = maxGb == null ? "—" : `${fmtGb(maxGb)} GB`;
  const cats = u.categories || {};
  const box = $("#storage-categories");
  if (box) {
    box.innerHTML = "";
    for (const [name, info] of Object.entries(cats)) {
      const div = document.createElement("div");
      div.className = "metric";
      div.innerHTML = `<span class="muted">${escapeHtml(name)}</span><b>${fmtBytes(info.bytes)}</b>`;
      box.appendChild(div);
    }
  }
  if ($("#storage-limit-input")) {
    $("#storage-limit-input").value = configGb === null ? "" : configGb;
  }
  renderStorageHints(u);
  if ($("#storage-msg")) {
    setMessage($("#storage-msg"),
               u.over_limit ? "存储已超限：请先清理再生成新产物。"
                            : (u.over_max ? "配置上限超过当前最大上限，已夹紧生效；可点“采用最大上限”。" : ""),
               !!(u.over_limit || u.over_max));
  }
  renderFlows(u.flows || []);
  renderExportStatus(u);
  renderCleanable(u);
  renderLastFinalize(u.last_finalize);
}

/* ---------------- lifecycle / exports / reset (R96, t11) ---------------- */
function renderFlows(rows) {
  const box = $("#flow-list");
  if (!box) return;
  box.innerHTML = "";
  FLOW_ACTIONS.length = 0;
  if (!rows.length) {
    box.textContent = "暂无任务 flow。构建或仅预处理后会在此出现。";
    return;
  }
  for (const row of rows) {
    const div = document.createElement("div");
    div.className = "list-row";
    const status = row.finalized_status || row.phase || "unknown";
    const tagCls = status === "done" ? "ok" : (status === "failed" ? "err" : "warn");
    const meta = [
      `阶段 ${row.phase || "?"}`, `终态 ${row.finalized_status || "未终结"}`,
      `导出 ${row.exports || 0}`, `可清理 ${(row.apply_outputs || []).filter((a) => a.state !== "done").length}`,
      `大小 ${fmtBytes(row.flow_dir_bytes)}`,
    ].join(" · ");
    div.innerHTML = `<div><b>${escapeHtml(row.flow_id)}</b>${row.is_current ? '<span class="tag ok">当前</span>' : ""}
      <span class="tag ${tagCls}">${escapeHtml(status)}</span>
      <div class="meta">${escapeHtml(meta)}</div></div>`;
    const actions = document.createElement("div");
    actions.className = "actions-inline";
    const btn = document.createElement("button");
    btn.className = "ghost small danger";
    btn.textContent = "重置";
    btn.onclick = () => openResetPreview(row.flow_id);
    actions.appendChild(btn);
    FLOW_ACTIONS.push({ el: btn, flow_id: row.flow_id });
    div.appendChild(actions);
    box.appendChild(div);
  }
}

function renderExportStatus(u) {
  const box = $("#export-status");
  const summary = $("#export-status-summary");
  if (!box) return;
  const info = u.exports || {};
  const rows = info.rows || [];
  const check = info.check || {};
  const missing = new Set((check.missing || []).map((m) => m.path));
  const changed = new Set((check.changed || []).map((m) => m.path));
  if (summary) {
    summary.textContent = `${info.count || rows.length} 条导出 · 台账校验 ` +
      (check.all_ok === false ? `异常（缺失 ${missing.size} / 变更 ${changed.size}）` : "正常") +
      (info.current_flow ? ` · 当前 flow ${info.current_flow}` : "");
  }
  box.innerHTML = "";
  if (!rows.length) {
    box.textContent = "暂无导出记录。资产/预处理产物导出后会登记到 exports/exports.jsonl。";
    return;
  }
  for (const row of rows.slice(0, 50)) {
    const div = document.createElement("div");
    div.className = "list-row";
    const state = changed.has(row.export_path) ? ["err", "已变更"]
      : (missing.has(row.export_path) ? ["warn", "目标缺失"] : ["ok", "可核对"]);
    div.innerHTML = `<div><b>${escapeHtml(row.kind || "export")}</b>
      <span class="tag ${state[0]}">${state[1]}</span>
      <div class="meta">${escapeHtml(row.source_path || "")} → ${escapeHtml(row.export_path || "")}</div>
      <div class="meta">flow ${escapeHtml(String(row.flow_id || "—"))} · ${fmtBytes(row.size)} · sha ${escapeHtml(String(row.sha256 || "").slice(0, 12))}</div></div>`;
    box.appendChild(div);
  }
}

function renderCleanable(u) {
  const box = $("#cleanable");
  if (!box) return;
  const apply = u.apply_outputs || [];
  const cleanable = apply.filter((a) => a.state !== "done");
  CLEANABLE_COUNT = cleanable.length;
  refreshActionState();
  box.innerHTML = "";
  if (!cleanable.length) {
    box.textContent = "没有未完成的应用输出；已完成的输出会保留。";
    return;
  }
  for (const item of cleanable) {
    const div = document.createElement("div");
    div.className = "list-row";
    div.innerHTML = `<div><b>应用输出（${escapeHtml(item.state || "unknown")}）</b>
      <div class="meta">${escapeHtml(item.path)} · flow ${escapeHtml(String(item.flow_id || "—"))}</div>
      <div class="meta">未写出 report.json 的半成品会由清理删除；已完成输出保留。</div></div>`;
    box.appendChild(div);
  }
}

function cleanupSummaryHtml(cleanup) {
  if (!cleanup) return "—";
  const parts = [];
  const files = cleanup.deleted_files;
  const bytes = cleanup.deleted_bytes;
  if (files != null || bytes != null) {
    parts.push(`删除 ${files ?? 0} 个文件（${fmtBytes(bytes)}）`);
  }
  if (Array.isArray(cleanup.kept_exports)) {
    parts.push(`保留已导出 ${cleanup.kept_exports.length} 项`);
  } else if (cleanup.kept_exports != null) {
    parts.push(`保留已导出 ${cleanup.kept_exports} 项`);
  }
  const apply = cleanup.apply || {};
  if (apply.kept || apply.deleted) {
    parts.push(`应用输出：保留 ${(apply.kept || []).length} / 删除 ${(apply.deleted || []).length}`);
  }
  if (cleanup.archive && cleanup.archive.path) {
    parts.push(`归档 ${cleanup.archive.path}（${cleanup.archive.files ?? 0} 文件）`);
  }
  if (cleanup.reason) parts.push(`原因：${cleanup.reason}`);
  if (cleanup.idempotent) parts.push("重复调用（幂等，无额外删除）");
  const detail = (cleanup.deleted || []).length
    ? `<div class="meta">删除路径：${escapeHtml(cleanup.deleted.slice(0, 8).join(", "))}${cleanup.deleted.length > 8 ? " …" : ""}</div>`
    : "";
  return `<div>${escapeHtml(parts.join("；"))}</div>${detail}`;
}

function renderLastFinalize(cleanup) {
  const box = $("#last-finalize");
  if (box) box.innerHTML = cleanupSummaryHtml(cleanup);
}

/* ---------------- reset preview + double confirmation ---------------- */
let RESET_FLOW = null;
let RESET_PREVIEW = null;

async function openResetPreview(flowId) {
  const res = await call("reset_preview", { flow_id: flowId });
  if (!res || !res.ok) { toast((res && res.message) || "无法生成重置清单", true); return res; }
  RESET_FLOW = res.flow_id;
  RESET_PREVIEW = res;
  if ($("#reset-flow-label")) {
    $("#reset-flow-label").textContent = `flow ${res.flow_id}` +
      (res.flow ? ` · 阶段 ${res.flow.phase || "?"} · 终态 ${res.flow.finalized_status || "未终结"}` : "");
  }
  const archive = res.archive || {};
  if ($("#reset-archive")) {
    $("#reset-archive").innerHTML = `<h3>1. 先归档（history）</h3>
      <div class="meta muted">${escapeHtml(archive.path_hint || "")}</div>
      <div class="muted">将写入 ${archive.files || 0} 个小文件（${fmtBytes(archive.bytes)}）：flow/日志/报告/工件 JSON + MANIFEST 哈希 + exported；大二进制跳过。</div>`;
  }
  if ($("#reset-delete")) {
    const rows = res.delete || [];
    const list = rows.slice(0, 20).map((r) => `<li>[${escapeHtml(r.kind)}] ${escapeHtml(r.path)}（${fmtBytes(r.bytes)}，${r.files} 文件）</li>`).join("");
    $("#reset-delete").innerHTML = `<h3>2. 再删除任务产物</h3>
      <div class="muted">共 ${rows.length} 项，${fmtBytes(res.delete_bytes)}，${res.delete_files || 0} 个文件${rows.length > 20 ? "（仅列前 20 项）" : ""}。</div>
      <ul>${list || "<li>无</li>"}</ul>`;
  }
  if ($("#reset-keep")) {
    const keep = res.keep || [];
    const list = keep.slice(0, 20).map((r) => `<li>[${escapeHtml(r.kind)}] ${escapeHtml(r.path || r.source || "")}</li>`).join("");
    $("#reset-keep").innerHTML = `<h3>3. 保留</h3>
      <ul>${list || "<li>无已导出副本</li>"}</ul>
      <div class="muted">共享目录保留：${escapeHtml((res.shared_keep || []).join(" / "))}；数据根外的用户源文件从不删除。</div>`;
  }
  if ($("#reset-warning")) $("#reset-warning").textContent = res.warning || "";
  if ($("#reset-export-dest")) $("#reset-export-dest").value = "";
  if ($("#reset-confirm")) $("#reset-confirm").checked = false;
  if ($("#reset-msg")) $("#reset-msg").textContent = "勾选下方确认后，重置按钮才会启用（二次确认）。";
  if ($("#reset-result")) { $("#reset-result").textContent = ""; $("#reset-result").classList.add("hidden"); }
  openModal("reset");
  refreshActionState();
  return res;
}

function updateResetConfirm() {
  refreshActionState();
}

async function confirmReset() {
  if (INFLIGHT.maintenance) return { ok: false, message: "maintenance already running" };
  if (!RESET_FLOW) { toast("请先查看重置清单", true); return; }
  if (!$("#reset-confirm") || !$("#reset-confirm").checked) {
    toast("请先勾选确认", true);
    return;
  }
  INFLIGHT.maintenance = true;
  refreshActionState();
  let res;
  try {
    res = await call("reset_flow", {
      flow_id: RESET_FLOW, reason: "user_confirmed_reset", confirmed: true,
    });
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
  if (!res || !res.ok) {
    if ($("#reset-msg")) $("#reset-msg").textContent = (res && res.message) || "重置失败";
    toast((res && res.message) || "重置失败", true);
    refreshActionState();
    return res;
  }
  const result = res.result || {};
  if ($("#reset-result")) {
    $("#reset-result").classList.remove("hidden");
    $("#reset-result").textContent = JSON.stringify(result, null, 2);
  }
  if ($("#reset-msg")) {
    $("#reset-msg").textContent = `已归档 ${result.archive && result.archive.path ? result.archive.path : "history"}；` +
      `删除 ${result.deleted_files || 0} 个文件（${fmtBytes(result.deleted_bytes)}）。`;
  }
  toast("flow 已重置");
  if (LAST_JOB) LAST_JOB.flow_id = null;
  RESET_FLOW = null; RESET_PREVIEW = null;
  if ($("#reset-confirm")) $("#reset-confirm").checked = false;
  loadStorage();
  refreshAssets();
  return res;
}

async function exportPreprocessAndReset() {
  if (INFLIGHT.maintenance) return { ok: false, message: "maintenance already running" };
  if (!RESET_FLOW) { toast("请先查看重置清单", true); return; }
  if (!$("#reset-confirm") || !$("#reset-confirm").checked) {
    toast("请先勾选确认", true);
    return;
  }
  const dest = fieldValue("reset-export-dest");
  if (!dest) { toast("请选择预处理产物导出目录", true); return; }
  INFLIGHT.maintenance = true;
  refreshActionState();
  let res;
  try {
    res = await call("export_preprocess_and_reset", {
      flow_id: RESET_FLOW, dest, reason: "user_export_preprocess_and_reset", confirmed: true,
    });
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
  if (!res || !res.ok) {
    if ($("#reset-msg")) $("#reset-msg").textContent = (res && res.message) || "导出并重置失败";
    toast((res && res.message) || "导出并重置失败", true);
    return res;
  }
  const exportInfo = res.export || {};
  const result = res.result || {};
  if ($("#reset-result")) {
    $("#reset-result").classList.remove("hidden");
    $("#reset-result").textContent = JSON.stringify({ export: exportInfo, reset: result }, null, 2);
  }
  if ($("#reset-msg")) {
    $("#reset-msg").textContent = `已导出预处理产物到 ${exportInfo.path || dest}；` +
      `随后重置删除 ${result.deleted_files || 0} 个文件（${fmtBytes(result.deleted_bytes)}）。`;
  }
  toast("预处理产物已导出，flow 已重置");
  RESET_FLOW = null; RESET_PREVIEW = null;
  if ($("#reset-confirm")) $("#reset-confirm").checked = false;
  loadStorage();
  refreshAssets();
  return res;
}

async function cleanupApplyOutputs() {
  if (INFLIGHT.maintenance) return { ok: false, message: "maintenance already running" };
  INFLIGHT.maintenance = true;
  refreshActionState();
  let res;
  try {
    res = await call("cleanup_apply_outputs", {});
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
  if (!res || !res.ok) { toast((res && res.message) || "清理失败", true); return res; }
  const deleted = (res.result && res.result.deleted) || [];
  const kept = (res.result && res.result.kept) || [];
  toast(`已清理 ${deleted.length} 个未完成应用输出，保留 ${kept.length} 个`);
  if ($("#cleanable")) {
    $("#cleanable").textContent = `清理结果：删除 ${deleted.length} 个半成品，保留 ${kept.length} 个已完成/已导出输出。`;
  }
  loadStorage();
  return res;
}

/* ---------------- startup recovery (reaper) ---------------- */
let recoveryShown = false;

function recoverySummary(res) {
  const rec = res.recovery || {};
  const reaped = res.reaped || {};
  const apply = res.apply || {};
  const recovered = res.recover || {};
  const bits = [];
  if ((reaped.interrupted || []).length) bits.push(`中断 flow ${reaped.interrupted.length} 个`);
  if ((reaped.killed || []).length) bits.push(`清理进程组 ${reaped.killed.length} 个`);
  if ((recovered.removed_tmp || []).length) bits.push(`删除 .tmp ${recovered.removed_tmp.length} 个`);
  if ((recovered.released_locks || []).length) bits.push(`释放锁 ${recovered.released_locks.length} 个`);
  if ((apply.deleted || []).length) bits.push(`删除应用半成品 ${apply.deleted.length} 个`);
  if ((apply.kept || []).length) bits.push(`保留已完成应用输出 ${apply.kept.length} 个`);
  if (!bits.length && (rec.interrupted || []).length) bits.push(`恢复中断 flow ${rec.interrupted.length} 个`);
  return bits.length ? bits.join("；") : "未发现需要恢复的任务。";
}

async function loadRecovery(force = false) {
  const res = await call("recovery_report");
  if (!res || !res.ok) {
    if (force) toast((res && res.message) || "无法读取恢复摘要", true);
    return res;
  }
  renderRecovery(res);
  if ((res.has_changes || force) && !recoveryShown) {
    recoveryShown = true;
    openModal("recovery");
  }
  return res;
}

function renderRecovery(res) {
  if ($("#recovery-summary")) $("#recovery-summary").textContent = recoverySummary(res);
  const box = $("#recovery-finalized");
  if (box) {
    box.innerHTML = "";
    for (const row of (res.finalized || [])) {
      const div = document.createElement("div");
      div.className = "list-row";
      div.innerHTML = `<div><b>${escapeHtml(row.flow_id)}</b>
        <span class="tag ${row.finalized_status === "done" ? "ok" : "warn"}">${escapeHtml(row.finalized_status || "interrupted")}</span>
        <div class="meta">删除 ${row.deleted_files ?? 0} 文件（${fmtBytes(row.deleted_bytes)}） ·
          保留已导出 ${Array.isArray(row.kept_exports) ? row.kept_exports.length : (row.kept_exports ?? 0)} ·
          ${escapeHtml(row.reason || "")}</div></div>`;
      box.appendChild(div);
    }
    for (const row of (res.interrupted || [])) {
      const div = document.createElement("div");
      div.className = "list-row";
      div.innerHTML = `<div><b>${escapeHtml(row.flow_id)}</b><span class="tag warn">interrupted</span>
        <div class="meta">${escapeHtml(row.reason || "中断未清理")} · 目录 ${escapeHtml(row.dir || "")}</div></div>`;
      box.appendChild(div);
    }
    if (!box.children.length) box.textContent = "没有 interrupted/finalized 记录。";
  }
  if ($("#recovery-detail")) {
    $("#recovery-detail").textContent = JSON.stringify({
      reaped: res.reaped || {}, apply: res.apply || {}, recover: res.recover || {},
      last_finalize: res.last_finalize || null,
    }, null, 2);
  }
}

async function dismissRecovery() {
  closeModal("recovery");
}

async function saveStorageLimit() {
  INFLIGHT.maintenance = true;
  refreshActionState();
  try {
    return await saveStorageLimitInner();
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
}

async function saveStorageLimitInner() {
  const raw = $("#storage-limit-input") ? $("#storage-limit-input").value : "";
  const parsed = parseStorageLimit(raw);
  if (!parsed.ok) {
    setMessage($("#storage-msg"), parsed.error, true);
    toast(parsed.error, true);
    return { ok: false, code: "F-001", message: parsed.error };
  }
  const res = await call("set_storage_limit", { storage_limit_gb: parsed.value });
  if (!res || !res.ok) {
    const maxGb = res && (res.max_limit_gb
      ?? (res.detail && res.detail.max_limit_gb)
      ?? res.recommended_limit_gb);
    const msg = `${(res && res.message) || "保存上限失败"}` +
      (maxGb != null ? `（最大上限 ${fmtGb(maxGb)} GB）` : "");
    setMessage($("#storage-msg"), msg, true);
    toast(msg, true);
    return res;
  }
  renderStorage(res);
  setMessage($("#storage-msg"), "存储上限已保存", false);
  if ($("#set-storage")) {
    $("#set-storage").value = res.config_limit_gb === null || res.config_limit_gb === undefined
      ? "" : res.config_limit_gb;
  }
  toast("存储上限已保存");
  return res;
}

function selectedStorageParts() {
  const nodes = $$(".storage-part");
  if (!nodes.length) return ["runs"];
  return nodes.filter((n) => n.checked).map((n) => n.value);
}

async function clearSelectedStorage() {
  if (INFLIGHT.maintenance) return { ok: false, message: "maintenance already running" };
  const parts = selectedStorageParts();
  if (!parts.length) { toast("请至少选择一个清理范围", true); return; }
  if (parts.includes("assets")) {
    const ok = window.confirm ? window.confirm("将删除数据根 assets/ 下的全部资产（已导出的副本不受影响）。继续？") : true;
    if (!ok) return;
  }
  INFLIGHT.maintenance = true;
  refreshActionState();
  let res;
  try {
    res = await call("clear_storage", { parts });
  } finally {
    INFLIGHT.maintenance = false;
    refreshActionState();
  }
  if (!res || !res.ok) { toast((res && res.message) || "清理失败", true); return; }
  if (res.usage) renderStorage(res.usage);
  const deleted = (res.result && res.result.deleted_bytes) || 0;
  toast(`已清理 ${fmtBytes(deleted)}`);
  if ($("#storage-msg")) {
    $("#storage-msg").textContent = `已清理 ${parts.join(", ")}：${fmtBytes(deleted)}（${(res.result && res.result.deleted_files) || 0} 个文件）`;
  }
  if (parts.includes("assets")) refreshAssets();
}

/* ---------------- topology / build ---------------- */
let pollTimer = null;

const AGENT_NAMES = ["supervisor", "coordinator", "analyst", "evidence", "method"];
const NODE_NAMES = [...AGENT_NAMES, "build", "result"];
const STATUS_LABEL = {
  idle: "空闲", working: "工作中", waiting: "等待", closed: "已关闭",
  done: "完成", failed: "失败",
};
const NODE_DISPLAY = {
  supervisor: "Supervisor", coordinator: "Coordinator", analyst: "Analyst",
  evidence: "Evidence Auditor", method: "Method Auditor", build: "Build", result: "Result",
};

function normalizeAgentDetails(job) {
  // Backend state carries per-node details (job.agent_details).  The fallback
  // only exists for old tests/cached payloads; production never aggregates
  // agents() into the visual nodes.
  if (job && job.agent_details && typeof job.agent_details === "object") {
    return job.agent_details;
  }
  const agents = (job && job.agents) || {};
  const details = {};
  for (const role of NODE_NAMES) {
    let state = agents[role] || "idle";
    if (state === "closed" && role !== "supervisor" && job && job.status === "done") {
      state = "done";
    }
    details[role] = { role, state, activity: "", round: job ? job.round || 0 : 0,
                      rounds_total: job ? job.rounds_total || 0 : 0, error: null };
  }
  const phase = job && job.phase;
  if (phase === "analysis" || phase === "build") {
    details.build.state = phase === "build" ? "working" : "waiting";
  }
  if (phase === "done") {
    for (const role of ["coordinator", "analyst", "evidence", "method", "build"]) {
      details[role].state = "done";
    }
    details.supervisor.state = "closed";
  }
  details.result = Object.assign(details.result || { role: "result" }, {
    state: !job ? "idle" : (job.status === "done" ? "done" : (job.status === "error" ? "failed" : "waiting")),
    asset: job ? job.asset : null,
    asset_name: job && job.asset ? String(job.asset).split(/[\\/]/).pop() : null,
    ba: job ? job.ba : null,
  });
  return details;
}

function setNodeState(node, detail) {
  if (!node) return;
  const state = (detail && detail.state) || "idle";
  node.classList.remove("idle", "working", "waiting", "closed", "done", "failed");
  node.classList.add(state);
  node.dataset.state = state;
  const badge = node.querySelector(".node-state");
  if (badge) badge.textContent = STATUS_LABEL[state] || state;
  return state;
}

function nodeActivityText(detail) {
  if (!detail) return "—";
  const parts = [];
  if (detail.activity) parts.push(String(detail.activity));
  const total = Number(detail.rounds_total) || 0;
  if (total > 0 && detail.state !== "idle") {
    const rnd = Math.min(Math.max(0, Number(detail.round) || 0) + 1, total);
    parts.push(`轮次 ${rnd}/${total}`);
  }
  if (detail.error) parts.push(String(detail.error));
  return parts.length ? parts.join(" · ") : "—";
}

function renderTopology(job) {
  const details = normalizeAgentDetails(job);
  const working = [];
  for (const name of AGENT_NAMES) {
    const node = document.querySelector(`.node[data-agent="${name}"]`);
    const detail = details[name] || { state: "idle" };
    const state = setNodeState(node, detail);
    const activity = node && node.querySelector(".node-activity");
    if (activity) activity.textContent = nodeActivityText(detail);
    if (state === "working") working.push(NODE_DISPLAY[name] || name);
  }
  const buildNode = document.querySelector('.node[data-node="build"]');
  const build = details.build || { state: "idle" };
  const buildState = setNodeState(buildNode, build);
  const buildActivity = buildNode && buildNode.querySelector(".node-activity");
  if (buildActivity) {
    buildActivity.textContent = build.state === "idle" && !build.activity
      ? "—" : nodeActivityText(build);
  }
  if (buildState === "working") working.push("Build");

  const result = details.result || {};
  const resultNode = document.querySelector('.node[data-node="result"]');
  setNodeState(resultNode, result);
  const resultAsset = resultNode && resultNode.querySelector(".node-result-asset");
  if (resultAsset) {
    resultAsset.textContent = result.asset_name || (result.state === "waiting" ? "等待构建结果" : "—");
  }
  const resultBa = resultNode && resultNode.querySelector(".node-result-ba");
  if (resultBa) {
    resultBa.textContent = result.ba === null || result.ba === undefined
      ? "BA —" : `BA ${fmt(result.ba)}`;
  }

  let activeText = "空闲";
  if (working.length) activeText = `${working.join(" + ")} 工作中`;
  else if (job && job.status === "done") activeText = "已完成";
  else if (job && job.status === "error") activeText = "失败";
  else if (job && job.status === "interrupted") activeText = "已中断";
  else if (job && job.phase === "awaiting_approval") activeText = "等待用户批准";
  const activeBox = $("#topo-active");
  if (activeBox) activeBox.textContent = activeText;

  const votes = (job && job.votes) || {};
  const parts = Object.entries(votes).map(([k, v]) => `${k}: ${v}`);
  const voteBox = $("#topo-votes");
  if (voteBox) voteBox.textContent = parts.length ? `投票：${parts.join(" · ")}` : "投票：—";
}

function jobActive(job) {
  return !!job && (job.status === "running" || !!job.pending_approval);
}

function beforeUnloadHandler(event) {
  if (!jobActive(LAST_JOB)) return undefined;
  const message = "任务正在运行。离开会取消任务并按 R96 清理未导出产物（已导出文件保留）。";
  if (event) {
    event.preventDefault();
    event.returnValue = message;
  }
  return message;
}

function renderBuildResult(job) {
  const result = $("#build-result");
  if (!result) return;
  const asset = job && job.asset ? String(job.asset) : "";
  const name = asset ? asset.split(/[\\/]/).pop() : "—";
  const flow = job && job.flow_id ? String(job.flow_id) : "";
  result.classList.remove("hidden");
  result.innerHTML = `<strong>构建完成</strong>
    <div class="result-asset">
      <span class="muted">资产</span><b>${escapeHtml(name)}</b>
      <span class="muted">BA</span><b>${fmt(job && job.ba)}</b>
      <span class="muted">flow</span><b>${escapeHtml(flow || "—")}</b>
    </div>
    <div class="result-actions">
      <button type="button" class="ghost small" id="btn-result-view-asset">查看资产</button>
      <button type="button" class="ghost small" id="btn-result-export-asset">导出资产</button>
      <button type="button" class="ghost small danger" id="btn-result-reset-flow">重置本次 flow…</button>
    </div>`;
  const view = $("#btn-result-view-asset");
  if (view) view.onclick = () => asset ? openAssetDetail(asset) : toast("本结果没有资产路径", true);
  const exp = $("#btn-result-export-asset");
  if (exp) exp.onclick = () => asset ? openAssetExport(asset) : toast("本结果没有资产路径", true);
  const reset = $("#btn-result-reset-flow");
  if (reset) reset.onclick = () => flow ? openResetPreview(flow) : toast("本结果没有 flow_id", true);
  RESULT_ACTIONS.length = 0;
  for (const btn of [view, exp, reset]) if (btn) RESULT_ACTIONS.push({ el: btn });
  refreshActionState();
}

const RESULT_ACTIONS = [];

function stampLogLine(line) {
  const now = new Date();
  const time = now.toLocaleTimeString("zh-CN", { hour12: false });
  const elapsed = LOG_STARTED_AT
    ? `+${((now.getTime() - LOG_STARTED_AT) / 1000).toFixed(1)}s` : "";
  return `[${time}${elapsed ? " " + elapsed : ""}] ${line}`;
}

function appendBuildLog(job) {
  if (!job) return;
  const line = [job.phase || "", job.message || ""].filter(Boolean).join(" · ");
  if (!line || LOG_LAST_RAW === line) return;
  LOG_LAST_RAW = line;
  if (!LOG_STARTED_AT) LOG_STARTED_AT = Date.now();
  LOG_LINES.push(stampLogLine(line));
  if (LOG_LINES.length > 200) LOG_LINES.shift();
  if ($("#build-log")) $("#build-log").textContent = LOG_LINES.join("\n");
}

function renderState(job) {
  LAST_JOB = job || null;
  STATE_FAILURES = 0;
  // A successful state read is authoritative: drop the optimistic build flag.
  INFLIGHT.build = false;
  renderTopology(job);
  const box = $("#build-progress");
  if (box && job && job.status !== "idle") {
    box.classList.remove("hidden");
    appendBuildLog(job);
  }
  if (job && job.status !== "idle") {
    const total = job.rounds_total || 0;
    const round = job.round || 0;
    const remaining = job.rounds_remaining || 0;
    if ($("#phase-label")) {
      $("#phase-label").textContent = {
        supervisor: "监督者提案中",
        awaiting_approval: "等待批准",
        analysis: "分析阶段",
        build: "构建中",
        interrupted: "已中断",
        done: "已完成",
        error: "失败",
      }[job.phase] || job.phase;
    }
    if ($("#round-label")) {
      if (total <= 1) {
        $("#round-label").textContent = "未开启自动优化";
      } else {
        const done = Math.max(0, Math.min(round, total - 1));
        $("#round-label").textContent = `优化轮次：已完成 ${done} / ${total - 1}，剩余 ${remaining}`;
      }
    }
    if ($("#bar-fill")) $("#bar-fill").style.width = total ? `${Math.round(((round + 1) / total) * 100)}%` : "0%";
    if ($("#progress-message")) $("#progress-message").textContent = job.message || "";
    if ($("#build-metrics")) {
      $("#build-metrics").innerHTML = job.ba != null
        ? `<div class="metric"><span class="muted">BA</span><b>${fmt(job.ba)}</b></div>`
        : "";
    }
  }
  renderApproval(job);
  if (job && job.status === "done") {
    renderBuildResult(job);
    toast("构建完成");
    refreshAssets();
    loadStorage();
  }
  if (job && job.status === "error") {
    const result = $("#build-result");
    if (result) {
      result.classList.remove("hidden");
      result.innerHTML = `<strong>构建失败</strong><p class="muted">${escapeHtml(job.error || "")}</p>`;
    }
    toast(job.error || "构建失败", true);
  }
  if (job && job.status === "interrupted") {
    const result = $("#build-result");
    if (result) {
      result.classList.remove("hidden");
      result.innerHTML = `<strong>任务已中断（interrupted）</strong>
        <p class="muted">flow ${escapeHtml(String(job.flow_id || "—"))} · ${escapeHtml(job.message || "interrupted")}</p>
        <div class="card-sub"><strong>清理摘要</strong><div id="interrupted-cleanup">${cleanupSummaryHtml(job.cleanup)}</div></div>`;
    }
    toast("任务已中断，清理摘要见结果卡", true);
    loadStorage();
    loadRecovery(false);
  }
  refreshActionState();
}

let approvalDecided = false;
let approvalWasOpen = false;

function renderApproval(job) {
  const modal = $("#modal-approval");
  if (!modal) return;
  if (job && job.pending_approval) {
    const p = job.pending_approval.proposal || {};
    if (modal.classList.contains("hidden") && !approvalDecided) {
      if ($("#approval-task-card")) $("#approval-task-card").textContent = JSON.stringify(p.task_card || {}, null, 2);
      if ($("#approval-preprocessing")) $("#approval-preprocessing").textContent = JSON.stringify(p.preprocessing || {}, null, 2);
      if ($("#approval-json")) { $("#approval-json").textContent = ""; $("#approval-json").classList.add("hidden"); }
      if ($("#approval-question")) $("#approval-question").value = "";
      if ($("#approval-message")) $("#approval-message").textContent = "后端 job 正在阻塞等待；批准/拒绝（可填问题）/放弃后继续。";
      modal.classList.remove("hidden");
      modal.style.display = "flex";
      approvalWasOpen = true;
      syncModalChrome();
      refreshActionState();
    }
  } else {
    approvalDecided = false;
    const wasOpen = !modal.classList.contains("hidden");
    if (wasOpen) {
      modal.classList.add("hidden");
      modal.style.display = "none";
      syncModalChrome();
    }
    if (approvalWasOpen && wasOpen) {
      // D5: the pending gate vanished without a local decision -> 900s timeout.
      toast("审批超时，任务已按放弃处理（F-092）", true);
    }
    approvalWasOpen = false;
  }
}

function approvalDecisionPayload(approved, opts) {
  const options = opts || {};
  const questionEl = $("#approval-question");
  const question = options.question !== undefined ? options.question
    : (questionEl ? String(questionEl.value || "").trim() : "");
  return { approved: !!approved && !options.abandon, abandon: !!options.abandon,
           question: question || null };
}

async function decideApproval(approved, opts) {
  if (INFLIGHT.approval) return { ok: false, message: "already submitting" };
  const payload = approvalDecisionPayload(approved, opts);
  if (payload.abandon && !window.confirm("放弃任务？后端会按 F-092 终止本次 flow。")) {
    return { ok: false, code: "F-092", message: "cancelled" };
  }
  INFLIGHT.approval = true;
  refreshActionState();
  let res;
  try {
    res = await call("decide_approval", payload);
  } finally {
    INFLIGHT.approval = false;
  }
  if (!res || !res.ok) {
    toast((res && res.message) || "提交失败", true);
    refreshActionState();
    return res;
  }
  approvalDecided = true;
  approvalWasOpen = false;
  closeModal("approval");
  toast(payload.abandon ? "已放弃任务（F-092）"
        : payload.approved ? "已批准"
        : "已拒绝，Supervisor 将用新会话重新检查");
  poll();
  return res;
}

async function poll() {
  try {
    const job = await call("state");
    renderState(job);
    if (job && job.status === "running") {
      pollTimer = setTimeout(poll, 1000);
    } else {
      pollTimer = null;
    }
  } catch (err) {
    STATE_FAILURES += 1;
    refreshActionState();
    // Never give up: a recovered backend returns to the previous mode.
    pollTimer = setTimeout(poll, 2000);
  }
}

function updateSplitForm() {
  const mode = $("#split-mode") ? $("#split-mode").value : "manual";
  const inputType = $("#build-input-type") ? $("#build-input-type").value : "raw";
  const manual = mode === "manual";
  const kfold = mode === "kfold";
  const toggle = (sel, show) => { const el = $(sel); if (el) el.classList.toggle("hidden", !show); };
  toggle("#train-path-row", manual);
  toggle("#val-path-row", manual);
  toggle("#data-path-row", !manual);
  toggle("#split-k-row", kfold);
  toggle("#split-seed-row", kfold);
  const hint = $("#split-hint");
  if (hint) {
    hint.textContent = manual
      ? "manual：分别选择 train 与 val 两个路径（受试者不重叠、类别一致）"
      : (kfold
        ? "kfold：一个数据根 + 折数 k + seed；按受试者分组，OOF 指标"
        : "LOSO：一个数据根；留一受试者交叉验证，OOF 指标（无 val 路径）");
  }
  if ($("#build-input-hint")) {
    $("#build-input-hint").textContent = inputType === "preprocessed"
      ? "预处理产物（三件套）直接冷构建：manual 选两个产物目录，kfold/LOSO 选一个；标签列来自 manifest 或标签表。"
      : "原始输入会在读取后交给 Supervisor 决定预处理；可用标签表补充 unit_id→label。";
  }
  refreshActionState();
  return mode;
}

function profilePayload() {
  const profile = {};
  const dataset = fieldValue("profile-dataset");
  const taskFamily = fieldValue("profile-task-family");
  const unit = $("#profile-unit") ? $("#profile-unit").value : "auto";
  const array = $("#profile-array") ? $("#profile-array").value : "passthrough";
  const notes = fieldValue("profile-notes");
  if (dataset) profile.dataset = dataset;
  if (taskFamily) profile.task_family = taskFamily;
  if (unit && unit !== "auto") profile.unit = unit;
  if (array) profile.array = array;
  if (notes) profile.notes = notes;
  profile.label_source = fieldValue("build-labels") ? "user_table" : "in_data";
  return profile;
}

function unitMappingPayload() {
  const profile = profilePayload();
  const mapping = {};
  if (profile.unit) mapping.unit = profile.unit;
  if (profile.array) mapping.array = profile.array;
  return Object.keys(mapping).length ? mapping : null;
}

function currentBuildPath() {
  const mode = $("#split-mode") ? $("#split-mode").value : "manual";
  if (mode === "manual") return fieldValue("train-path") || fieldValue("val-path");
  return fieldValue("data-path");
}

function buildRequest() {
  const mode = updateSplitForm();
  const inputType = $("#build-input-type") ? $("#build-input-type").value : "raw";
  const req = {
    split_mode: mode,
    input_type: inputType,
    name: fieldValue("asset-name"),
    auto_rounds: Number($("#auto-rounds") ? $("#auto-rounds").value : 0),
    improvement: Number($("#improvement") ? $("#improvement").value : 0.01) || 0.01,
    labels: fieldValue("build-labels") || null,
    profile: profilePayload(),
    unit_mapping: unitMappingPayload(),
  };
  if (inputType === "preprocessed") req.keep_preprocess = true;
  if (mode === "manual") {
    req.train = fieldValue("train-path");
    req.val = fieldValue("val-path");
  } else {
    req.data = fieldValue("data-path");
    if (mode === "kfold") {
      req.k = Number(fieldValue("split-k"));
      req.seed = Number(fieldValue("split-seed") || 0);
    } else {
      req.seed = Number(fieldValue("split-seed") || 0);
    }
  }
  return req;
}

function validateBuildRequest(req) {
  const state = buildFormState();
  if (state.ok) return null;
  return state.reason || "表单未完成";
}

async function startBuild() {
  if (INFLIGHT.build) return { ok: false, message: "build already starting" };
  const req = buildRequest();
  const problem = validateBuildRequest(req);
  if (problem) {
    toast(problem, true);
    return { ok: false, code: "F-001", message: problem };
  }
  const box = $("#build-result");
  if (box) box.classList.add("hidden");
  LOG_LINES = [];
  LOG_LAST_RAW = "";
  LOG_STARTED_AT = Date.now();
  if ($("#build-log")) $("#build-log").textContent = "";
  INFLIGHT.build = true;
  refreshActionState();
  const method = req.input_type === "preprocessed" ? "build_preprocessed" : "build";
  const payload = Object.assign({}, req);
  if (method === "build_preprocessed") {
    if (req.split_mode === "manual") { payload.train = req.train; payload.val = req.val; }
    else { payload.train = req.data; }
    delete payload.data;
  }
  const res = await call(method, payload);
  if (!res || !res.ok) {
    INFLIGHT.build = false;
    refreshActionState();
    toast((res && res.message) || "启动失败", true);
    if (res && res.code === "F-001" && /API Key/.test(String(res.message || ""))) {
      openModal("settings");
    }
    return res;
  }
  if (pollTimer) clearTimeout(pollTimer);
  poll();
  return res;
}

function inspectChannelText(res) {
  const counts = (res && (res.channel_counts || (res.alignment || {}).raw_counts)) || null;
  const common = ((res && res.channels) || []).length;
  if (!counts) return String(common);
  const parts = Object.entries(counts).map(([n, c]) => `${n}×${c}`);
  return `${common}（原始 ${parts.join(" / ")}）`;
}

function inspectWarningsHtml(res) {
  const warnings = (res && res.warnings) || [];
  if (!warnings.length) return "";
  return `<div class="warn small-hint">${warnings.map((w) => escapeHtml(w)).join("<br>")}</div>`;
}

async function inspectBuildData() {
  const path = currentBuildPath();
  const box = $("#build-inspect-summary");
  if (!path) { toast("请先填写数据路径", true); return { ok: false }; }
  const res = await call("inspect", { path });
  if (!res || !res.ok) {
    if (box) box.textContent = `检查失败：${(res && res.code) || ""} ${(res && res.message) || ""}`;
    toast((res && res.message) || "检查失败", true);
    return res;
  }
  INSPECT_SUMMARY = res;
  const imp = res.import || {};
  if (box) {
    box.innerHTML = `<div><b>${escapeHtml(res.format || "unknown")}</b> · 单元 ${res.units} · 受试者 ${res.subjects}` +
      ` · 类别 ${escapeHtml((res.classes || []).join(" / ") || "—")} · 通道 ${escapeHtml(inspectChannelText(res))}` +
      ` · sfreq ${res.sfreq == null ? "—" : res.sfreq}</div>` +
      `<div class="meta">样例单元：${escapeHtml((res.sample_units || []).join(", ") || "—")} · ` +
      `imports 指针：${imp.error ? "未登记（" + escapeHtml(String(imp.error)) + "）" : "已登记，source 不复制"}</div>` +
      inspectWarningsHtml(res);
  }
  toast("数据检查完成");
  return res;
}

async function cancelBuild() {
  const ok = window.confirm
    ? window.confirm("取消正在运行的任务？\n按 interrupted 语义清理未导出产物，已导出的文件会保留。")
    : true;
  if (!ok) return { ok: false, code: "F-092", message: "cancelled by user" };
  const res = await call("cancel_build", {});
  INFLIGHT.build = false;
  if (!res || !res.ok) {
    toast((res && res.message) || "取消失败", true);
    refreshActionState();
    return res;
  }
  toast("任务已取消（interrupted），清理摘要见结果卡");
  poll();
  return res;
}

/* ---------------- apply / preprocess ---------------- */
function applyRequest() {
  const op = $("#apply-op") ? $("#apply-op").value : "analysis";
  const req = {
    asset: $("#apply-asset") ? $("#apply-asset").value : "",
    mode: $("#apply-mode") ? $("#apply-mode").value : "batch",
    input: $("#apply-input").value.trim(),
    out: $("#apply-out") ? $("#apply-out").value.trim() || null : null,
    unit_id: $("#apply-unit") ? $("#apply-unit").value.trim() || null : null,
    window_index: $("#apply-window") ? $("#apply-window").value : null,
  };
  if (op === "preprocess") {
    req.export_dir = $("#apply-export-dir") ? $("#apply-export-dir").value.trim() || null : null;
  } else {
    req.labels_path = $("#apply-labels") ? $("#apply-labels").value.trim() || null : null;
  }
  req.operation = op;
  return req;
}

function renderApplyResult(res, op) {
  const box = $("#apply-result");
  if (!box) return;
  box.classList.remove("hidden");
  if (!res || !res.ok) {
    const detail = (res && res.detail) || {};
    box.innerHTML = `<strong>${op === "preprocess" ? "仅预处理失败" : "应用失败"}</strong>
      <p class="muted">${escapeHtml((res && res.code) || "")} ${escapeHtml((res && res.message) || "")}</p>`
      + (detail.report ? `<p class="muted">报告：${escapeHtml(detail.report)}</p>` : "");
    if (!(res && res.code === "F-323")) {
      toast(op === "preprocess" ? "仅预处理失败" : "应用失败", true);
    }
    return;
  }
  const r = res.report || {};
  if (op === "preprocess") {
    box.innerHTML = `<strong>仅预处理完成</strong>
      <div class="metrics">
        <div class="metric"><span class="muted">状态</span><b>${escapeHtml(r.status || "")}</b></div>
        <div class="metric"><span class="muted">单元</span><b>${r.n_ok ?? r.n_units ?? 0}</b></div>
        <div class="metric"><span class="muted">窗口</span><b>${r.n_windows ?? 0}</b></div>
        <div class="metric"><span class="muted">失败</span><b>${r.n_errors ?? 0}</b></div>
      </div>
      <p class="muted">输出：${escapeHtml(res.out || r.out_dir || "")}</p>`
      + (r.export ? `<p class="muted">已导出副本：${escapeHtml(r.export.path)}</p>` : "")
      + (r.errors && r.errors.length
        ? `<p class="muted">失败单元：${escapeHtml(r.errors.map((e) => e.unit_id).join(", "))}</p>` : "");
    toast("仅预处理完成");
    loadStorage();
    return;
  }
  let ext = "";
  if (r.external_evaluation && r.external_evaluation.enabled) {
    const e = r.external_evaluation;
    const m = e.metrics || {};
    ext = `<h3>参考评估</h3><div class="metrics">
      <div class="metric"><span class="muted">匹配单元</span><b>${e.n_matched}</b></div>
      <div class="metric"><span class="muted">未匹配</span><b>${e.n_unmatched}</b></div>
      <div class="metric"><span class="muted">未知类别</span><b>${e.n_unknown_class}</b></div>
      ${m.balanced_accuracy != null ? `<div class="metric"><span class="muted">BA</span><b>${fmt(m.balanced_accuracy)}</b></div>` : ""}
      ${m.kappa != null ? `<div class="metric"><span class="muted">kappa</span><b>${fmt(m.kappa)}</b></div>` : ""}
      ${m.roc_auc != null || m.auc != null ? `<div class="metric"><span class="muted">AUC</span><b>${fmt(m.roc_auc ?? m.auc)}</b></div>` : ""}
      ${m.ci_method ? `<div class="metric"><span class="muted">CI</span><b>${escapeHtml(String(m.ci_method))}</b></div>` : ""}
    </div>`;
  }
  const units = Array.isArray(r.units) ? r.units : [];
  const shown = units.slice(0, 200);
  const unitTable = shown.length
    ? `<h3>逐文件判断</h3><div class="table-wrap"><table class="table">
        <thead><tr><th>文件</th><th>受试者</th><th>窗口</th><th>判断</th><th>置信度</th><th>参考标签</th></tr></thead>
        <tbody>${shown.map((u) => `<tr>
          <td>${escapeHtml(String(u.unit_id || ""))}</td>
          <td>${escapeHtml(String(u.subject || ""))}</td>
          <td>${u.n_windows ?? ""}</td>
          <td>${escapeHtml(String(u.predicted || u.predicted_code || ""))}</td>
          <td>${u.confidence == null ? "—" : fmt(u.confidence)}</td>
          <td>${escapeHtml(String(u.reference_label || "—"))}</td>
        </tr>`).join("")}</tbody></table></div>`
      + (units.length > shown.length
        ? `<p class="muted">仅显示前 ${shown.length} 个；完整结果见 unit_predictions.csv。</p>` : "")
    : "";
  box.innerHTML = `<strong>应用完成</strong>
    <div class="metrics">
      <div class="metric"><span class="muted">状态</span><b>${escapeHtml(r.status || "")}</b></div>
      <div class="metric"><span class="muted">单元</span><b>${r.n_units ?? 0}</b></div>
      <div class="metric"><span class="muted">窗口</span><b>${r.n_windows ?? 0}</b></div>
      <div class="metric"><span class="muted">模式</span><b>${escapeHtml(r.mode || "")}</b></div>
    </div>
    <p class="muted">输出：${escapeHtml(res.out || "")}</p>`
    + (r.label_names && Object.keys(r.label_names).length
      ? `<p class="muted">标签映射：${escapeHtml(labelsText(r.label_names))}</p>` : "") + ext
    + unitTable
    + (r.errors && r.errors.length
      ? `<p class="muted">失败单元：${escapeHtml(r.errors.map((e) => e.unit_id).join(", "))}</p>` : "");
  toast("应用完成");
  loadStorage();
}

let APPLY_PROGRESS_TIMER = null;
let APPLY_PROGRESS_MAX = 0;

function applyProgressPlan(total, done) {
  total = Number(total || 0);
  done = Number(done || 0);
  let pct = total ? (done * 100.0 / total) : 0;
  let duration = 140;
  let easing = "ease-out";
  if (total > 0 && total <= 50) {
    duration = 520;
    easing = "cubic-bezier(.15,.85,.15,1)";
  } else if (total > 50 && total <= 200) {
    duration = 140;
    easing = "ease-out";
  } else if (total > 200) {
    pct = Math.floor(pct * 2) / 2;  // 0.5% steps
    duration = 80;
    easing = "linear";
  }
  return { pct, duration, easing };
}

function renderApplyProgress(p) {
  const box = $("#apply-progress");
  if (!box) return;
  if (!p || !p.active) return;
  box.classList.remove("hidden");
  const total = Number(p.total || 0);
  const done = Number(p.done || 0);
  let plan = applyProgressPlan(total, done);
  let pct = plan.pct;
  const duration = plan.duration;
  const easing = plan.easing;
  pct = Math.max(APPLY_PROGRESS_MAX, Math.min(100, pct));
  APPLY_PROGRESS_MAX = pct;
  const fill = $("#apply-progress-fill");
  if (fill) {
    fill.style.transition = `width ${duration}ms ${easing}`;
    fill.style.width = `${pct}%`;
  }
  if ($("#apply-progress-label")) {
    $("#apply-progress-label").textContent = total
      ? `${done} / ${total}（${pct.toFixed(pct % 1 ? 1 : 0)}%）`
      : "准备中";
  }
  if ($("#apply-progress-message")) {
    $("#apply-progress-message").textContent = p.unit_id
      ? `正在处理：${p.unit_id}` : (total ? "处理中…" : "读取输入…");
  }
}

function startApplyProgress() {
  APPLY_PROGRESS_MAX = 0;
  const box = $("#apply-progress");
  if (box) box.classList.remove("hidden");
  const fill = $("#apply-progress-fill");
  if (fill) { fill.style.transition = "none"; fill.style.width = "0%"; }
  if ($("#apply-progress-label")) $("#apply-progress-label").textContent = "准备中";
  if ($("#apply-progress-message")) $("#apply-progress-message").textContent = "读取输入…";
  if (APPLY_PROGRESS_TIMER) clearInterval(APPLY_PROGRESS_TIMER);
  APPLY_PROGRESS_TIMER = setInterval(async () => {
    try {
      const st = await call("state");
      if (st && st.apply_progress) renderApplyProgress(st.apply_progress);
    } catch (_err) { /* keep last */ }
  }, 150);
}

function stopApplyProgress() {
  if (APPLY_PROGRESS_TIMER) { clearInterval(APPLY_PROGRESS_TIMER); APPLY_PROGRESS_TIMER = null; }
  const fill = $("#apply-progress-fill");
  if (fill) {
    fill.style.transition = "width 400ms cubic-bezier(.15,.85,.15,1)";
    fill.style.width = "100%";
  }
  if ($("#apply-progress-label")) $("#apply-progress-label").textContent = "100%";
  if ($("#apply-progress-message")) $("#apply-progress-message").textContent = "完成";
  setTimeout(() => {
    const box = $("#apply-progress");
    if (box) box.classList.add("hidden");
  }, 900);
}

async function runApply() {
  if (INFLIGHT.apply) return { ok: false, message: "apply already running" };
  const req = applyRequest();
  const form = applyFormState();
  if (!form.ok) {
    toast(form.reason || "请选择资产并填写输入路径", true);
    return { ok: false, message: form.reason || "missing fields" };
  }
  const op = req.operation;
  const method = op === "preprocess" ? "only_preprocess" : "apply";
  const tracked = op !== "preprocess";
  INFLIGHT.apply = true;
  refreshActionState();
  if (tracked) startApplyProgress();
  let res;
  try {
    res = await call(method, req);
  } finally {
    INFLIGHT.apply = false;
    refreshActionState();
    if (tracked) stopApplyProgress();
  }
  renderApplyResult(res, op);
  return res;
}

async function inspectWindows() {
  const req = {
    asset: $("#apply-asset") ? $("#apply-asset").value : "",
    input: $("#apply-input") ? $("#apply-input").value.trim() : "",
    unit_id: $("#apply-unit") ? $("#apply-unit").value.trim() || null : null,
  };
  if (!req.asset || !req.input) { toast("请先选择资产并填写输入路径", true); return; }
  const res = await call("inspect_windows", req);
  const box = $("#apply-result");
  if (!res || !res.ok) {
    if (box) {
      box.classList.remove("hidden");
      box.innerHTML = `<strong>检查失败</strong><p class="muted">${escapeHtml((res && res.code) || "")} ${escapeHtml((res && res.message) || "")}</p>`;
    }
    toast("检查失败", true);
    return;
  }
  const rows = (res.result && res.result.units) || [];
  if (box) {
    box.classList.remove("hidden");
    box.innerHTML = `<strong>窗口检查</strong><p class="muted">共 ${rows.length} 个单元；单段模式请填窗口序号（0 起）。</p>
      <pre class="code-block">${escapeHtml(rows.slice(0, 200).map((u) => `${u.unit_id}${u.subject ? " / " + u.subject : ""}: ${u.n_windows} 窗`).join("\n"))}</pre>`;
  }
}

/* ---------------- import data wizard (R59/R60) ---------------- */
const WIZARD = { step: 1, scan: null, srcImport: null, bundle: null,
                 validation: null };

const WIZARD_STEP_NAMES = ["选择数据源", "标签来源", "生成并校验三件套", "构建资产"];

function wizardReset() {
  WIZARD.step = 1;
  WIZARD.scan = null;
  WIZARD.srcImport = null;
  for (const id of ["import-data-src", "import-labels", "import-task-brief",
                    "import-req-bandpass", "import-req-notch", "import-req-resample",
                    "import-req-window-max", "import-req-channels", "import-req-forbidden",
                    "import-req-preferences", "import-asset-name", "import-agent-val-src",
                    "import-k", "import-seed"]) {
    const el = $(`#${id}`);
    if (el) el.value = "";
  }
  if ($("#import-agent-rounds")) $("#import-agent-rounds").value = "4";
  if ($("#import-has-labels")) $("#import-has-labels").checked = false;
  if ($("#import-keep")) $("#import-keep").checked = true;
  if ($("#import-scan-summary")) $("#import-scan-summary").textContent = "选择数据源后点“检查数据”。";
  if ($("#import-wizard-msg")) $("#import-wizard-msg").textContent = "";
  if ($("#import-wizard-result")) { $("#import-wizard-result").textContent = ""; $("#import-wizard-result").classList.add("hidden"); }
}

function openImportWizard() {
  wizardReset();
  renderWizard();
  openModal("import-wizard");
  return true;
}

function renderWizard() {
  for (let i = 1; i <= 4; i++) {
    const el = $(`#import-step-${i}`);
    if (el) el.classList.toggle("hidden", WIZARD.step !== i);
  }
  if ($("#wizard-step-label")) {
    $("#wizard-step-label").textContent =
      `第 ${WIZARD.step} 步 / 4：${WIZARD_STEP_NAMES[WIZARD.step - 1]}`;
  }
  const mode = $("#import-split-mode") ? $("#import-split-mode").value : "manual";
  const manual = mode === "manual";
  const toggle = (sel, show) => { const el = $(sel); if (el) el.classList.toggle("hidden", !show); };
  toggle("#import-agent-val-row", manual);
  toggle("#import-agent-rounds-row", true);
  toggle("#import-k-row", mode === "kfold");
  toggle("#import-seed-row", !manual);
  refreshActionState();
}

function wizardLabelsState() {
  const labels = fieldValue("import-labels");
  const hasLabels = checkboxValue("import-has-labels", false);
  const errors = [];
  if (!labels && !hasLabels) errors.push("请选择标签表或勾选“数据已含标签”");
  if (labels && !/\.(csv|tsv|tab)$/i.test(labels)) errors.push("标签表需为 CSV/TSV");
  return { ok: errors.length === 0, errors, reason: errors[0] || "", labels, hasLabels };
}

function wizardRequirementsState() {
  const errors = [];
  if (!fieldValue("import-task-brief")) errors.push("请填写任务目标（交给 Supervisor）");
  const bp = fieldValue("import-req-bandpass");
  if (bp) {
    const parts = bp.replace(/[–~,]/g, "-").split("-").map((x) => x.trim()).filter(Boolean);
    if (parts.length !== 2 || parts.some((x) => !Number.isFinite(Number(x)))) {
      errors.push("带通硬约束需为 low-high（例如 0.1-40）");
    }
  }
  for (const id of ["import-req-notch", "import-req-resample", "import-req-window-max"]) {
    const v = fieldValue(id);
    if (v !== "" && (!Number.isFinite(Number(v)) || Number(v) <= 0)) {
      errors.push(`${id.replace("import-req-", "")} 必须是正数`);
    }
  }
  return { ok: errors.length === 0, errors, reason: errors[0] || "" };
}

function wizardRequirementsPayload() {
  const hard = {};
  const bp = fieldValue("import-req-bandpass");
  if (bp) {
    const parts = bp.replace(/[–~,]/g, "-").split("-").map((x) => x.trim()).filter(Boolean);
    if (parts.length === 2) hard.bandpass_hz = [Number(parts[0]), Number(parts[1])];
  }
  for (const [id, key] of [["import-req-notch", "notch_hz"],
                           ["import-req-resample", "resample_hz"],
                           ["import-req-window-max", "window_s_max"]]) {
    const v = fieldValue(id);
    if (v !== "") hard[key] = Number(v);
  }
  const channels = fieldValue("import-req-channels").split(/[,;\s]+/).filter(Boolean);
  if (channels.length) hard.required_channels = channels;
  const forbidden = fieldValue("import-req-forbidden").split(/[,;\s]+/).filter(Boolean);
  if (forbidden.length) hard.forbidden = forbidden;
  return {
    task_brief: fieldValue("import-task-brief"),
    requirements: {
      preprocessing: {
        policy: "constrained",
        hard,
        preferences: { notes: fieldValue("import-req-preferences") || "" },
      },
    },
  };
}

function wizardStepState() {
  const idle = CURRENT_MODE === "idle";
  const errors = [];
  if (WIZARD.step === 1) {
    if (!fieldValue("import-data-src")) errors.push("请选择数据源路径");
    if (!WIZARD.scan) errors.push("请先“检查数据”并成功");
  } else if (WIZARD.step === 2) {
    errors.push(...wizardLabelsState().errors);
  } else if (WIZARD.step === 3) {
    errors.push(...wizardRequirementsState().errors);
  }
  return { ok: idle && errors.length === 0, formOk: errors.length === 0,
           idle, errors, reason: errors[0] || "" };
}

function wizardBuildState() {
  const idle = CURRENT_MODE === "idle";
  const errors = [];
  const mode = $("#import-split-mode") ? $("#import-split-mode").value : "manual";
  if (WIZARD.step !== 4) errors.push("请先完成前三步");
  if (!fieldValue("import-asset-name")) errors.push("请填写资产名称");
  if (!hasApiKey()) errors.push("Agent 全流程需要 API Key（设置页填写）");
  if (mode === "manual" && !fieldValue("import-agent-val-src")) {
    errors.push("Agent manual 需要验证集原始数据路径");
  }
  if (mode === "kfold") {
    const k = Number(fieldValue("import-k"));
    if (!Number.isInteger(k) || k < 2) errors.push("kfold 的 k 必须是 ≥ 2 的整数");
  }
  return { ok: idle && errors.length === 0, formOk: errors.length === 0,
           idle, errors, reason: errors[0] || "", mode };
}

function refreshWizardActions() {
  const step = wizardStepState();
  const build = wizardBuildState();
  const idle = CURRENT_MODE === "idle";
  setAction($("#btn-import-scan"),
            idle && !!fieldValue("import-data-src"),
            idle ? "请先选择数据源路径" : "任务/操作进行中");
  setAction($("#btn-import-next"),
            step.ok && WIZARD.step < 4,
            WIZARD.step >= 4 ? "已在最后一步" : (step.reason || "任务/操作进行中"));
  setAction($("#btn-import-back"), idle && WIZARD.step > 1,
            WIZARD.step <= 1 ? "已在第一步" : "任务/操作进行中");
  setAction($("#btn-import-build"), build.ok, build.reason || "任务/操作进行中");
  if ($("#import-step-1-hint")) {
    const base = "检查数据只需要数据源路径；标签、需求和资产名可在后续步骤填写。";
    setMessage($("#import-step-1-hint"),
               WIZARD.step === 1 ? (step.reason ? `${step.reason}；${base}` : base) : "",
               false);
  }
  if ($("#import-step-2-hint")) {
    const ls = wizardLabelsState();
    setMessage($("#import-step-2-hint"),
               WIZARD.step === 2 && !ls.ok ? ls.reason : "标签来源必须由你指定：标签表或“数据已含标签”。",
               WIZARD.step === 2 && !ls.ok);
  }
  if ($("#import-step-3-hint")) {
    const req = wizardRequirementsState();
    setMessage($("#import-step-3-hint"),
               WIZARD.step === 3 && !req.ok
                 ? req.reason
                 : "结构化硬约束优先于自由文本；本步只收集需求，不执行预处理。",
               WIZARD.step === 3 && !req.ok);
  }
  if ($("#import-step-4-hint")) {
    const base4 = "Agent 全流程：Supervisor 读取数据事实 + 第 3 步需求，提出预处理方案并执行；随后 Analyst/审计/Build。";
    setMessage($("#import-step-4-hint"),
               WIZARD.step !== 4 ? ""
                 : (!build.formOk ? build.reason : base4), false);
  }
}

async function withInflight(kind, fn) {
  INFLIGHT[kind] = true;
  refreshActionState();
  try {
    return await fn();
  } finally {
    INFLIGHT[kind] = false;
    refreshActionState();
  }
}

function renderImportScan(res) {
  const box = $("#import-scan-summary");
  if (!box) return;
  const imp = (res && res.import) || {};
  box.innerHTML = `<div><b>${escapeHtml((res && res.format) || "unknown")}</b> · 单元 ${res.units}` +
    ` · 受试者 ${res.subjects} · 类别 ${escapeHtml(((res && res.classes) || []).join(" / ") || "—")}` +
    ` · 通道 ${escapeHtml(inspectChannelText(res))} · sfreq ${res && res.sfreq != null ? res.sfreq : "—"}</div>` +
    `<div class="meta">imports 指针：${imp.error ? "未登记（" + escapeHtml(String(imp.error)) + "）" : "已登记，源文件不复制"}</div>` +
    inspectWarningsHtml(res);
}

async function wizardScan() {
  if (INFLIGHT.import) return { ok: false, message: "import already running" };
  const src = fieldValue("import-data-src");
  if (!src) { toast("请选择数据源路径", true); return { ok: false }; }
  const res = await withInflight("import", () => call("inspect", { path: src }));
  if (!res || !res.ok) {
    WIZARD.scan = null;
    if ($("#import-scan-summary")) $("#import-scan-summary").textContent = `检查失败：${(res && res.code) || ""} ${(res && res.message) || ""}`;
    toast((res && res.message) || "检查失败", true);
    renderWizard();
    return res;
  }
  WIZARD.scan = res;
  // R63: register the pointer through the same imports entry point as T1.
  const imp = await withInflight("import", () => call("import_data", {
    src,
    kind: "dataset",
    dims: { units: res.units, subjects: res.subjects, classes: (res.classes || []).length,
            channels: (res.channels || []).length },
  }));
  WIZARD.srcImport = imp && imp.ok ? imp : null;
  renderImportScan(res);
  toast("数据检查完成");
  renderWizard();
  return res;
}

function wizardSpecPayload() {
  const spec = {};
  spec.bandpass = fieldValue("import-bandpass") || null;
  if (fieldValue("import-notch")) spec.notch = Number(fieldValue("import-notch"));
  if (fieldValue("import-resample")) spec.resample_hz = Number(fieldValue("import-resample"));
  if (fieldValue("import-window")) spec.window_s = Number(fieldValue("import-window"));
  if (fieldValue("import-step")) spec.step_s = Number(fieldValue("import-step"));
  return spec;
}

function renderBundleSummary(res) {
  const box = $("#import-bundle-summary");
  if (!box) return;
  if (!res || !res.ok) {
    box.textContent = `生成失败：${(res && res.code) || ""} ${(res && res.message) || ""}`;
    return;
  }
  const s = res.summary || res.result || {};
  box.innerHTML = `<div>三件套：${escapeHtml(String(s.out_dir || ""))}</div>` +
    `<div class="meta">单元 ${s.n_units ?? "—"} · 窗口 ${s.n_windows ?? "—"} · dims ${escapeHtml(JSON.stringify(s.dims || null))}` +
    ` · sfreq ${s.sfreq ?? "—"} · 标签表 ${s.labels_from_table ?? 0} 条</div>`;
}

function renderValidation(res) {
  const box = $("#import-wizard-summary");
  if (!box) return;
  if (!res || !res.ok) {
    box.textContent = `校验失败：${(res && res.code) || ""} ${(res && res.message) || ""}`;
    return;
  }
  const why = res.valid ? "" : `<div class="warn">${escapeHtml(res.message || "校验未通过")}</div>`;
  const checks = res.checks || {};
  const mark = (ok) => ok ? "通过" : "未通过";
  const summary = res.summary || {};
  box.innerHTML = why + `<div>校验：形状 ${mark(checks.shape)} · 单位 ${mark(checks.units)} · 标签 ${mark(checks.labels)}` +
    ` · 单元 ${summary.n_units ?? "—"} · 窗口 ${summary.n_windows ?? "—"}</div>` +
    `<div class="meta">manifest ${escapeHtml(String(summary.manifest_sha256 || "").slice(0, 12))}` +
    ` · report ${escapeHtml(String(summary.report_sha256 || "").slice(0, 12))}` +
    ` · 标签表 ${(res.labels || {}).table_labels ?? 0} 条 · 缺标签 ${(res.labels || {}).n_missing ?? 0} 个</div>`;
}

async function wizardGenerate() {
  if (INFLIGHT.import) return { ok: false, message: "import already running" };
  const src = fieldValue("import-data-src");
  const payload = {
    src,
    labels: fieldValue("import-labels") || null,
    has_labels: checkboxValue("import-has-labels", false),
    spec: wizardSpecPayload(),
    out_dir: fieldValue("import-out-dir") || null,
    unit_mapping: unitMappingPayload(),
  };
  const res = await withInflight("import", () => call("preprocess_import", payload));
  if (!res || !res.ok) {
    WIZARD.bundle = null;
    WIZARD.validation = null;
    renderBundleSummary(res);
    toast((res && res.message) || "生成三件套失败", true);
    renderWizard();
    return res;
  }
  WIZARD.bundle = res;
  renderBundleSummary(res);
  const out = (res.summary || res.result || {}).out_dir;
  const validation = await withInflight("import", () => call("validate_preprocessed", {
    path: out, labels: payload.labels }));
  WIZARD.validation = validation;
  renderValidation(validation);
  toast(validation && validation.valid ? "三件套已生成并通过校验"
        : ((validation && validation.message) || "三件套已生成，但校验未通过"),
        !(validation && validation.valid));
  renderWizard();
  return res;
}

async function wizardValidate() {
  if (!WIZARD.bundle) { toast("请先生成三件套", true); return { ok: false }; }
  const out = (WIZARD.bundle.summary || WIZARD.bundle.result || {}).out_dir;
  const res = await withInflight("import", () => call("validate_preprocessed", {
    path: out, labels: fieldValue("import-labels") || null }));
  WIZARD.validation = res;
  renderValidation(res);
  toast(res && res.valid ? "校验通过"
        : ((res && res.message) || "校验未通过"), !(res && res.valid));
  renderWizard();
  return res;
}

async function wizardBuild() {
  if (INFLIGHT.build) return { ok: false, message: "build already starting" };
  const state = wizardBuildState();
  if (!state.ok) { toast(state.reason, true); return { ok: false, message: state.reason }; }
  const req = {
    name: fieldValue("import-asset-name"),
    split_mode: state.mode,
    input_type: "raw",
    auto_rounds: Number(fieldValue("import-agent-rounds") || 4),
    improvement: 0.01,
    labels: fieldValue("import-labels") || null,
    unit_mapping: unitMappingPayload(),
    keep_preprocess: checkboxValue("import-keep", true),
    profile: wizardRequirementsPayload(),
  };
  if (state.mode === "manual") {
    req.train = fieldValue("import-data-src");
    req.val = fieldValue("import-agent-val-src");
  } else {
    req.data = fieldValue("import-data-src");
    if (state.mode === "kfold") req.k = Number(fieldValue("import-k"));
    req.seed = Number(fieldValue("import-seed") || 0);
  }
  LOG_LINES = [];
  LOG_LAST_RAW = "";
  LOG_STARTED_AT = Date.now();
  if ($("#build-log")) $("#build-log").textContent = "";
  INFLIGHT.build = true;
  refreshActionState();
  const res = await call("build", req);
  if (!res || !res.ok) {
    INFLIGHT.build = false;
    refreshActionState();
    toast((res && res.message) || "启动构建失败", true);
    if ($("#import-wizard-msg")) $("#import-wizard-msg").textContent = `${(res && res.code) || ""} ${(res && res.message) || ""}`;
    return res;
  }
  if ($("#import-wizard-msg")) {
    $("#import-wizard-msg").textContent = `已启动 Agent 全流程：flow ${res.flow_id}。`;
  }
  toast("已启动 Agent 全流程构建（拓扑/日志在主构建页）");
  closeModal("import-wizard");
  if (pollTimer) clearTimeout(pollTimer);
  poll();
  return res;
}

async function wizardNext() {
  const state = wizardStepState();
  if (!state.ok) { toast(state.reason, true); return false; }
  if (WIZARD.step >= 4) return false;
  WIZARD.step += 1;
  renderWizard();
  return true;
}

function wizardBack() {
  if (WIZARD.step > 1) WIZARD.step -= 1;
  renderWizard();
  return WIZARD.step;
}

/* ---------------- first-run help ---------------- */
let helpSeenOnLoad = true;

async function markHelpSeen() {
  await call("save_settings", { help_seen: true });
  helpSeenOnLoad = true;
}

async function maybeFirstRunHelp() {
  const s = await loadSettings();
  if (s && s.help_seen === false) {
    helpSeenOnLoad = false;
    openModal("help");
  }
}

/* ---------------- bindings / init ---------------- */
function bindActions() {
  const bind = (sel, fn) => { const el = $(sel); if (el) el.onclick = fn; };
  bind("#btn-save-settings", saveSettings);
  bind("#btn-build", startBuild);
  bind("#btn-cancel-build", cancelBuild);
  bind("#btn-goto-settings", () => openModal("settings"));
  bind("#btn-inspect-data", inspectBuildData);
  bind("#btn-open-import-wizard", openImportWizard);
  bind("#btn-reset-current-flow", () => {
    const flow = currentFlowId();
    if (!flow) { toast("当前没有可重置的任务 flow", true); return; }
    openResetPreview(flow);
  });
  bind("#btn-apply", runApply);
  bind("#btn-inspect-windows", inspectWindows);
  bind("#btn-refresh-assets", refreshAssets);
  bind("#btn-import-asset", openAssetImport);
  bind("#btn-do-import", doImport);
  bind("#btn-refresh-knowledge", refreshKnowledge);
  bind("#btn-import-knowledge", openKnowledgeImport);
  bind("#btn-do-knowledge-export", doKnowledgeExport);
  bind("#btn-do-knowledge-import", doKnowledgeImport);
  bind("#btn-export-all", openExportAll);
  bind("#btn-do-export-all", doExportAll);
  bind("#btn-refresh-storage", loadStorage);
  bind("#btn-save-storage", saveStorageLimit);
  bind("#btn-use-recommended-storage", () => useRecommendedStorage("storage"));
  bind("#btn-use-recommended-settings", () => useRecommendedStorage("settings"));
  bind("#btn-adopt-max-storage", adoptStorageMax);
  bind("#btn-adopt-max-settings", adoptStorageMax);
  bind("#btn-clear-storage", clearSelectedStorage);
  bind("#btn-do-export", doExport);
  bind("#btn-refresh-flows", loadStorage);
  bind("#btn-cleanup-apply", cleanupApplyOutputs);
  bind("#btn-confirm-reset", confirmReset);
  bind("#btn-export-reset-preprocess", exportPreprocessAndReset);
  bind("#btn-recovery-ok", dismissRecovery);
  bind("#btn-approve", () => decideApproval(true));
  bind("#btn-reject", () => decideApproval(false));
  bind("#btn-abandon", () => decideApproval(false, { abandon: true }));
  bind("#btn-import-scan", wizardScan);
  bind("#btn-import-next", wizardNext);
  bind("#btn-import-back", wizardBack);
  bind("#btn-import-generate", wizardGenerate);
  bind("#btn-import-validate", wizardValidate);
  bind("#btn-import-build", wizardBuild);
  const resetCheck = $("#reset-confirm");
  if (resetCheck) resetCheck.onchange = () => refreshActionState();
  const op = $("#apply-op");
  if (op) op.onchange = updateApplyHints;
  const asset = $("#apply-asset");
  if (asset) asset.onchange = updateApplyHints;
  const applyMode = $("#apply-mode");
  if (applyMode) applyMode.onchange = updateApplyHints;
  const split = $("#split-mode");
  if (split) split.onchange = updateSplitForm;
  const inputType = $("#build-input-type");
  if (inputType) inputType.onchange = updateSplitForm;
  const importSplit = $("#import-split-mode");
  if (importSplit) importSplit.onchange = renderWizard;
  for (const box of $$(".storage-part")) {
    box.onchange = () => refreshActionState();
  }
  // Every form input recomputes the button matrix (D7: no click-time-only checks).
  const watched = [
    "asset-name", "auto-rounds", "improvement", "train-path", "val-path", "data-path",
    "split-k", "split-seed", "build-labels", "profile-dataset", "profile-task-family",
    "profile-unit", "profile-array", "profile-notes", "apply-input", "apply-out",
    "apply-labels", "apply-unit", "apply-window", "apply-export-dir",
    "storage-limit-input", "set-base", "set-storage", "import-data-src", "import-labels",
    "import-has-labels", "import-task-brief", "import-req-bandpass", "import-req-notch",
    "import-req-resample", "import-req-window-max", "import-req-channels",
    "import-req-forbidden", "import-req-preferences", "import-agent-val-src",
    "import-agent-rounds", "import-keep", "import-asset-name",
    "import-k", "import-seed", "approval-question",
    "knowledge-import-src", "knowledge-import-license",
  ];
  for (const id of watched) {
    const el = $(`#${id}`);
    if (!el) continue;
    el.oninput = () => refreshActionState();
    el.onchange = () => refreshActionState();
  }
}

async function init() {
  bindChrome();
  bindPickers();
  bindActions();
  widenImportWizardButton();
  // The pywebview shell has a native closing prompt (ui/shutdown.py); the
  // beforeunload guard covers the local-HTTP/browser fallback.
  if (!(window.pywebview && window.pywebview.api) &&
      typeof window.addEventListener === "function") {
    window.addEventListener("beforeunload", beforeUnloadHandler);
  }
  updateSplitForm();
  renderTopology(null);
  // Load the saved API-key hint before the first button-state pass; otherwise
  // a configured key looks missing until the user switches tabs.
  await refreshSettingsSnapshot();
  await refreshAssets();
  await loadStorage();
  await refreshKnowledge();
  await loadRecovery(false);
  if (!recoveryShown) await maybeFirstRunHelp();
  refreshActionState();
  poll();
}

if (typeof window !== "undefined") {
  window.__ASA__ = {
    call, fmt, fmtBytes, escapeHtml, showTab, openModal, closeModal, setHelpTab,
    refreshAssets, updateApplyHints, loadSettings, saveSettings,
    loadStorage, renderStorage, renderStorageHints, saveStorageLimit,
    parseStorageLimit, useRecommendedStorage, setMessage,
    clearSelectedStorage, selectedStorageParts,
    renderTopology, renderState, renderApproval, updateSplitForm,
    startBuild, buildRequest, validateBuildRequest,
    applyRequest, runApply, renderApplyResult, inspectWindows,
    sanitizeAssetDetail, openAssetDetail, openAssetExport, doExport, deleteAsset,
    openAssetImport, doImport, openExportAll, doExportAll, renderBuildResult,
    refreshKnowledge, renderKnowledge, openKnowledgeExport, doKnowledgeExport,
    openKnowledgeImport, doKnowledgeImport, knowledgeActions: () => KNOWLEDGE_ACTIONS,
    storageMax, renderStorageHints, adoptStorageMax, setAdoptButtons,
    renderFlows, renderExportStatus, renderCleanable, cleanupSummaryHtml,
    loadRecovery, renderRecovery, recoverySummary, dismissRecovery,
    visibleModals, closeTopModal, modalKeydown, syncModalChrome,
    openResetPreview, updateResetConfirm, confirmReset, cleanupApplyOutputs,
    jobActive, beforeUnloadHandler,
    pickPath, chooseInto, decideApproval, maybeFirstRunHelp, markHelpSeen, init,
    refreshActionState, deriveMode, buildFormState, applyFormState, settingsFormState,
    importWizardWidth, widenImportWizardButton,
    storageFormState, setAction, hasApiKey, applySettingsSnapshot, inspectBuildData,
    cancelBuild, profilePayload, unitMappingPayload, currentBuildPath,
    openImportWizard, wizardReset, renderWizard, wizardStepState, wizardBuildState,
    wizardScan, wizardGenerate, wizardValidate, wizardBuild, wizardNext, wizardBack,
    wizardState: () => WIZARD, assetActions: () => ASSET_ACTIONS,
    flowActions: () => FLOW_ACTIONS, inflight: () => INFLIGHT,
    currentMode: () => CURRENT_MODE, logLines: () => LOG_LINES,
    stampLogLine, applyProgressPlan,
    setStateFailures: (n) => { STATE_FAILURES = Number(n) || 0; refreshActionState(); },
  };
}

function bootWhenReady() {
  if (window.__ASA_NO_AUTOBOOT__) return;
  let booted = false;
  const boot = () => {
    if (booted) return;
    booted = true;
    init();
  };
  // pywebview injects its JS API asynchronously.  Calling RPC before that
  // falls back to HTTP and fails in the desktop shell, leaving lists empty
  // until the user switches tabs.  Wait for the bridge in the desktop app.
  if (window.pywebview && window.pywebview.api) { boot(); return; }
  if (typeof window.addEventListener === "function") {
    window.addEventListener("pywebviewready", boot, { once: true });
  }
  // Browser/dev fallback (or a bridge that never announces itself).
  setTimeout(boot, 1500);
}

if (typeof window !== "undefined" && typeof document !== "undefined") {
  bootWhenReady();
}
