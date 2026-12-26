// Smoke report builder + review-view projection for the plugin MVE path.
//
// The generated report intentionally has empty predictions/metrics and
// chance_test.method = "not_run": EXP-005 verifies the orchestration/gate chain,
// not decoding performance. It still uses the report.v2 top-level shape so the
// same signing path can later carry a decoding report.
import { readFileSync, writeFileSync, existsSync, statSync } from "node:fs";
import { createHash } from "node:crypto";
import { join, relative, resolve } from "node:path";
import YAML from "yaml";

function sha256Bytes(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function sha256File(path) {
  return sha256Bytes(readFileSync(path));
}

function writeJson(path, value) {
  writeFileSync(path, JSON.stringify(value, null, 2) + "\n");
}

export function buildSmokeSplits({ subset, runId, seed = 20261029, now = new Date() }) {
  const subjects = [...new Set((subset.records ?? []).map((r) => r.subject_id))];
  const foldBySubject = new Map(subjects.map((subject, index) => [subject, index]));
  const groups = subjects.map((subject) => ({
    split_unit: { subject_id: subject },
    fold: foldBySubject.get(subject),
  }));
  const trials = [];
  for (const record of subset.records ?? []) {
    const fold = foldBySubject.get(record.subject_id);
    for (let i = 0; i < record.n_trials; i += 1) {
      const offset = record.row_start + i;
      trials.push({
        trial_id: `${subset.dataset_id}#${record.subject_id}/${record.session}/t${String(offset).padStart(5, "0")}`,
        subject_id: record.subject_id,
        recording_id: record.session,
        seizure_id: null,
        fold,
        input_digest: null,
      });
    }
  }
  const iso = now.toISOString();
  return {
    schema: "splits.v1",
    run_id: runId,
    created_at: iso,
    frozen_at: iso,
    split_unit: ["subject_id"],
    scheme: "leave_one_group_out",
    n_folds: subjects.length,
    cv_scheme: "none",
    inner_folds: 0,
    seed,
    groups,
    trials,
    n_trials: trials.length,
  };
}

function registryVersion(root) {
  const path = join(root, "data", "registry.yaml");
  if (!existsSync(path)) return "unknown";
  try {
    const data = YAML.parse(readFileSync(path, "utf8"));
    return String(data?.registry_version ?? "unknown");
  } catch {
    return "unknown";
  }
}

function dataId(subset, record) {
  return `${subset.dataset_id}#${record.subject_id}/${record.session}`;
}

function claimEvidence(paths) {
  const unique = [...new Set(paths.filter(Boolean))];
  return unique.map((path) => ({ type: "artifact", path }));
}

export function buildSmokeReport({
  root, runId, goal, plan, candidate, subset, splits, subsetPath, planPath, splitsPath, candidatePath,
}) {
  const patch = candidate?.report_assembly?.patch ?? {};
  const counts = candidate?.result ?? candidate?.subset ?? {};
  const dataIds = [...new Set((subset.records ?? []).map((r) => dataId(subset, r)))];
  const sourceFiles = ["x", "labels", "meta"]
    .filter((key) => subset?.source?.[key]?.sha256)
    .map((key) => ({
      data_id: `${subset.dataset_id}#source/${key}`,
      algo: "sha256",
      value: subset.source[key].sha256,
    }));
  const files = sourceFiles.length > 0 ? sourceFiles : [{
    data_id: `${subset.dataset_id}#source/x`,
    algo: "sha256",
    value: "0".repeat(64),
  }];
  const primaryPath = relative(root, subsetPath);

  const normalizeEvidence = (items) => {
    const out = [];
    const pushPath = (ref) => {
      if (typeof ref !== "string" || !ref) return;
      const path = ref.split("#")[0];
      if (path) out.push({ type: "artifact", path });
    };
    for (const item of items ?? []) {
      if (typeof item === "string") { pushPath(item); continue; }
      if (!item || typeof item !== "object") continue;
      if (item.type === "artifact" && item.path) pushPath(item.path);
      else if (item.type === "command" && item.cmd) out.push({ type: "command", cmd: item.cmd });
      else if (item.type === "metric" && item.name && typeof item.value === "number") {
        out.push({ type: "metric", name: item.name, value: item.value });
      } else if (item.path) pushPath(item.path);
      for (const ref of item.evidence_refs ?? []) pushPath(ref);
      for (const ref of item.anchors ?? []) pushPath(ref);
      if (item.command) out.push({ type: "command", cmd: item.command });
      if (item.script) pushPath(item.script);
    }
    const unique = [...new Map(out.map((e) => [JSON.stringify(e), e])).values()];
    return unique.length > 0 ? unique : [{ type: "artifact", path: primaryPath }];
  };

  const rawClaims = Array.isArray(patch.claims) && patch.claims.length > 0
    ? patch.claims
    : (Array.isArray(candidate?.claims) ? candidate.claims : []);
  const claims = rawClaims.length > 0
    ? rawClaims.map((claim, index) => ({
      id: claim.id ?? `c${index + 1}`,
      text: claim.text ?? `${claim.claim ?? "claim"}: ${claim.detail ?? ""}`,
      evidence: normalizeEvidence(claim.evidence),
      confidence: ["very_low", "low", "medium", "high", "very_high"].includes(claim.confidence)
        ? claim.confidence : "medium",
      correctness: "not_yet_judged",
    }))
    : (candidate?.evidence ?? []).map((item, index) => ({
      id: `c${index + 1}`,
      text: `${item.claim}: ${item.detail}`,
      evidence: normalizeEvidence([item]),
      confidence: "medium",
      correctness: "not_yet_judged",
    }));

  const artifactPath = (item) => (typeof item === "string" ? item : item?.path);
  const rawArtifacts = Array.isArray(patch.artifacts)
    ? patch.artifacts
    : (Array.isArray(candidate?.artifacts)
      ? candidate.artifacts
      : Object.values(candidate?.artifacts ?? {}).map(artifactPath));
  const artifacts = [...new Set([
    relative(root, planPath),
    `runs/${runId}/splits.json`,
    relative(root, candidatePath),
    relative(root, subsetPath),
    ...rawArtifacts.map(artifactPath).filter((path) => typeof path === "string" && path),
  ])];

  const dataset = patch.dataset ?? candidate?.dataset ?? counts;
  const method = patch.method ?? candidate?.method ?? "manifest-only recomputation";
  const result = patch.result ?? candidate?.result ?? counts;
  const limitations = (Array.isArray(patch.limitations) ? patch.limitations
    : (Array.isArray(candidate?.limitations) ? candidate.limitations : [
      "smoke only: no predictions and no task-level metrics",
      "3 subjects < 20: no significance or method-superiority claim",
      "not eligible for any aggregate, figure, or three-arm comparison",
    ]));
  const openQuestions = (Array.isArray(patch.open_questions) ? patch.open_questions
    : (Array.isArray(candidate?.open_questions) ? candidate.open_questions : []))
    .map((q) => typeof q === "string" ? q : `${q.id}: ${q.question}`)
    .filter((q) => !/report\.json|旧版|报告层/.test(q));

  const methodText = typeof method === "string" ? method : [
    method?.slice ? `slice: ${method.slice}` : null,
    method?.steps?.length ? `steps: ${method.steps.join(" ")}` : null,
    method?.inclusive_result ? `inclusive: ${method.inclusive_result}` : null,
    method?.bounds_result ? `bounds: ${method.bounds_result}` : null,
    method?.overlap_result ? `overlap: ${method.overlap_result}` : null,
  ].filter(Boolean).join(" ");

  const report = {
    schema: "report.v2",
    goal_id: goal.goal_id,
    task_type: goal.task_type,
    n_classes: goal.n_classes,
    summary: `EXP-005 smoke: subset manifest self-consistency for ${dataset?.subset_id ?? subset.subset_id}; no decoding predictions or metrics.`,
    sections: [
      { id: "dataset", text: JSON.stringify(dataset) },
      { id: "method", text: methodText || "manifest-only recomputation" },
      { id: "result", text: JSON.stringify(result) },
      { id: "limitation", text: limitations.join(" ") },
    ],
    claims,
    dataset_ref: {
      registry_version: registryVersion(root),
      split: "OldData",
      data_ids: dataIds,
      files,
    },
    evaluation: {
      split_unit: splits.split_unit,
      scheme: splits.scheme,
      n_folds: splits.n_folds,
      cv_scheme: splits.cv_scheme,
      inner_folds: splits.inner_folds,
      n_permutations: 0,
      permutation_method: null,
      chance_level: 1 / goal.n_classes,
      seed: splits.seed,
      score_kind: "probability",
      split_manifest_hash: sha256File(splitsPath),
      split_ref: `runs/${runId}/splits.json`,
      calibration: null,
      contamination_probe: null,
    },
    predictions: [],
    metrics: [],
    chance_test: {
      metric_name: "balanced_accuracy",
      method: "not_run",
      n_permutations: 0,
      p_value: null,
      null_mean: null,
      null_p95: null,
      null_ref: null,
    },
    artifacts,
    limitations,
    open_questions: openQuestions,
  };
  return report;
}

export function renderReportMarkdown(report) {
  const lines = [
    `# Report ${report.goal_id}`,
    "",
    report.summary,
    "",
    `- task_type: \`${report.task_type}\``,
    `- n_classes: ${report.n_classes}`,
    `- dataset: ${report.dataset_ref.data_ids.length} records`,
    `- predictions: ${report.predictions.length}`,
    `- metrics: ${report.metrics.length}`,
    `- chance_test: ${report.chance_test.method}`,
    "",
  ];
  for (const section of report.sections) {
    lines.push(`## ${section.id}`, "", section.text, "");
  }
  lines.push("## claims", "");
  if (report.claims.length === 0) lines.push("(none)", "");
  for (const claim of report.claims) {
    lines.push(`- **${claim.id}** (${claim.correctness}): ${claim.text}`);
    for (const ev of claim.evidence) lines.push(`  - evidence: \`${ev.type}\` ${ev.path ?? ev.cmd ?? ev.name ?? ""}`);
  }
  lines.push("", "## limitations", "");
  for (const item of report.limitations) lines.push(`- ${item}`);
  lines.push("", "## open_questions", "");
  if (report.open_questions.length === 0) lines.push("(none)");
  for (const item of report.open_questions) lines.push(`- ${item}`);
  lines.push("", "## artifacts", "");
  for (const item of report.artifacts) lines.push(`- \`${item}\``);
  lines.push("");
  return lines.join("\n");
}

export function buildReviewView({
  root, runId, reviewer, reportPath, planPath, rubricVersion = "rubric-v1", capTokens = 8000,
}) {
  const report = JSON.parse(readFileSync(reportPath, "utf8"));
  const reportBytes = statSync(reportPath).size;
  const planBytes = statSync(planPath).size;
  const reportTokens = Math.max(1, Math.ceil(reportBytes / 4));
  const planTokens = Math.max(1, Math.ceil(planBytes / 4));
  let attachments = [
    { path: relative(root, reportPath), kind: "report", tokens: reportTokens, included: true },
    { path: relative(root, planPath), kind: "other", tokens: planTokens, included: true },
  ];
  const extraPaths = new Set();
  for (const claim of report.claims ?? []) {
    for (const ev of claim.evidence ?? []) {
      if (ev.type === "artifact" && ev.path) extraPaths.add(ev.path);
    }
  }
  for (const path of report.artifacts ?? []) extraPaths.add(path);
  for (const rel of extraPaths) {
    if (rel === relative(root, reportPath) || rel === relative(root, planPath)) continue;
    if (/(^|\/)(predictions\.jsonl|splits\.json)$/.test(rel)) continue;
    const path = resolve(root, rel);
    if (!existsSync(path) || !statSync(path).isFile()) continue;
    attachments.push({ path: rel, kind: "other", tokens: Math.max(1, Math.ceil(statSync(path).size / 4)), included: true });
  }
  if (attachments.reduce((sum, a) => sum + a.tokens, 0) > capTokens) {
    attachments = attachments.filter((a) => a.kind === "report" || a.path === relative(root, planPath));
    if (attachments.reduce((sum, a) => sum + a.tokens, 0) > capTokens) attachments = [attachments[0]];
  }
  const reportLines = readFileSync(reportPath, "utf8").split("\n").length;
  const view = {
    schema: "review_view/v1",
    run_id: runId,
    reviewer,
    rubric_version: rubricVersion,
    report_digest: sha256File(reportPath),
    attachments,
    report_excerpt: {
      schema: report.schema,
      summary: report.summary,
      sections: report.sections,
      claims: report.claims,
      artifacts: report.artifacts,
      limitations: report.limitations,
      open_questions: report.open_questions,
      dataset_ref: report.dataset_ref,
      evaluation: report.evaluation,
      metrics: report.metrics,
      chance_test: report.chance_test,
    },
    pointer_table: [{
      ptr_id: "report",
      path: attachments[0].path,
      line_start: 1,
      line_end: Math.max(1, reportLines - 1),
      kind: "report",
      tokens: Math.min(200, Math.max(1, reportLines)),
    }],
    peer_marker: { value: null, condition: "none" },
    budget: {
      cap_tokens: capTokens,
      attachments_tokens: attachments.reduce((sum, a) => sum + a.tokens, 0),
      system_and_rubric_tokens: 0,
    },
  };
  return view;
}
