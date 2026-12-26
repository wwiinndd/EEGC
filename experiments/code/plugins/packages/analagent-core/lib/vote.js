// Minimal vote aggregation for the plugin experiment runner (v0).
//
// This is deliberately NOT the formal `goal.vote` implementation from
// docs/analagent/04-orchestration.md §5: it is the first executable
// multi-reviewer gate for the plugin smoke path. It keeps the two hard rules
// that can already be enforced:
//   1. every reviewer returns before aggregation (no short-circuit);
//   2. a blocking finding at/above `min_severity_to_block` prevents `pass`.
//
// The formal `score_threshold` rule remains unimplemented until 02 TODO-02-6.

export const SEVERITY_ORDER = { low: 1, medium: 2, high: 3, blocker: 4 };
export const VOTE_RULES = new Set(["all", "quorum", "any"]);

export function normalizeVerdict(raw, { reviewer, round, reportId, reportDigest }) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error(`verdict from ${reviewer} is not an object`);
  }
  if (!["pass", "needs_revision", "reject"].includes(raw.verdict)) {
    throw new Error(`verdict from ${reviewer} has invalid verdict: ${raw.verdict}`);
  }
  const criteria = raw.criteria ?? [];
  if (!Array.isArray(criteria)) throw new Error(`verdict from ${reviewer} criteria must be an array`);
  for (const [i, criterion] of criteria.entries()) {
    if (!criterion || typeof criterion !== "object") {
      throw new Error(`verdict from ${reviewer} criteria[${i}] must be an object`);
    }
    if (!["pass", "fail", "not_applicable"].includes(criterion.status)) {
      throw new Error(`verdict from ${reviewer} criteria[${i}] invalid status`);
    }
    if (criterion.status === "fail") {
      if (!["blocker", "high", "medium", "low"].includes(criterion.severity)) {
        throw new Error(`verdict from ${reviewer} criteria[${i}] fail needs severity`);
      }
      if (!criterion.problem || !criterion.required_fix) {
        throw new Error(`verdict from ${reviewer} criteria[${i}] fail needs problem/required_fix`);
      }
    }
  }
  if (raw.verdict === "pass" && criteria.some((c) => c.status === "fail")) {
    throw new Error(`verdict from ${reviewer}: verdict=pass but criteria contains fail`);
  }
  if (raw.verdict !== "pass" && !criteria.some((c) => c.status === "fail")) {
    throw new Error(`verdict from ${reviewer}: ${raw.verdict} requires at least one failed criterion`);
  }
  // Keep only the formal verdict.schema fields; reviewer notes stay in
  // roles/<reviewer>/verdict.json and are not copied into the signed gate.
  const formalCriteria = criteria.map((c) => {
    const item = { id: c.id, status: c.status };
    if (c.severity !== undefined) item.severity = c.severity;
    if (c.problem !== undefined) item.problem = c.problem;
    if (c.required_fix !== undefined) item.required_fix = c.required_fix;
    return item;
  });
  return {
    report_id: raw.report_id ?? reportId,
    report_digest: raw.report_digest ?? reportDigest ?? null,
    reviewer,
    round: raw.round ?? round,
    criteria: formalCriteria,
    verdict: raw.verdict,
  };
}

export function aggregateVerdicts(verdicts, {
  rule = "all", quorum, minSeverityToBlock = "medium",
} = {}) {
  if (!VOTE_RULES.has(rule)) throw new Error(`unknown vote rule: ${rule}`);
  if (!Array.isArray(verdicts) || verdicts.length === 0) throw new Error("no verdicts");
  const min = SEVERITY_ORDER[minSeverityToBlock] ?? SEVERITY_ORDER.medium;
  const blocking = [];
  for (const verdict of verdicts) {
    for (const criterion of verdict.criteria ?? []) {
      if (criterion.status === "fail" && (SEVERITY_ORDER[criterion.severity] ?? 0) >= min) {
        blocking.push({
          reviewer: verdict.reviewer,
          criterion: criterion.id ?? null,
          severity: criterion.severity,
          problem: criterion.problem ?? null,
        });
      }
    }
  }
  const passCount = verdicts.filter((v) => v.verdict === "pass").length;
  const byRule = rule === "all"
    ? passCount === verdicts.length
    : rule === "quorum"
      ? passCount >= (quorum ?? verdicts.length)
      : passCount >= 1;
  const passed = byRule && blocking.length === 0;
  const distinct = new Set(verdicts.map((v) => v.verdict));
  return {
    rule,
    quorum: quorum ?? (rule === "quorum" ? verdicts.length : null),
    min_severity_to_block: minSeverityToBlock,
    n_reviewers: verdicts.length,
    pass_count: passCount,
    passed,
    by_rule: byRule,
    blocked_by_severity: blocking.length > 0,
    blocking,
    disagreement: distinct.size > 1,
    verdicts: verdicts.map((v) => ({ reviewer: v.reviewer, verdict: v.verdict })),
  };
}
