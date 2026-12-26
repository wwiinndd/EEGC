// Parse `dsh headless --json` NDJSON into a compact, transcript-friendly shape.
//
// Event shape verified against DSH 0.2.1-rc.5 (2026-11-03):
//   {"type":"session","sessionId":...,"cwd":...}
//   {"type":"status","phase":"turn_start"|"step_start"|"step_end"|"turn_end", ...}
//   {"type":"thinking","text":...}
//   {"type":"text","text":...}
//   {"type":"tool_call","callId":...,"tool":...,"input":{...}}
//   {"type":"tool_result","callId":...,"status":...,"result":...}
//   {"type":"final","text":...}
// Usage rides on `status/step_end` (inputTokens/outputTokens/cacheReadTokens/...),
// NOT on a standalone `usage` event. Failure rides on `turn_end.reason`.

function emptyUsage() {
  return {
    input_tokens: 0,
    output_tokens: 0,
    cache_read_tokens: 0,
    cache_write_tokens: 0,
    total_tokens: 0,
    llm_calls: 0,
  };
}

function num(value) {
  return Number.isFinite(Number(value)) ? Number(value) : 0;
}

function addUsage(acc, raw) {
  if (!raw || typeof raw !== "object") return;
  const input = num(raw.inputTokens ?? raw.input_tokens);
  const output = num(raw.outputTokens ?? raw.output_tokens);
  const cacheRead = num(raw.cacheReadTokens ?? raw.cache_read_tokens);
  const cacheWrite = num(raw.cacheWriteTokens ?? raw.cache_write_tokens);
  const total = num(raw.totalTokens ?? raw.total_tokens) || input + output + cacheRead + cacheWrite;
  acc.input_tokens += input;
  acc.output_tokens += output;
  acc.cache_read_tokens += cacheRead;
  acc.cache_write_tokens += cacheWrite;
  acc.total_tokens += total;
  acc.llm_calls += 1;
}

export function parseNdjson(stdout) {
  const events = [];
  const toolCalls = [];
  const toolResults = [];
  const texts = [];
  const thinking = [];
  let sessionId = null;
  let cwd = null;
  let finalText = null;
  let error = null;
  const usage = emptyUsage();

  for (const line of String(stdout).split("\n")) {
    const s = line.trim();
    if (!s) continue;
    let ev;
    try {
      ev = JSON.parse(s);
    } catch {
      continue;
    }
    events.push(ev);
    if (ev.type === "session") {
      sessionId = ev.sessionId ?? ev.session_id ?? sessionId;
      cwd = ev.cwd ?? cwd;
    } else if (ev.type === "final") {
      finalText = ev.text ?? ev.final ?? finalText;
    } else if (ev.type === "error") {
      error = ev.message ?? ev.error ?? "error";
    } else if (ev.type === "tool_call") {
      toolCalls.push({ callId: ev.callId ?? ev.call_id, tool: ev.tool, input: ev.input ?? null });
    } else if (ev.type === "tool_result") {
      toolResults.push({ callId: ev.callId ?? ev.call_id, status: ev.status ?? null, result: ev.result ?? null });
    } else if (ev.type === "text") {
      if (typeof ev.text === "string") texts.push(ev.text);
    } else if (ev.type === "thinking") {
      if (typeof ev.text === "string") thinking.push(ev.text);
    }

    if (ev.type === "status" && ev.phase === "step_end" && ev.usage) addUsage(usage, ev.usage);
    else if (ev.type === "usage") addUsage(usage, ev.usage ?? ev);

    if (ev.type === "status" && ev.phase === "turn_end" && ev.reason?.kind === "error") {
      error = ev.reason.error?.message ?? ev.reason.error?.code ?? "dsh turn error";
    }
  }

  if (finalText === null && texts.length) finalText = texts[texts.length - 1];
  return { events, sessionId, cwd, finalText, usage, error, toolCalls, toolResults, texts, thinking };
}
