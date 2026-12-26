import { readFileSync } from "node:fs";

const TOKEN = /[a-zA-Z][a-zA-Z0-9_-]+/g;
const STOP = new Set(["the", "and", "for", "with", "from", "that", "this", "are", "was",
  "were", "using", "used", "into", "can", "not", "but", "has", "have", "its", "their",
  "which", "what", "how", "eeg", "based"]);

export function tokenize(text) {
  return [...String(text).toLowerCase().matchAll(TOKEN)]
    .map((m) => m[0])
    .filter((w) => w.length > 1 && !STOP.has(w));
}

function counter(tokens) {
  const m = new Map();
  for (const t of tokens) m.set(t, (m.get(t) ?? 0) + 1);
  return m;
}

export function queryChunks(rows, query, topK = 5) {
  const docs = rows.map((r) => counter(tokenize(r.text)));
  const df = new Map();
  for (const doc of docs) for (const w of doc.keys()) df.set(w, (df.get(w) ?? 0) + 1);
  const n = rows.length;
  const avg = docs.reduce((s, d) => s + [...d.values()].reduce((a, b) => a + b, 0), 0) / Math.max(n, 1);
  const q = tokenize(query);
  const scored = [];
  docs.forEach((doc, i) => {
    const dl = [...doc.values()].reduce((a, b) => a + b, 0) || 1;
    let score = 0;
    for (const w of q) {
      const tf = doc.get(w) ?? 0;
      if (!tf) continue;
      const idf = Math.log((n + 1) / ((df.get(w) ?? 0) + 1)) + 1;
      score += (tf * 3.2) / (tf + 2.2 * (0.25 + 0.75 * dl / Math.max(avg, 1))) * idf;
    }
    if (score > 0) scored.push({ score, row: rows[i] });
  });
  return scored.sort((a, b) => b.score - a.score).slice(0, topK);
}

export function loadChunks(path) {
  return readFileSync(path, "utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line));
}
