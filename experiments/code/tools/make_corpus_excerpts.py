#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_corpus_excerpts.py — 为 G 阶段生成可引用的 AB-A0 原文摘录。

只读 `corpus/index/chunks.jsonl`；按查询检索、去重、截断，写 JSONL。
每条保留 chunk_id/doc_id/title/page/sha256，供规则 provenance 使用。
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-]+")
STOP = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "using", "used", "into", "can", "not", "but", "has", "have", "its", "their",
        "which", "what", "how", "eeg", "based"}


def tok(s: str) -> list[str]:
    return [w.lower() for w in TOKEN.findall(s) if w.lower() not in STOP and len(w) > 1]


def search(rows, docs, df, avg, query, top_k):
    q = tok(query)
    if not q:
        return []
    scores = []
    n = len(rows)
    for i, c in enumerate(docs):
        dl = sum(c.values()) or 1
        score = 0.0
        for w in q:
            tf = c.get(w, 0)
            if not tf:
                continue
            idf = math.log((n + 1) / (df[w] + 1)) + 1.0
            score += (tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / max(avg, 1))) * idf
        if score > 0:
            scores.append((score, i))
    scores.sort(reverse=True)
    return [(score, rows[i]) for score, i in scores[:top_k]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="corpus/index/chunks.jsonl")
    ap.add_argument("--query", action="append", required=True, help="可重复")
    ap.add_argument("--top-k", type=int, default=4, help="每个 query 取前 K")
    ap.add_argument("--max-chars", type=int, default=2200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in Path(args.index).read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = [Counter(tok(r["text"])) for r in rows]
    df = defaultdict(int)
    for c in docs:
        for w in c:
            df[w] += 1
    avg = sum(sum(c.values()) for c in docs) / max(len(rows), 1)

    seen = set()
    out = []
    for query in args.query:
        for score, row in search(rows, docs, df, avg, query, args.top_k):
            if row["chunk_id"] in seen:
                continue
            seen.add(row["chunk_id"])
            text = " ".join(row["text"].split())
            truncated = len(text) > args.max_chars
            out.append({
                "schema": "corpus_excerpt/v1",
                "query": query,
                "score": round(score, 4),
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "title": row["title"],
                "page": row["page"],
                "sha256": row["sha256"],
                "text": text[: args.max_chars],
                "truncated": truncated,
            })
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(f"wrote {out_path}: {len(out)} excerpts from {len(args.query)} queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
