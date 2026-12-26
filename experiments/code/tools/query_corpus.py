#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""query_corpus.py — 在 corpus/index/chunks.jsonl 上做离线词法检索（MVE 用）。

不是生产级 RAG，只证明 `AB-A0` 的离线索引可被查询、可复现。
纯 Python、无网络、无模型。

用法：
  python3 tools/query_corpus.py --query "CSP motor imagery" --top-k 5
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-]+")
STOP = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "using", "used", "into", "can", "not", "but", "has", "have", "its", "their",
        "which", "what", "how", "eeg", "based"}


def tok(s: str) -> list[str]:
    return [w.lower() for w in TOKEN.findall(s) if w.lower() not in STOP and len(w) > 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="corpus/index/chunks.jsonl")
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    path = Path(args.index)
    if not path.exists():
        print(f"索引不存在：{path}（先跑 make corpus-index）", file=sys.stderr)
        return 2

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("索引为空", file=sys.stderr)
        return 2

    docs = [Counter(tok(r["text"])) for r in rows]
    df = defaultdict(int)
    for c in docs:
        for w in c:
            df[w] += 1
    n = len(rows)
    avg = sum(sum(c.values()) for c in docs) / max(n, 1)
    q = tok(args.query)
    if not q:
        print("query 没有可用词", file=sys.stderr)
        return 1

    scores = []
    for i, c in enumerate(docs):
        dl = sum(c.values()) or 1
        score = 0.0
        for w in q:
            tf = c.get(w, 0)
            if not tf:
                continue
            idf = math.log((n + 1) / (df[w] + 1)) + 1.0
            score += (tf * (2.2 + 1)) / (tf + 2.2 * (1 - 0.75 + 0.75 * dl / max(avg, 1))) * idf
        if score > 0:
            scores.append((score, i))
    scores.sort(reverse=True)

    if not scores:
        print("没有命中", file=sys.stderr)
        return 1

    for rank, (score, i) in enumerate(scores[: args.top_k], 1):
        r = rows[i]
        text = " ".join(r["text"].split())
        # 找第一个 query 词的上下文
        pos = min((text.lower().find(w) for w in q if text.lower().find(w) >= 0), default=0)
        snippet = text[max(0, pos - 160): pos + 420]
        print(f"[{rank}] score={score:.2f} {r['doc_id']} p.{r['page']} {r['title']}")
        print(f"    {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
