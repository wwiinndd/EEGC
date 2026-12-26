#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_corpus_index.py — 为 corpus/raw 的 PDF 建离线文本索引。

用途：G 阶段的 agent 团队只读 `AB-A0` 的离线索引（`21` §4），不联网。
本工具只做本地文本提取与分块，不调用模型、不联网。

输出（默认在 corpus/index/）：
  chunks.jsonl   每行 {chunk_id, doc_id, page, text, sha256}
  index_meta.json {built_at, n_docs, n_chunks, manifest_sha256, tool}

用法：
  python3 tools/build_corpus_index.py \
      --corpus corpus --out corpus/index
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

CHUNK_CHARS = 1200
OVERLAP = 200


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def extract_pages(pdf: Path) -> list[str]:
    """用 pdftotext 提取全文，按 form feed 分页。"""
    out = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [p.strip() for p in out.split("\f") if p.strip()]


def chunks_for_page(text: str) -> list[str]:
    if len(text) <= CHUNK_CHARS:
        return [text]
    out = []
    start = 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        out.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus", help="corpus 目录（含 manifest.yaml 与 raw/）")
    ap.add_argument("--out", default="corpus/index", help="索引输出目录")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    manifest_path = corpus / "manifest.yaml"
    if not manifest_path.exists():
        print(f"缺少 {manifest_path}", file=sys.stderr)
        return 2

    try:
        import yaml
    except ImportError:
        print("缺少 pyyaml（pyproject dependencies 已声明）", file=sys.stderr)
        return 2

    items = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or []
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in items:
        pdf = Path(item["pdf_path"])
        if not pdf.exists():
            print(f"⚠️ 跳过缺失 PDF: {pdf}", file=sys.stderr)
            continue
        pages = extract_pages(pdf)
        for page_no, page_text in enumerate(pages, start=1):
            for j, chunk in enumerate(chunks_for_page(page_text)):
                cid = f"{item['id']}-p{page_no:03d}-c{j:02d}"
                rows.append({
                    "chunk_id": cid,
                    "doc_id": item["id"],
                    "title": item["title"],
                    "page": page_no,
                    "text": chunk,
                    "sha256": sha256_text(chunk),
                })

    with (outdir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    meta = {
        "built_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_docs": len(items),
        "n_chunks": len(rows),
        "manifest_sha256": manifest_sha,
        "tool": "tools/build_corpus_index.py",
        "chunk_chars": CHUNK_CHARS,
        "overlap": OVERLAP,
    }
    (outdir / "index_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"docs={len(items)} chunks={len(rows)} -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
