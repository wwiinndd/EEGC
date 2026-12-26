#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_l_api.py — 臂 L v0：逐 trial 调 API，五档 confidence，落 predictions + sidecar。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

from subset_any import load_subset_any

LABELS = {"very_low": "very_low", "low": "low", "medium": "medium", "high": "high", "very_high": "very_high"}
MAP = {"very_low": 0.1, "low": 0.3, "medium": 0.5, "high": 0.7, "very_high": 0.9}
DEFAULT_LABELS = ["left_hand", "right_hand"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key
    p = Path.home() / ".dsh" / ".credentials.yaml"
    if p.is_file():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        key = (data.get("refs") or {}).get("DEEPSEEK_API_KEY")
        if key:
            return key
    raise SystemExit("缺 DEEPSEEK_API_KEY（env 或 ~/.dsh/.credentials.yaml refs）")


def call_api(key: str, model: str, base: str, system: str, user: str, retries: int = 1,
             max_tokens: int = 8000) -> tuple[dict, dict, str]:
    """返回 (解析后的 JSON, usage, 原始文本)。原始文本用于 calls.jsonl 的过程留痕。"""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": int(max_tokens),
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    last = None
    raw_text = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode())
            text = body["choices"][0]["message"]["content"].strip()
            raw_text = text
            if text.startswith("```"):
                text = text.strip("`").split("\n", 1)[-1]
            return json.loads(text), (body.get("usage") or {}), text
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(1.5)
    suffix = "" if raw_text is None else f"; raw={raw_text[:500]!r}"
    raise RuntimeError(f"API/parse failed: {last}{suffix}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", default=None,
                    help="subset manifest；未给 --truth-json 时必填")
    ap.add_argument("--truth-json", default=None,
                    help="seed_truth/v1 旁路：从 trial_id_to_label 取真值，跳过 load_subset_any")
    ap.add_argument("--prompt", default="dsh-env/prompts/l-direct.md")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="left_hand,right_hand", help="comma-separated label set")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--sample", default=None, help="l_sample/v1 JSON; 优先于 offset/limit")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="并发 API 调用数；默认 1")
    ap.add_argument("--max-tokens", type=int, default=8000,
                    help="单次调用输出上限；SEED 372 维时 8000 会被推理耗尽导致空 content")
    ap.add_argument("--anonymize-features", action="store_true",
                    help="§8.1.4 地板 B：用户消息里的特征名替换为 f01..fNN（不泄露通道/频带语义）")
    args = ap.parse_args(argv)

    t0 = time.time()
    if not args.truth_json and not args.manifest:
        raise SystemExit("缺 --manifest（未提供 --truth-json 时必填）")
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在：{out}")
    out.mkdir(parents=True, exist_ok=True)
    key = api_key()
    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    if not labels:
        raise SystemExit("--labels 为空")
    system = Path(args.prompt).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in Path(args.features).read_text(encoding="utf-8").splitlines() if line.strip()]
    sample_sha = None
    if args.sample:
        sample = json.loads(Path(args.sample).read_text(encoding="utf-8"))
        sample_sha = sha256_file(Path(args.sample))
        by_id = {r["trial_id"]: r for r in rows}
        missing = [tid for tid in sample["trial_ids"] if tid not in by_id]
        if missing:
            raise SystemExit(f"sample 中 {len(missing)} 个 trial 不在 features 中")
        rows = [by_id[tid] for tid in sample["trial_ids"]]
    else:
        rows = rows[args.offset:]
        if args.limit:
            rows = rows[: args.limit]

    if args.truth_json:
        truth_doc = json.loads(Path(args.truth_json).read_text(encoding="utf-8"))
        truth = {str(k): str(v) for k, v in (truth_doc.get("trial_id_to_label") or {}).items()}
    else:
        m, X, y_str, subjects, sessions, trial_ids, idx = load_subset_any(Path(args.manifest))
        truth = {str(tid): str(y_str[i]) for i, tid in enumerate(trial_ids)}

    # 过程留痕：系统提示原文快照 + 逐调用输入/输出记录（SUPV 可读；见 03-trace §4bis）
    prompt_text = system
    (out / "prompt.txt").write_text(prompt_text, encoding="utf-8")
    prompt_sha = sha256_bytes(prompt_text.encode("utf-8"))
    calls_path = out / "calls.jsonl"
    calls_path.write_text("", encoding="utf-8")
    calls_lock = threading.Lock()

    call_seq = {"n": 0}

    def record_call(row, user_text, ans, usage, response_text, error, started_iso, latency_ms):
        u = usage or {}
        with calls_lock:
            call_seq["n"] += 1
            seq = call_seq["n"] - 1
        rec = {
            "schema": "l_call/v1",
            # §4.9 兼容字段（直连管道 run 的例外口径见 03-trace §4.12）
            "kind": "llm_call",
            "call_class": "decision",
            "seq": seq,
            "at": started_iso,
            "trial_id": row["trial_id"],
            "subject_id": row["subject_id"],
            "session": row["session"],
            "started_at": started_iso,
            "latency_ms": round(latency_ms, 1),
            "model": args.model,
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "prompt_manifest": {
                "template_id": "l-direct",
                "blocks": [
                    {"block_id": "system", "kind": "template", "source": f"template:{Path(args.prompt).name}",
                     "block_sha256": prompt_sha},
                    {"block_id": "representation", "kind": "representation", "source": "item:representation",
                     "block_sha256": sha256_bytes(user_text.encode("utf-8"))},
                ],
            },
            "system_sha256": prompt_sha,
            "user_sha256": sha256_bytes(user_text.encode("utf-8")),
            "user_text": user_text,
            "response_text": response_text,
            "parsed": ans,
            "usage": {"prompt_tokens": int(u.get("prompt_tokens") or 0),
                      "completion_tokens": int(u.get("completion_tokens") or 0),
                      "total_tokens": int(u.get("total_tokens") or 0),
                      "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                      "cache_hit_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                      "raw": u},
            "tokens_unavailable": "per-block tokens 未计量（直连 API 不提供）；闭合规则不适用",
            "error": error,
        }
        with calls_lock:
            with open(calls_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def invoke(row):
        names = row["feature_names"]
        if args.anonymize_features:
            names = [f"f{i + 1:02d}" for i in range(len(names))]
        vals = row["features"]
        user = (
            f"trial_id: {row['trial_id']}\n"
            f"features ({len(names)}):\n" +
            "\n".join(f"- {name}: {v:.6f}" for name, v in zip(names, vals))
        )
        started = datetime.now(timezone.utc)
        t_call = time.perf_counter()
        ans, usage, text, error = None, {}, "", None
        try:
            ans, usage, text = call_api(key, args.model, args.base_url, system, user, max_tokens=args.max_tokens)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            ans = {"y_pred": None, "confidence_label": "very_low", "decided": False, "error": error}
        latency_ms = (time.perf_counter() - t_call) * 1000.0
        record_call(row, user, ans, usage, text, error, started.isoformat(), latency_ms)
        return {"ans": ans, "usage": usage, "error": error}

    live_path = out / "live_usage.jsonl"
    live_path.write_text("", encoding="utf-8")
    live_cum = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}

    def record_live(row, ans, usage):
        u = usage or {}
        live_cum["calls"] += 1
        live_cum["input_tokens"] += int(u.get("prompt_tokens") or 0)
        live_cum["output_tokens"] += int(u.get("completion_tokens") or 0)
        live_cum["cache_read_tokens"] += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        live_cum["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        live_cum["total_tokens"] += int(u.get("total_tokens") or 0)
        rec = {"n": live_cum["calls"], "trial_id": row["trial_id"], "elapsed_s": time.time() - t0, "usage": u, "cumulative": dict(live_cum)}
        with open(live_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    results = [None] * len(rows)
    if args.workers <= 1:
        for i, row in enumerate(rows):
            rec = invoke(row)
            results[i] = rec
            record_live(row, rec["ans"], rec["usage"])
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(invoke, row): i for i, row in enumerate(rows)}
            for fut in as_completed(futures):
                i = futures[fut]
                rec = fut.result()
                results[i] = rec
                record_live(rows[i], rec["ans"], rec["usage"])
    predictions, sidecar = [], []
    for n, (row, rec) in enumerate(zip(rows, results), 1):
        ans, usage = rec["ans"], rec["usage"]
        label = ans.get("confidence_label")
        if label not in LABELS:
            ans["parse_error"] = f"bad confidence_label={label!r}"
            label = "very_low"
        decided = bool(ans.get("decided", True))
        yp = ans.get("y_pred")
        if yp not in labels:
            if decided:
                ans["parse_error"] = f"bad y_pred={yp!r}"
            yp = None
            decided = False
        # 无 --truth-json 时保持原口径；旁路数据（如 SEED）的 session 可能不是数字开头，
        # 此时优先用 features 行自带的 recording_id。
        if args.truth_json and not str(row["session"])[:1].isdigit():
            recording_id = str(row.get("recording_id") or f"rec_{row['session']}")
        else:
            recording_id = f"rec{int(row['session'][0]) + 1:02d}"
        predictions.append({
            "trial_id": row["trial_id"],
            "subject_id": row["subject_id"],
            "session": row["session"],
            "recording_id": recording_id,
            "y_true": truth.get(row["trial_id"]),
            "y_pred": yp,
            "score": MAP[label] if decided else None,
            "confidence": MAP[label],
            "decided": decided,
            "arm_id": "L",
            "confidence_scale": "five_level_v1",
            "feature_table_sha256": sha256_file(Path(args.features)),
            "prompt_sha256": sha256_file(Path(args.prompt)),
        })
        sidecar.append({"trial_id": row["trial_id"], "confidence_label": label, "raw": ans, "usage": usage})
        if n % 10 == 0:
            print(f"  {n}/{len(rows)}")
        time.sleep(0.15)

    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in predictions:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    with open(out / "confidence_labels.jsonl", "w", encoding="utf-8") as fh:
        for s in sidecar:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    decided = [p for p in predictions if p["decided"] and p["y_pred"]]
    if decided:
        correct = sum(p["y_pred"] == p["y_true"] for p in decided)
        per_class = {}
        for cls in labels:
            rows_c = [p for p in decided if p["y_true"] == cls]
            per_class[cls] = (sum(p["y_pred"] == cls for p in rows_c) / len(rows_c)) if rows_c else None
        ba = sum(v for v in per_class.values() if v is not None) / sum(v is not None for v in per_class.values()) if per_class else None
        accuracy = correct / len(decided)
    else:
        ba = None
        accuracy = None
    usage_total = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}
    n_parse_failures = 0
    for srow in sidecar:
        u = srow.get("usage") or {}
        usage_total["input_tokens"] += int(u.get("prompt_tokens") or 0)
        usage_total["output_tokens"] += int(u.get("completion_tokens") or 0)
        usage_total["total_tokens"] += int(u.get("total_tokens") or 0)
        usage_total["cache_read_tokens"] += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        usage_total["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        if "error" in srow["raw"] or "parse_error" in srow["raw"]:
            n_parse_failures += 1
    metrics = {
        "arm_id": "L",
        "n": len(predictions),
        "n_api_calls": len(rows),
        "n_parse_failures": n_parse_failures,
        "wall_clock_s": time.time() - t0,
        "usage_total": usage_total,
        "sample_sha256": sample_sha,
        "n_decided": sum(p["decided"] for p in predictions),
        "balanced_accuracy_decided": ba,
        "accuracy_decided": accuracy,
        "coverage": sum(p["decided"] for p in predictions) / len(predictions) if predictions else 0.0,
        "confidence_scale": "five_level_v1",
        "confidence_mapping": MAP,
        "labels": labels,
        "model": args.model,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # 过程索引：SUPV / 分析者从这里进入，不用记每个臂的目录约定（03-trace §4bis）
    process = {
        "schema": "process/v1",
        "arm": "L",
        "run_dir": str(out),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": {"provider": "deepseek-official", "model": args.model, "temperature": 0,
                  "max_tokens": args.max_tokens},
        "inputs": {
            "features": args.features,
            "manifest": args.manifest,
            "truth_json": args.truth_json,
            "prompt_file": args.prompt,
            "prompt_sha256": prompt_sha,
            "prompt_text": "prompt.txt",
            "features_sha256": sha256_file(Path(args.features)),
            "anonymize_features": bool(args.anonymize_features),
        },
        "records": {
            "calls": "calls.jsonl",
            "predictions": "predictions.jsonl",
            "parsed_sidecar": "confidence_labels.jsonl",
            "live_usage": "live_usage.jsonl",
            "metrics": "metrics.json",
        },
        "n_calls": len(rows),
        "notes": [
            "calls.jsonl 逐调用记录 system/user/response 原文、usage、latency、error；2026-11-10 之前的旧 run 没有该文件",
            "user_text 里的特征名在 --anonymize-features 时已替换为 f01..fNN",
        ],
    }
    process.setdefault("labels", {"used_source": False, "used_target": 0, "used_target_unit": "none", "selection_used_target": False, "test_used_for_selection": False, "transductive_features": False, "note": "L：无训练；标签只评分"})
    (out / "process.json").write_text(json.dumps(process, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print(f"wrote {out}: n={len(predictions)} coverage={metrics['coverage']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
