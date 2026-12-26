#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""freeze_rules.py — 在独立 agent 审查通过后冻结 AB-R 候选。

门禁：
  1. rules.yaml 过 prior_rules.schema.json；
  2. review.json 过 rules_review.schema.json；
  3. review.rules_sha256 与 rules 文件一致；
  4. verdict=pass，所有 criteria=pass，findings 为空；
  5. 每条规则都被 review 覆盖。

通过后写冻结副本（frozen_at / review_status=approved / reviewed_by / hashes）+ freeze meta。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True)
    ap.add_argument("--review", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=None)
    args = ap.parse_args(argv)

    rules_path = Path(args.rules)
    review_path = Path(args.review)
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    errors = []
    for name, obj, schema_name in [
        ("rules", rules, "prior_rules.schema.json"),
        ("review", review, "rules_review.schema.json"),
    ]:
        schema = json.loads((ROOT / "schemas" / schema_name).read_text(encoding="utf-8"))
        errors += [f"{name}: {list(e.absolute_path)}: {e.message}" for e in Draft202012Validator(schema).iter_errors(obj)]

    rules_sha = sha256_file(rules_path)
    if review.get("rules_sha256") != rules_sha:
        errors.append("review.rules_sha256 与 rules 文件不一致")
    if review.get("verdict") != "pass":
        errors.append(f"review.verdict={review.get('verdict')}，必须 pass")
    if review.get("findings"):
        errors.append("review.findings 非空，不能冻结")
    criteria = review.get("criteria") or []
    if any(c.get("status") != "pass" for c in criteria):
        errors.append("review.criteria 存在 fail")
    rule_ids = [r.get("id") for r in rules.get("rules", [])]
    reviewed_ids = [c.get("id") for c in criteria]
    missing = [rid for rid in rule_ids if rid not in reviewed_ids]
    if missing:
        errors.append(f"review 未覆盖规则：{missing}")
    if not review.get("reviewer"):
        errors.append("review.reviewer 为空")

    if errors:
        print("FAIL")
        for e in errors:
            print(f"  - {e}")
        return 1

    now = datetime.now(timezone.utc).isoformat()
    frozen = dict(rules)
    frozen["frozen_at"] = now
    frozen["review_status"] = "approved"
    frozen["reviewed_by"] = review["reviewer"]
    frozen["review_round"] = review.get("round")
    frozen["review_sha256"] = sha256_file(review_path)
    frozen["rules_sha256"] = rules_sha

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True), encoding="utf-8")
    meta = {
        "schema": "rules_freeze/v1",
        "rules_source": str(rules_path),
        "rules_sha256": rules_sha,
        "review": {"path": str(review_path), "sha256": sha256_file(review_path), "reviewer": review["reviewer"], "round": review.get("round")},
        "frozen_path": str(out),
        "frozen_sha256": sha256_file(out),
        "frozen_at": now,
    }
    if args.meta:
        Path(args.meta).parent.mkdir(parents=True, exist_ok=True)
        Path(args.meta).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: frozen {len(rule_ids)} rules -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
