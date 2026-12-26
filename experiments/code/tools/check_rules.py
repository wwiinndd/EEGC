#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_rules.py — 校验 AB-R 规则库（prior_rules/v1）。

检查：schema、唯一 id、provenance 非空、params.source ∈ {prior,prior_range}、
prior_range 必须有 allowed_range、禁止 derived、applies_when 非空。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    path = Path(args.rules)
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: 无法解析 YAML: {exc}", file=sys.stderr)
        return 2
    schema = json.loads((ROOT / "schemas" / "prior_rules.schema.json").read_text(encoding="utf-8"))
    errors = [f"{list(e.absolute_path)}: {e.message}" for e in Draft202012Validator(schema).iter_errors(doc)]

    rules = doc.get("rules", []) if isinstance(doc, dict) else []
    ids = set()
    for rule in rules:
        rid = rule.get("id")
        if rid in ids:
            errors.append(f"{rid}: duplicate id")
        ids.add(rid)
        for name, spec in (rule.get("params") or {}).items():
            source = spec.get("source")
            if source == "derived":
                errors.append(f"{rid}.{name}: source=derived 非法")
            if source == "prior_range" and not spec.get("allowed_range"):
                errors.append(f"{rid}.{name}: prior_range 缺 allowed_range")
        if not rule.get("applies_when"):
            errors.append(f"{rid}: applies_when 为空")

    report = {
        "schema": "rules_validation/v1",
        "rules_path": str(path),
        "n_rules": len(rules),
        "ids": sorted(ids),
        "ok": not errors,
        "errors": errors,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if errors:
        print("FAIL")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"PASS: {len(rules)} rules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
