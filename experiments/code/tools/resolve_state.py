#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""resolve_state.py — asset_bundle/v1 的确定性 hash 与校验（T-081）。

设计：notes/t020-t081-draft-2026-11-03.md
规范：schemas/asset_bundle.v1.schema.json

三个子命令：
  bundle    计算 bundle_hash（不做文件/父链校验）
  validate  schema + 路径 + sha256 +（--strict）review/父链/entrypoint
  state     对 components YAML 计算 state_hash（canonical JSON）

退出码：0 通过；1 校验失败；2 输入/环境错误。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    print("缺少 pyyaml（pyproject dependencies 已声明）", file=sys.stderr)
    raise SystemExit(2)

try:
    from jsonschema import Draft202012Validator
except ImportError:
    print("缺少 jsonschema（pyproject dependencies 已声明）", file=sys.stderr)
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "asset_bundle.v1.schema.json"

ASSET_HASH_KEYS = ("id", "type", "path", "sha256", "entrypoint", "license", "data_ids")


class ValidationError(Exception):
    pass


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def norm_sha(s: str) -> str:
    return s[7:] if s.startswith("sha256:") else s


def bundle_payload(data: dict) -> dict:
    """进入 hash 的规范 payload。不含 id/created_at/notes/reviewer/reviewed_at。"""
    assets = []
    for a in sorted(data["assets"], key=lambda x: x["id"]):
        item = {k: a[k] for k in ASSET_HASH_KEYS if k in a}
        item["sha256"] = norm_sha(item["sha256"])
        if "data_ids" in item:
            item["data_ids"] = sorted(set(item["data_ids"]))
        assets.append(item)
    parents = [
        {"id": p["id"], "hash": p["hash"]}
        for p in sorted(data.get("parent_bundles", []), key=lambda x: x["id"])
    ]
    return {
        "schema": data["schema"],
        "kind": data["kind"],
        "generated_by": data["generated_by"],
        "generation_phase": data["generation_phase"],
        "parent_bundles": parents,
        "source_refs": sorted(set(data.get("source_refs", []))),
        "data_scope": sorted(set(data.get("data_scope", []))),
        "assets": assets,
        "review": {"status": data["review"]["status"]},
    }


def bundle_hash(data: dict) -> str:
    return digest(bundle_payload(data))


def load_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(f"无法读取 YAML: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"manifest 顶层必须是映射: {path}")
    return data


def schema_errors(data: dict) -> list[str]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    return [
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    ]


def check_asset_files(data: dict, root: Path) -> list[str]:
    errors = []
    root = root.resolve()
    for a in data["assets"]:
        rel = Path(a["path"])
        if rel.is_absolute() or ".." in rel.parts:
            errors.append(f"asset {a['id']}: 禁止绝对路径或 ..：{a['path']}")
            continue
        p = (root / rel).resolve()
        if not p.is_relative_to(root):
            errors.append(f"asset {a['id']}: 路径越界：{a['path']}")
            continue
        if not p.is_file():
            errors.append(f"asset {a['id']}: 文件不存在：{a['path']}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != norm_sha(a["sha256"]):
            errors.append(f"asset {a['id']}: sha256 不符（声明 {norm_sha(a['sha256'])}，实际 {actual}）")
        if a["type"] in {"tool", "skill"}:
            ep = a.get("entrypoint")
            if not ep:
                errors.append(f"asset {a['id']}: {a['type']} 缺 entrypoint")
            else:
                ep_rel = Path(ep)
                if ep_rel.is_absolute() or ".." in ep_rel.parts:
                    errors.append(f"asset {a['id']}: entrypoint 禁止绝对路径或 ..：{ep}")
                elif not (root / ep_rel).resolve().is_file():
                    errors.append(f"asset {a['id']}: entrypoint 不存在：{ep}")
    # 唯一 id
    ids = [a["id"] for a in data["assets"]]
    dup = sorted({x for x in ids if ids.count(x) > 1})
    if dup:
        errors.append(f"assets.id 重复：{dup}")
    return errors


def load_bundle_index(bundles_dir: Path) -> dict[str, dict]:
    index = {}
    if not bundles_dir.is_dir():
        return index
    for p in sorted(bundles_dir.glob("*.y*ml")):
        try:
            d = load_yaml(p)
        except ValidationError:
            continue
        if d.get("schema") != "asset_bundle/v1":
            continue
        if d.get("id") in index:
            raise ValidationError(f"bundle id 重复：{d['id']}（{p}）")
        index[d["id"]] = d
    return index


def check_parents(data: dict, index: dict[str, dict], stack: list[str]) -> list[str]:
    errors = []
    bid = data["id"]
    if bid in stack:
        return [f"父链出现环：{' -> '.join(stack + [bid])}"]
    for ref in data.get("parent_bundles", []):
        pid = ref["id"]
        if pid not in index:
            errors.append(f"{bid}: 父 bundle 不存在：{pid}")
            continue
        parent = index[pid]
        ph = bundle_hash(parent)
        if ph != ref["hash"]:
            errors.append(f"{bid}: 父 {pid} hash 不符（声明 {ref['hash']}，实际 {ph}）")
        errors.extend(check_parents(parent, index, stack + [bid]))
    return errors


def validate(data: dict, *, root: Path, bundles_dir: Path, strict: bool) -> list[str]:
    errors = schema_errors(data)
    if errors:
        return errors
    errors.extend(check_asset_files(data, root))
    if strict:
        if data["review"]["status"] != "approved":
            errors.append(f"strict: review.status={data['review']['status']!r}，要求 approved")
        index = load_bundle_index(bundles_dir)
        errors.extend(check_parents(data, index, []))
    return errors


def cmd_bundle(args) -> int:
    data = load_yaml(Path(args.manifest))
    errors = schema_errors(data)
    if errors:
        for e in errors:
            print(f"❌ {e}", file=sys.stderr)
        return 1
    h = bundle_hash(data)
    if args.json:
        print(json.dumps({"id": data["id"], "hash": h, "payload": bundle_payload(data)},
                         ensure_ascii=False, indent=2))
    else:
        print(h)
    return 0


def cmd_validate(args) -> int:
    data = load_yaml(Path(args.manifest))
    errors = validate(data, root=Path(args.root), bundles_dir=Path(args.bundles_dir), strict=args.strict)
    h = bundle_hash(data) if not errors else None
    if args.json:
        print(json.dumps({"id": data.get("id"), "hash": h, "errors": errors,
                          "strict": args.strict, "usable": not errors}, ensure_ascii=False, indent=2))
    else:
        for e in errors:
            print(f"❌ {e}", file=sys.stderr)
        if not errors:
            print(f"PASS {data['id']} {h}" + ("（strict）" if args.strict else ""))
    return 0 if not errors else 1


def cmd_state(args) -> int:
    data = load_yaml(Path(args.components))
    h = digest(data)
    if args.json:
        print(json.dumps({"hash": h, "components": data}, ensure_ascii=False, indent=2))
    else:
        print(h)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="asset_bundle/v1 hash 与校验（T-081）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("bundle", help="计算 bundle_hash")
    p.add_argument("--manifest", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_bundle)

    p = sub.add_parser("validate", help="校验 manifest / 路径 / sha256 / 父链")
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--bundles-dir", default=str(ROOT / "assets" / "bundles"))
    p.add_argument("--strict", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("state", help="计算 components 的 state_hash")
    p.add_argument("--components", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_state)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except ValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"ERROR: 文件不存在：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
