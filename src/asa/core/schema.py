"""Minimal JSON-Schema (draft-07 subset) validator for the R68 schemas.

The project intentionally avoids a new dependency: the schemas under
``src/asa/schemas`` use only the keywords implemented here (type, required,
properties, additionalProperties, items, enum, minItems/maxItems, minLength).
Unknown keywords are ignored so the schema files stay standard JSON Schema.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"

_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def load_schema(name: str) -> dict:
    filename = name if name.endswith(".json") else f"{name}.schema.json"
    path = SCHEMA_DIR / filename
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:  # pragma: no cover - packaged installs ship the files
        raise FileNotFoundError(f"schema not found: {path}") from exc


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    cls = _TYPES.get(expected)
    return cls is not None and isinstance(value, cls)


def _errors(value: Any, schema: dict, path: str = "$") -> list[str]:
    out: list[str] = []
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(value, t) for t in types):
            out.append(f"{path}: expected {'|'.join(map(str, types))}, got {type(value).__name__}")
            return out
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, str):
        minimum = schema.get("minLength")
        if minimum is not None and len(value) < int(minimum):
            out.append(f"{path}: string shorter than minLength {minimum}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            out.append(f"{path}: {len(value)} items < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            out.append(f"{path}: {len(value)} items > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                out.extend(_errors(item, item_schema, f"{path}[{i}]"))
    if isinstance(value, dict):
        for key in schema.get("required") or []:
            if key not in value:
                out.append(f"{path}: missing required property {key!r}")
        properties = schema.get("properties") or {}
        for key, child in properties.items():
            if key in value and isinstance(child, dict):
                out.extend(_errors(value[key], child, f"{path}.{key}"))
        extra = schema.get("additionalProperties")
        if extra is False:
            for key in value:
                if key not in properties:
                    out.append(f"{path}: unexpected property {key!r}")
        elif isinstance(extra, dict):
            for key, child in value.items():
                if key not in properties:
                    out.extend(_errors(child, extra, f"{path}.{key}"))
    return out


def validate(instance: Any, schema: str | dict) -> list[str]:
    """Return a list of human-readable validation errors (empty = valid)."""
    doc = load_schema(schema) if isinstance(schema, str) else schema
    return _errors(instance, doc)


def validate_or_raise(instance: Any, schema: str | dict, *, name: str | None = None) -> None:
    errors = validate(instance, schema)
    if errors:
        label = name or (schema if isinstance(schema, str) else "schema")
        raise ValueError(f"{label}: " + "; ".join(errors[:5]))


def schema_names() -> list[str]:
    return sorted(p.name for p in SCHEMA_DIR.glob("*.schema.json"))
