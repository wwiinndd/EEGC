"""Read-only MCP server over stdio (R80).

Implements the Model Context Protocol JSON-RPC 2.0 surface used by external
clients — ``initialize``, ``tools/list``, ``tools/call`` (plus ``ping``) — with a
**strictly read-only** tool whitelist:

``knowledge_search`` / ``knowledge_get`` / ``knowledge_list`` / ``list_assets`` /
``state``.

Design rules (see ``docs/mcp-scope.md``):

* stdout carries protocol JSON only; every diagnostic goes to stderr;
* nothing is ever written under the data root (the server opens read-only files);
* a single request line is capped at :data:`MAX_REQUEST_BYTES` (1 MiB) and
  responses at :data:`MAX_RESPONSE_BYTES`; an overlong line is drained and
  answered with a JSON-RPC error instead of killing the process;
* malformed JSON / invalid requests produce standard JSON-RPC errors
  (``-32700``/``-32600``/``-32601``/``-32602``/``-32603``) and the loop continues;
* stdin EOF is a clean shutdown (exit code ``0``); an unrecoverable stream
  (line exceeding the drain cap) exits ``2``.

Entry points::

    asa mcp [--data-root DIR] [--config FILE] [--knowledge-root DIR]
    python -m asa.mcp_server [--data-root DIR] [--config FILE] [--knowledge-root DIR]

The read-only tools never touch a provider: no API key is required.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from .core.errors import AsaError

SERVER_NAME = "asa-studio"
SERVER_VERSION = "0.1.0"
#: Default negotiated when the client asks for an unknown revision.
PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
INSTRUCTIONS = (
    "ASA Studio read-only MCP server. Only curated-knowledge lookup and "
    "asset/state inspection are exposed; build/apply/import/delete/export/"
    "settings are intentionally absent and rejected. Responses are JSON text."
)

MAX_REQUEST_BYTES = 1 << 20          # 1 MiB per request line
MAX_RESPONSE_BYTES = 1 << 20         # 1 MiB per protocol response
MAX_TOOL_RESULT_BYTES = 512 << 10    # 512 KiB per tools/call text payload
MAX_DRAIN_BYTES = 8 << 20            # reject the stream beyond this oversized line

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "asa-studio-v2" / "config.json"
DEFAULT_DATA_ROOT = Path.home() / "ASAStudio"

#: JSON-RPC 2.0 / MCP error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_JSON = dict[str, Any]


# --------------------------------------------------------------------------
# tool catalog (read-only whitelist)
# --------------------------------------------------------------------------
def _prop(kind: str, description: str, **extra) -> _JSON:
    out: _JSON = {"type": kind, "description": description}
    out.update(extra)
    return out


TOOLS: list[dict] = [
    {
        "name": "knowledge_search",
        "description": ("Search curated evidence/rules in <data-root>/knowledge by "
                        "keywords (no RAG, no network)."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": _prop("string", "Keyword query; empty returns the first entries."),
                "top_k": _prop("integer", "Maximum hits (1-50, default 8).",
                               minimum=1, maximum=50),
                "kind": _prop("string", "Optional entry kind filter (evidence|rule|...)."),
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "knowledge_get",
        "description": "Get one curated knowledge entry by id (approved entries only).",
        "inputSchema": {
            "type": "object",
            "properties": {"id": _prop("string", "Knowledge entry id, e.g. E-... or R-...")},
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "knowledge_list",
        "description": "List curated knowledge entries (approved only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": _prop("string", "Optional entry kind filter."),
                "limit": _prop("integer", "Maximum entries (1-200, default 50).",
                               minimum=1, maximum=200),
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "list_assets",
        "description": "List assets under <data-root>/assets (asset.json metadata only).",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "state",
        "description": ("Read-only process/data-root snapshot: paths, asset and "
                        "knowledge-pack counts, protocol version, uptime."),
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
]

READ_ONLY_TOOL_NAMES = frozenset(t["name"] for t in TOOLS)
_TOOL_BY_NAME = {t["name"]: t for t in TOOLS}


def tool_names() -> list[str]:
    return list(READ_ONLY_TOOL_NAMES)


# --------------------------------------------------------------------------
# configuration resolution
# --------------------------------------------------------------------------
def _load_config(config_path: str | Path | None) -> dict:
    path = Path(config_path) if config_path else Path(
        os.environ.get("ASA_STUDIO_CONFIG") or DEFAULT_CONFIG_PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_data_root(explicit: str | Path | None = None,
                      config_path: str | Path | None = None) -> Path:
    """Explicit ``--data-root`` > config ``data_root`` > ``~/ASAStudio``."""
    if explicit:
        return Path(explicit).expanduser()
    configured = _load_config(config_path).get("data_root")
    if configured:
        return Path(str(configured)).expanduser()
    return DEFAULT_DATA_ROOT


def resolve_knowledge_root(data_root: Path, explicit: str | Path | None = None) -> Path:
    return Path(explicit).expanduser() if explicit else Path(data_root) / "knowledge"


# --------------------------------------------------------------------------
# read-only tool implementation
# --------------------------------------------------------------------------
def _entry_brief(entry: dict) -> dict:
    """Same shape the in-app agent tools return (R32)."""
    return {
        "id": entry.get("id"),
        "kind": entry.get("_kind"),
        "citation": entry.get("citation"),
        "statement": entry.get("statement"),
        "grade": entry.get("evidence_grade"),
        "pack": entry.get("_pack"),
    }


def _dir_size(path: Path) -> tuple[int, int]:
    total = files = 0
    for f in path.rglob("*"):
        if f.is_file() and not f.is_symlink():
            try:
                total += f.stat().st_size
                files += 1
            except OSError:
                continue
    return total, files


class ReadOnlyTools:
    """Whitelisted, side-effect-free tools bound to one data root."""

    def __init__(self, data_root: str | Path, knowledge_root: str | Path | None = None):
        self.data_root = Path(data_root).expanduser()
        self.knowledge_root = Path(knowledge_root).expanduser() if knowledge_root \
            else self.data_root / "knowledge"
        self.started_at = _monotonic()

    # -- helpers -----------------------------------------------------
    def _knowledge(self):
        from .core.knowledge import KnowledgeBase

        return KnowledgeBase.from_dir(self.knowledge_root)

    def _validated(self, name: str, arguments: dict) -> dict:
        schema = _TOOL_BY_NAME[name]["inputSchema"]
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in arguments:
                raise _InvalidParams(f"{name}: missing required argument {key!r}")
        unknown = [k for k in arguments if k not in props]
        if unknown:
            raise _InvalidParams(f"{name}: unknown argument(s): {', '.join(sorted(unknown))}")
        for key, value in arguments.items():
            spec = props[key]
            if spec.get("type") == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise _InvalidParams(f"{name}: argument {key!r} must be an integer")
                lo, hi = spec.get("minimum"), spec.get("maximum")
                if lo is not None and value < lo:
                    raise _InvalidParams(f"{name}: argument {key!r} must be >= {lo}")
                if hi is not None and value > hi:
                    raise _InvalidParams(f"{name}: argument {key!r} must be <= {hi}")
            elif spec.get("type") == "string":
                if not isinstance(value, str):
                    raise _InvalidParams(f"{name}: argument {key!r} must be a string")
        return arguments

    # -- tool entry --------------------------------------------------
    def call(self, name: str, arguments: dict) -> dict:
        if name not in READ_ONLY_TOOL_NAMES:
            raise _UnknownTool(name)
        args = self._validated(name, arguments)
        handler = getattr(self, f"_tool_{name}")
        return handler(args)

    # -- tools -------------------------------------------------------
    def _tool_knowledge_search(self, args: dict) -> dict:
        kb = self._knowledge()
        hits = kb.search(args["query"], top_k=int(args.get("top_k", 8)),
                         kind=args.get("kind"))
        return {"results": [_entry_brief(e) for e in hits]}

    def _tool_knowledge_get(self, args: dict) -> dict:
        kb = self._knowledge()
        entry = kb.get(args["id"])
        return {"entry": entry}

    def _tool_knowledge_list(self, args: dict) -> dict:
        kb = self._knowledge()
        rows = kb.list(kind=args.get("kind"), limit=int(args.get("limit", 50)))
        return {"results": [_entry_brief(e) for e in rows]}

    def _tool_list_assets(self, args: dict) -> dict:
        assets_dir = self.data_root / "assets"
        rows: list[dict] = []
        if assets_dir.is_dir():
            for d in sorted(assets_dir.iterdir()):
                f = d / "asset.json"
                if not f.exists():
                    continue
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(obj, dict):
                    continue
                metrics = (obj.get("validation") or {}).get("metrics") or {}
                adaptation = obj.get("adaptation") or {"kind": "none"}
                kind = adaptation.get("kind") or "none"
                feature_scope = (obj.get("method") or {}).get("feature_scope") or "unit"
                requires_batch = feature_scope == "batch" or                     bool(adaptation.get("requires_batch")) or \
                    kind in ("ea", "coral", "self_training") or kind != "none"
                rows.append({
                    "name": obj.get("name") or obj.get("asset_id") or d.name,
                    "version": obj.get("version"),
                    "asset_class": obj.get("asset_class") or "full",
                    "ba": metrics.get("balanced_accuracy"),
                    "auc": metrics.get("auc"),
                    "n": metrics.get("n"),
                    "license": obj.get("license"),
                    "adaptation": kind,
                    "requires_batch": requires_batch,
                    "feature_scope": feature_scope,
                    "apply_modes": ["batch"] if requires_batch
                    else ["batch", "single", "segment"],
                    "path": str(d),
                })
        return {"assets": rows, "count": len(rows)}

    def _tool_state(self, args: dict) -> dict:
        knowledge_root = self.knowledge_root
        packs: list[dict] = []
        entries = 0
        try:
            kb = self._knowledge()
            entries = len(kb.entries)
            packs = [{"pack_id": p.get("pack_id"), "layer": p.get("layer"),
                      "version": p.get("version"),
                      "counts": p.get("counts")}
                     for p in kb.packs]
        except (AsaError, OSError, ValueError):
            # A broken pack must not take the read-only server down.
            pass
        asset_count = 0
        assets_dir = self.data_root / "assets"
        if assets_dir.is_dir():
            asset_count = sum(1 for d in assets_dir.iterdir()
                              if (d / "asset.json").exists())
        return {
            "schema": "asa.mcp_state/v1",
            "read_only": True,
            "data_root": str(self.data_root),
            "paths": {
                "assets": str(assets_dir),
                "knowledge": str(knowledge_root),
                "runs": str(self.data_root / "runs"),
            },
            "assets": {"count": asset_count},
            "knowledge": {"entry_count": entries, "packs": packs},
            "server": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
                "protocol_version": PROTOCOL_VERSION,
                "tools": sorted(READ_ONLY_TOOL_NAMES),
                "uptime_s": round(_monotonic() - self.started_at, 3),
                "pid": os.getpid(),
            },
        }


class _InvalidParams(Exception):
    """Arguments do not match the tool schema (JSON-RPC -32602)."""


class _UnknownTool(Exception):
    """Tool is not on the read-only whitelist (JSON-RPC -32602)."""


def _monotonic() -> float:
    import time

    return time.monotonic()


# --------------------------------------------------------------------------
# JSON-RPC plumbing
# --------------------------------------------------------------------------
class _Server:
    def __init__(self, tools: ReadOnlyTools, stdout: BinaryIO, stderr: TextIO):
        self.tools = tools
        self.stdout = stdout
        self.stderr = stderr

    # -- output ------------------------------------------------------
    def log(self, message: str) -> None:
        print(f"asa-mcp: {message}", file=self.stderr, flush=True)

    def send(self, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_RESPONSE_BYTES:
            payload = {
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "error": {"code": INTERNAL_ERROR,
                          "message": f"response exceeds {MAX_RESPONSE_BYTES} bytes"},
            }
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.stdout.write(data + b"\n")
        self.stdout.flush()

    def send_error(self, request_id, code: int, message: str, data=None) -> None:
        error = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        self.send({"jsonrpc": "2.0", "id": request_id, "error": error})

    def send_result(self, request_id, result: dict) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    # -- dispatch ----------------------------------------------------
    def handle_message(self, msg: Any) -> None:
        if not isinstance(msg, dict):
            self.send_error(None, INVALID_REQUEST, "request must be a JSON object")
            return
        is_notification = "id" not in msg
        request_id = msg.get("id")
        if is_notification and msg.get("method") == "notifications/initialized":
            self.log("client initialized")
            return
        if msg.get("jsonrpc") != "2.0":
            if not is_notification:
                self.send_error(request_id, INVALID_REQUEST,
                                'jsonrpc must be "2.0"')
            return
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            if not is_notification:
                self.send_error(request_id, INVALID_REQUEST, "method must be a string")
            return
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            if not is_notification:
                self.send_error(request_id, INVALID_PARAMS, "params must be an object")
            return
        handler = {
            "initialize": self._initialize,
            "ping": self._ping,
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
        }.get(method)
        if handler is None:
            if not is_notification:
                self.send_error(request_id, METHOD_NOT_FOUND,
                                f"method not found: {method}")
            return
        try:
            result = handler(params)
        except _InvalidParams as exc:
            if not is_notification:
                self.send_error(request_id, INVALID_PARAMS, str(exc))
            return
        except _UnknownTool as exc:
            if not is_notification:
                self.send_error(
                    request_id, INVALID_PARAMS,
                    f"tool not exposed by this read-only server: {exc}",
                    data={"allowed": sorted(READ_ONLY_TOOL_NAMES)})
            return
        except AsaError as exc:
            if not is_notification:
                self.send_error(request_id, INTERNAL_ERROR, exc.message,
                                data={"code": exc.code, "detail": exc.detail})
            return
        except Exception as exc:  # noqa: BLE001 - one bad request must not kill the loop
            self.log(f"internal error in {method}: {exc!r}")
            if not is_notification:
                self.send_error(request_id, INTERNAL_ERROR, f"internal error: {exc}")
            return
        if not is_notification:
            self.send_result(request_id, result)

    # -- methods -----------------------------------------------------
    def _initialize(self, params: dict) -> dict:
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else PROTOCOL_VERSION
        client = params.get("clientInfo") or {}
        if isinstance(client, dict) and client.get("name"):
            self.log(f"initialize from {client.get('name')} "
                     f"{client.get('version') or ''}".rstrip())
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        }

    def _ping(self, params: dict) -> dict:
        return {}

    def _tools_list(self, params: dict) -> dict:
        return {"tools": TOOLS}

    def _tools_call(self, params: dict) -> dict:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise _InvalidParams("tools/call: 'name' must be a non-empty string")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise _InvalidParams("tools/call: 'arguments' must be an object")
        name = name.strip()
        try:
            result = self.tools.call(name, arguments)
        except (_UnknownTool, _InvalidParams):
            raise
        except AsaError as exc:
            return self._tool_error({"ok": False, "code": exc.code,
                                     "message": exc.message, "detail": exc.detail})
        except Exception as exc:  # noqa: BLE001 - report as tool error, keep serving
            self.log(f"tool {name} failed: {exc!r}")
            return self._tool_error({"ok": False, "code": "F-000",
                                     "message": f"{type(exc).__name__}: {exc}"})
        text = json.dumps(result, ensure_ascii=False)
        return self._tool_content(text)

    @staticmethod
    def _tool_content(text: str, *, is_error: bool = False) -> dict:
        size = len(text.encode("utf-8"))
        if size > MAX_TOOL_RESULT_BYTES:
            text = json.dumps({"ok": False, "code": "F-000",
                               "message": (f"tool result too large: {size} bytes "
                                           f"> {MAX_TOOL_RESULT_BYTES}")},
                              ensure_ascii=False)
            is_error = True
        return {"content": [{"type": "text", "text": text}], "isError": is_error}

    @classmethod
    def _tool_error(cls, payload: dict) -> dict:
        return cls._tool_content(json.dumps(payload, ensure_ascii=False), is_error=True)


# --------------------------------------------------------------------------
# stdio loop
# --------------------------------------------------------------------------
def _read_request(stream: BinaryIO) -> tuple[bytes | None, bool, bool]:
    """Read one line.

    Returns ``(body, oversized, recoverable)``:
    * ``body`` is the line without the trailing newline (``None`` on EOF/oversized);
    * ``oversized`` marks a line over :data:`MAX_REQUEST_BYTES`;
    * ``recoverable`` is ``False`` when the oversized remainder exceeded the
      drain cap (the stream is then unusable).
    """
    raw = stream.readline(MAX_REQUEST_BYTES + 2)
    if not raw:
        return None, False, True
    body = raw[:-1] if raw.endswith(b"\n") else raw
    if len(body) <= MAX_REQUEST_BYTES and raw.endswith(b"\n"):
        return body, False, True
    if len(body) <= MAX_REQUEST_BYTES:
        # EOF-terminated final line without a newline.
        return body, False, True
    # Oversized: drain the remainder of the line so the next request stays aligned.
    if not raw.endswith(b"\n"):
        drained = 0
        while True:
            chunk = stream.readline(MAX_REQUEST_BYTES + 2)
            if not chunk:
                break
            drained += len(chunk)
            if chunk.endswith(b"\n"):
                break
            if drained > MAX_DRAIN_BYTES:
                return None, True, False
        if drained > MAX_DRAIN_BYTES:
            return None, True, False
    return None, True, True


def serve(*, data_root: str | Path | None = None,
          config_path: str | Path | None = None,
          knowledge_root: str | Path | None = None,
          stdin: BinaryIO | None = None,
          stdout: BinaryIO | None = None,
          stderr: TextIO | None = None) -> int:
    """Run the JSON-RPC loop until stdin EOF; returns the process exit code."""
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    stderr = stderr or sys.stderr
    root = resolve_data_root(data_root, config_path)
    kb_root = resolve_knowledge_root(root, knowledge_root)
    server = _Server(ReadOnlyTools(root, kb_root), stdout, stderr)
    server.log(f"read-only server data_root={root} knowledge_root={kb_root} "
               f"tools={','.join(sorted(READ_ONLY_TOOL_NAMES))}")
    while True:
        line, oversized, recoverable = _read_request(stdin)
        if not oversized:
            if line is None:
                break
            if not line.strip():
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                server.log(f"parse error: {exc}")
                server.send_error(None, PARSE_ERROR, "parse error: invalid JSON")
                continue
            server.handle_message(msg)
            continue
        if not recoverable:
            server.send_error(None, INVALID_REQUEST,
                              f"request line exceeds {MAX_REQUEST_BYTES} bytes "
                              "and the drain cap; closing stream")
            server.log("oversized request exceeded the drain cap; exiting 2")
            return 2
        server.send_error(None, INVALID_REQUEST,
                          f"request line exceeds {MAX_REQUEST_BYTES} bytes")
    server.log("stdin EOF; shutting down")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asa mcp",
        description="Read-only MCP server (JSON-RPC 2.0 over stdio, R80).")
    parser.add_argument("--data-root", default=None,
                        help="data root (default: config data_root or ~/ASAStudio)")
    parser.add_argument("--config", default=None,
                        help="config.json path (default: ~/.config/asa-studio-v2/config.json)")
    parser.add_argument("--knowledge-root", default=None,
                        help="knowledge root (default: <data-root>/knowledge)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return serve(data_root=args.data_root, config_path=args.config,
                 knowledge_root=args.knowledge_root)


if __name__ == "__main__":
    raise SystemExit(main())
