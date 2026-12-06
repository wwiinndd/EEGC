"""MCP stdio server (R80): initialize/tools list/tools call, read-only whitelist.

Runs the real server through ``subprocess`` + pipes so the transport, stdout
purity, size limits and exit codes are exercised exactly as an MCP client sees
them.  Run::

    PYTHONPATH=src ../.venv-analysis/bin/python tests/test_mcp.py
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.mcp_server import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    MAX_REQUEST_BYTES,
    MAX_TOOL_RESULT_BYTES,
    READ_ONLY_TOOL_NAMES,
    SERVER_NAME,
    TOOLS,
    ReadOnlyTools,
    _Server,
    _read_request,
    resolve_data_root,
)

DEMO_PACK_ID = "demo-pack"

WRITE_TOOL_NAMES = [
    "build", "apply", "import_asset", "import-asset", "export_asset",
    "export-asset", "delete_asset", "reset", "settings", "set_settings",
    "export_knowledge", "import_knowledge", "clear", "approve",
]


# --------------------------------------------------------------------------
# harness
# --------------------------------------------------------------------------
def _env() -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    # R80: read-only tools never consult a provider; strip every key source.
    for name in ("ASA_STUDIO_API_KEY", "DEEPSEEK_API_KEY", "ASA_STUDIO_CONFIG"):
        env.pop(name, None)
    return env


def _spawn(data_root: Path, *, cli: bool = False) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "asa.cli" if cli else "asa.mcp_server", "mcp"]
    if not cli:
        cmd = [sys.executable, "-m", "asa.mcp_server"]
    cmd += ["--data-root", str(data_root),
            "--config", str(Path(data_root) / "missing-config.json")]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=_env(), cwd=str(ROOT))


def _payload(requests) -> bytes:
    chunks = []
    for req in requests:
        if isinstance(req, (bytes, bytearray)):
            chunks.append(bytes(req))
        elif isinstance(req, str):
            chunks.append(req.encode("utf-8"))
        else:
            chunks.append(json.dumps(req, ensure_ascii=False).encode("utf-8"))
        chunks.append(b"\n")
    return b"".join(chunks)


def _run(data_root: Path, requests, *, cli: bool = False):
    proc = _spawn(data_root, cli=cli)
    out, err = proc.communicate(_payload(requests), timeout=120)
    lines = [line for line in out.splitlines() if line.strip()]
    responses = []
    for line in lines:
        try:
            responses.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, ValueError) as exc:  # pragma: no cover - failure path
            raise AssertionError(f"stdout line is not protocol JSON: {line[:200]!r} ({exc})")
    return proc.returncode, responses, out, err.decode("utf-8", "replace")


def _init() -> list[dict]:
    return [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "test-mcp", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]


def _by_id(responses, rid):
    for row in responses:
        if row.get("id") == rid:
            return row
    raise AssertionError(f"no response with id={rid}: {responses}")


def _tool_text(response) -> dict:
    assert "result" in response, response
    result = response["result"]
    assert result["content"] and result["content"][0]["type"] == "text", result
    return json.loads(result["content"][0]["text"])


def _write_demo_pack(knowledge_root: Path) -> None:
    """Write a tiny synthetic knowledge pack (legacy flat layout)."""
    pack = knowledge_root / "packs" / DEMO_PACK_ID
    pack.mkdir(parents=True)
    (pack / "pack.json").write_text(json.dumps({
        "schema": "asa.knowledge-pack/v1",
        "pack_id": DEMO_PACK_ID,
        "title": "Synthetic demo pack",
        "version": "1.0.0",
        "license": "CC0-1.0",
    }), encoding="utf-8")
    (pack / "evidence.jsonl").write_text(json.dumps({
        "id": "E-DEMO-001",
        "citation": "Demo et al. Example citation (2026).",
        "statement": "Abnormal EEG changes the band-power distribution.",
        "evidence_grade": "demo",
    }) + "\n", encoding="utf-8")
    (pack / "rules.jsonl").write_text(json.dumps({
        "id": "R-DEMO-001",
        "statement": "Use band power features with a non-linear classifier.",
        "primitives": ["bandpower5", "hgb"],
    }) + "\n", encoding="utf-8")


def _prepare_root(tmp: Path) -> Path:
    root = tmp / "data"
    _write_demo_pack(root / "knowledge")
    asset = root / "assets" / "demo-hgb"
    asset.mkdir(parents=True)
    (asset / "asset.json").write_text(json.dumps({
        "schema": "asa.asset/v1", "name": "demo-hgb", "version": "1.0.0",
        "asset_class": "full", "license": "CC-BY-4.0",
        "adaptation": {"kind": "none"},
        "validation": {"metrics": {"balanced_accuracy": 0.81, "auc": 0.88, "n": 24}},
    }), encoding="utf-8")
    return root


def _snapshot(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------
def test_initialize_and_tools_list():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        code, responses, out, err = _run(root, _init() + [
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
        ])
        assert code == 0, (code, err)
        init = _by_id(responses, 1)["result"]
        assert init["protocolVersion"] == "2025-06-18", init
        assert init["serverInfo"]["name"] == SERVER_NAME, init
        assert init["capabilities"]["tools"]["listChanged"] is False, init
        assert set(init) == {"protocolVersion", "capabilities", "serverInfo",
                             "instructions"}, set(init)

        listed = _by_id(responses, 2)["result"]["tools"]
        names = [t["name"] for t in listed]
        assert set(names) == READ_ONLY_TOOL_NAMES == {
            "knowledge_search", "knowledge_get", "knowledge_list",
            "list_assets", "state"}, names
        assert len(names) == len(set(names)) == 5
        for tool in listed:
            assert tool["inputSchema"]["type"] == "object", tool
            assert tool["annotations"]["readOnlyHint"] is True, tool
            for bad in WRITE_TOOL_NAMES:
                assert bad not in tool["name"]
        assert _by_id(responses, 3)["result"] == {}
        # notifications get no response: exactly 4 responses for 5 requests.
        assert len(responses) == 3, responses
        print("initialize/tools list ok:", names)


def test_protocol_version_negotiation():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "id": 2, "method": "initialize",
             "params": {"protocolVersion": "1999-01-01"}},
            {"jsonrpc": "2.0", "id": 3, "method": "initialize"},
        ]
        code, responses, out, err = _run(root, requests)
        assert code == 0, (code, err)
        assert _by_id(responses, 1)["result"]["protocolVersion"] == "2024-11-05"
        assert _by_id(responses, 2)["result"]["protocolVersion"] == "2024-11-05"
        assert _by_id(responses, 3)["result"]["protocolVersion"] == "2024-11-05"
        print("protocol negotiation ok")


def test_knowledge_tools():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        requests = _init() + [
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call",
             "params": {"name": "knowledge_search",
                        "arguments": {"query": "abnormal band power", "top_k": 2}}},
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call",
             "params": {"name": "knowledge_list",
                        "arguments": {"kind": "evidence", "limit": 3}}},
            {"jsonrpc": "2.0", "id": 12, "method": "tools/call",
             "params": {"name": "knowledge_get",
                        "arguments": {"id": "E-DEMO-001"}}},
            {"jsonrpc": "2.0", "id": 13, "method": "tools/call",
             "params": {"name": "knowledge_get",
                        "arguments": {"id": "no-such-entry"}}},
        ]
        code, responses, out, err = _run(root, requests)
        assert code == 0, (code, err)
        search = _by_id(responses, 10)["result"]
        assert search["isError"] is False
        hits = _tool_text(_by_id(responses, 10))["results"]
        assert 1 <= len(hits) <= 2
        assert hits[0]["pack"] == DEMO_PACK_ID
        assert {"id", "kind", "citation", "statement", "grade", "pack"} <= set(hits[0])
        listed = _tool_text(_by_id(responses, 11))["results"]
        assert 1 <= len(listed) <= 3 and all(r["kind"] == "evidence" for r in listed)
        entry = _tool_text(_by_id(responses, 12))["entry"]
        assert entry["id"] == "E-DEMO-001" and entry["_status"] == "approved"
        missing = _by_id(responses, 13)["result"]
        assert missing["isError"] is True, missing
        body = json.loads(missing["content"][0]["text"])
        assert body["ok"] is False and body["code"] == "F-040", body
        print("knowledge tools ok:", hits[0]["id"], "|", listed[0]["id"])


def test_assets_and_state():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        requests = _init() + [
            {"jsonrpc": "2.0", "id": 20, "method": "tools/call",
             "params": {"name": "list_assets", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 21, "method": "tools/call",
             "params": {"name": "state", "arguments": {}}},
        ]
        before = _snapshot(root)
        code, responses, out, err = _run(root, requests)
        assert code == 0, (code, err)
        assets = _tool_text(_by_id(responses, 20))
        assert assets["count"] == 1, assets
        row = assets["assets"][0]
        assert row["name"] == "demo-hgb" and row["ba"] == 0.81, row
        assert row["apply_modes"] == ["batch", "single", "segment"], row
        state = _tool_text(_by_id(responses, 21))
        assert state["schema"] == "asa.mcp_state/v1" and state["read_only"] is True
        assert state["data_root"] == str(root.resolve()) or \
            Path(state["data_root"]) == root.resolve(), state
        assert state["assets"]["count"] == 1, state
        assert state["knowledge"]["entry_count"] == 2, state
        assert [p["pack_id"] for p in state["knowledge"]["packs"]] == [DEMO_PACK_ID]
        assert set(state["server"]["tools"]) == READ_ONLY_TOOL_NAMES
        # R80: the read-only server must not write under the data root.
        assert _snapshot(root) == before, "MCP server wrote under the data root"
        print("list_assets/state ok:", row["name"], "| entries",
              state["knowledge"]["entry_count"])


def test_errors_and_write_rejection():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        requests = _init() + [
            {"jsonrpc": "2.0", "id": 30, "method": "tools/call",
             "params": {"name": "build", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 31, "method": "tools/call",
             "params": {"name": "settings", "arguments": {"x": 1}}},
            {"jsonrpc": "2.0", "id": 32, "method": "no/such/method"},
            {"jsonrpc": "2.0", "id": 33, "method": "tools/call",
             "params": {"name": "knowledge_search", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 34, "method": "tools/call",
             "params": {"name": "knowledge_search",
                        "arguments": {"query": "x", "top_k": 0}}},
            {"jsonrpc": "2.0", "id": 35, "method": "tools/call",
             "params": {"name": "knowledge_search",
                        "arguments": {"query": "x", "bogus": 1}}},
            {"jsonrpc": "2.0", "id": 36, "method": "tools/call",
             "params": {"name": "knowledge_search",
                        "arguments": {"query": 7}}},
            {"jsonrpc": "2.0", "id": 37, "method": "tools/call",
             "params": {"name": "state", "arguments": None}},
            {"jsonrpc": "2.0", "id": 38, "method": "tools/call",
             "params": {"arguments": {}}},
        ]
        code, responses, out, err = _run(root, requests)
        assert code == 0, (code, err)
        for rid in (30, 31):
            row = _by_id(responses, rid)
            assert row["error"]["code"] == -32602, row
            assert "read-only server" in row["error"]["message"], row
            assert set(row["error"]["data"]["allowed"]) == READ_ONLY_TOOL_NAMES
        assert _by_id(responses, 32)["error"]["code"] == -32601
        for rid in (33, 34, 35, 36, 38):
            assert _by_id(responses, rid)["error"]["code"] == -32602, _by_id(responses, rid)
        assert _by_id(responses, 37)["result"]["isError"] is False  # null arguments == {}
        print("error/write-rejection ok: build/settings rejected, 7 param errors")


def test_bad_json_and_oversized_line():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        oversized = b'{"jsonrpc":"2.0","id":50,"method":"ping","pad":"' + \
            b"x" * (MAX_REQUEST_BYTES + 1024) + b'"}'
        requests = _init() + [
            b"{not json",
            b"\xff\xfe\x00\x01",
            oversized,
            {"jsonrpc": "2.0", "id": 51, "method": "ping"},
            {"jsonrpc": "2.0", "id": 52, "method": "tools/list"},
        ]
        code, responses, out, err = _run(root, requests)
        assert code == 0, (code, err)
        parse_errors = [r for r in responses if r.get("id") is None
                        and r.get("error", {}).get("code") == -32700]
        invalid = [r for r in responses if r.get("id") is None
                   and r.get("error", {}).get("code") == -32600]
        assert len(parse_errors) == 2, responses
        assert len(invalid) == 1, responses
        assert str(MAX_REQUEST_BYTES) in invalid[0]["error"]["message"], invalid
        assert _by_id(responses, 51)["result"] == {}, "stream not aligned after oversize"
        assert len(_by_id(responses, 52)["result"]["tools"]) == 5
        print("bad JSON / oversized line ok: -32700 x2, -32600 x1, stream recovered")


def test_stdout_purity_and_eof():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        before = _snapshot(root)
        requests = _init() + [
            {"jsonrpc": "2.0", "id": 60, "method": "tools/call",
             "params": {"name": "state", "arguments": {}}},
        ]
        code, responses, out, err = _run(root, requests)
        assert code == 0, (code, err)  # stdin EOF closed by communicate -> clean exit
        raw_lines = [line for line in out.split(b"\n") if line.strip()]
        assert len(raw_lines) == len(responses) == 2, (len(raw_lines), responses)
        for raw in raw_lines:
            assert raw.startswith(b"{") and raw.endswith(b"}"), raw[:80]
            json.loads(raw.decode("utf-8"))  # already parsed, but keep the raw proof
        for row in responses:
            assert row["jsonrpc"] == "2.0" and "method" not in row, row
        assert "asa-mcp:" in err, err
        assert "read-only server" in err, err
        # diagnostics never land on stdout
        assert b"asa-mcp:" not in out, out
        assert _snapshot(root) == before
        print("stdout purity ok:", len(raw_lines), "JSON lines; stderr diagnostics:",
              err.strip().splitlines()[0][:80])


def test_cli_entry_and_unit_limits():
    with tempfile.TemporaryDirectory() as tmp:
        root = _prepare_root(Path(tmp))
        code, responses, out, err = _run(root, _init() + [
            {"jsonrpc": "2.0", "id": 70, "method": "tools/list"}], cli=True)
        assert code == 0, (code, err)
        assert _by_id(responses, 70)["result"]["tools"], responses
        print("asa mcp CLI entry ok")

        # unit-level limits without a subprocess
        assert _read_request(io.BytesIO(b'{"a":1}\n'))[0] == b'{"a":1}'
        body, oversized, recoverable = _read_request(
            io.BytesIO(b"x" * (MAX_REQUEST_BYTES + 1) + b"\n"))
        assert body is None and oversized and recoverable
        body, oversized, recoverable = _read_request(
            io.BytesIO(b"x" * (12 * 1024 * 1024)))
        assert body is None and oversized and not recoverable
        big = "x" * (MAX_TOOL_RESULT_BYTES + 1)
        result = _Server._tool_content(big)  # type: ignore[arg-type]
        assert result["isError"] is True
        assert len(result["content"][0]["text"].encode("utf-8")) < 1024

        stdout = io.BytesIO()
        server = _Server(ReadOnlyTools(root), stdout, io.StringIO())
        server.send({"jsonrpc": "2.0", "id": 71, "result": {"pad": "x" * (1 << 21)}})
        row = json.loads(stdout.getvalue().decode("utf-8"))
        assert row["error"]["code"] == -32603, row
        print("limits ok: request/result/response caps")

        # every advertised tool is callable in-process (empty data root is fine)
        tools = ReadOnlyTools(root)
        assert tools.call("knowledge_list", {"limit": 1})["results"]
        assert tools.call("list_assets", {})["count"] == 1
        assert tools.call("state", {})["read_only"] is True
        for name in WRITE_TOOL_NAMES:
            try:
                tools.call(name, {})
            except Exception as exc:  # _UnknownTool
                assert type(exc).__name__ == "_UnknownTool", (name, exc)
            else:  # pragma: no cover
                raise AssertionError(f"write tool callable: {name}")

        # config/data-root resolution (no config file -> HOME default)
        assert resolve_data_root(str(root)) == root
        assert resolve_data_root(None, root / "missing.json") == DEFAULT_DATA_ROOT
        missing = root / "cfg.json"
        missing.write_text(json.dumps({"data_root": str(root)}), encoding="utf-8")
        assert resolve_data_root(None, missing) == root
        print("resolution ok:", DEFAULT_DATA_ROOT)


def main() -> int:
    for test in (
        test_initialize_and_tools_list,
        test_protocol_version_negotiation,
        test_knowledge_tools,
        test_assets_and_state,
        test_errors_and_write_rejection,
        test_bad_json_and_oversized_line,
        test_stdout_purity_and_eof,
        test_cli_entry_and_unit_limits,
    ):
        test()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
