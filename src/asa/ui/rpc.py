"""Single source of truth for UI RPC parameter mapping (T7).

Both transports — the dev HTTP server (``ui/server.py``) and the pywebview
``js_api`` bridge (``ui/api.py``) — resolve a method name + JSON payload through
:data:`RPC_SPEC` / :func:`dispatch`.  Adding or changing a UI-facing service RPC
therefore touches exactly one place, and a scalar-parameter service method
(``inspect(path)``, ``decide_approval(approved, question, abandon)``) can never
be called with the whole payload dict as its first positional argument.

Every entry was audited against ``src/asa/ui/web/app.js`` ``call("<name>")``
sites; ``tests/test_ui_desktop.py`` asserts the two sets stay identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RpcSpec:
    """One UI RPC: the adapter receives ``(service, payload)``.

    ``payload=False`` marks a read-only method with no arguments; they are
    reachable through both ``GET /api/<name>`` and ``POST /api/<name>``.
    """

    adapter: Callable[[Any, Any], Any]
    payload: bool = True


def _dict_method(name: str) -> Callable[[Any, Any], Any]:
    """Service methods whose single argument is the request dict."""

    def call(service, payload):
        return getattr(service, name)(payload or {})

    call.__name__ = name
    return call


def _no_payload(name: str) -> Callable[[Any, Any], Any]:
    """Read-only service methods (state/list_*/reports/settings reader)."""

    def call(service, payload):  # noqa: ARG001 - payload intentionally ignored
        return getattr(service, name)()

    call.__name__ = name
    return call


def _inspect(service, payload):
    """``inspect(path: str)`` — never pass the dict through (F2)."""
    path = ""
    if isinstance(payload, dict):
        path = payload.get("path") or ""
    elif payload not in (None, ""):
        path = payload
    return service.inspect(str(path))


def _decide_approval(service, payload):
    """``decide_approval(approved, question=None, abandon=False)`` (F1).

    A dict payload is unpacked by keyword; a bare boolean keeps the legacy
    pywebview shape working.
    """
    if not isinstance(payload, dict):
        payload = {"approved": bool(payload)}
    return service.decide_approval(
        bool(payload.get("approved")),
        question=payload.get("question"),
        abandon=bool(payload.get("abandon")),
    )


# Read-only RPCs (GET-readable; POST also accepted).
_NO_PAYLOAD = (
    "state",
    "get_settings",
    "list_assets",
    "list_imports",
    "check_imports",
    "list_flows",
    "storage_report",
    "lifecycle_status",
    "recovery_report",
    "list_knowledge_packs",
)

# RPCs whose single service argument is the request dict.
_DICT_PAYLOAD = (
    "build",
    "build_preprocessed",
    "apply",
    "only_preprocess",
    "inspect_windows",
    "asset_detail",
    "export_asset",
    "import_asset",
    "delete_asset",
    "export_preprocess_and_reset",
    "import_data",
    "preprocess_import",
    "validate_preprocessed",
    "cancel_build",
    "choose_path",
    "save_settings",
    "set_storage_limit",
    "adopt_storage_max",
    "clear_storage",
    "reset_flow",
    "reset_preview",
    "cleanup_apply_outputs",
    "export_knowledge_pack",
    "import_knowledge_pack",
)

RPC_SPEC: dict[str, RpcSpec] = {}
for _name in _NO_PAYLOAD:
    RPC_SPEC[_name] = RpcSpec(_no_payload(_name), payload=False)
for _name in _DICT_PAYLOAD:
    RPC_SPEC[_name] = RpcSpec(_dict_method(_name), payload=True)

# Scalar-parameter methods get explicit adapters (F1/F2).
RPC_SPEC["inspect"] = RpcSpec(_inspect, payload=True)
RPC_SPEC["decide_approval"] = RpcSpec(_decide_approval, payload=True)


def method_names() -> tuple[str, ...]:
    """All UI RPC names, sorted (used by the anti-drift test)."""
    return tuple(sorted(RPC_SPEC))


def is_read_only(name: str) -> bool:
    spec = RPC_SPEC.get(name)
    return bool(spec is not None and not spec.payload)


def dispatch(service, name: str, payload: Any = None) -> Any:
    """Resolve one UI RPC through the shared spec.

    ``KeyError`` for unknown/private names (the HTTP handler maps that to 404).
    """
    if name.startswith("_"):
        raise KeyError(name)
    spec = RPC_SPEC.get(name)
    if spec is None:
        raise KeyError(name)
    return spec.adapter(service, payload)
