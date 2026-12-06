"""pywebview js_api bridge.

Every public method is generated from :mod:`asa.ui.rpc` so the desktop bridge
and the dev HTTP server share one parameter-mapping truth source (T7).  Do not
hand-write per-method payload unpacking here; add the RPC to ``RPC_SPEC``
instead.
"""
from __future__ import annotations

from .rpc import RPC_SPEC, dispatch, method_names


class Api:
    def __init__(self, service, window=None):
        # Keep the service private: pywebview 6 recursively introspects every
        # public attribute of js_api to build bridge stubs.  A public
        # ``service`` made it walk ``service.dialog_window.native`` (WebView2 COM
        # objects) off the UI thread on Windows, spamming COM errors and
        # recursing through the accessibility tree.
        self._service = service
        self._window = window


def _make_method(name: str):
    def method(self, payload=None):
        return dispatch(self._service, name, payload)

    method.__name__ = name
    method.__qualname__ = f"Api.{name}"
    method.__doc__ = f"RPC ``{name}`` via asa.ui.rpc.RPC_SPEC."
    return method


for _name in method_names():
    setattr(Api, _name, _make_method(_name))

#: Public method names exposed by the pywebview bridge (same set as RPC_SPEC).
API_METHODS = method_names()

__all__ = ["Api", "API_METHODS", "RPC_SPEC"]
