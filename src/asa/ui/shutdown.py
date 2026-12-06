"""Window-close guard: cancel the running job or keep waiting (R96.2; t11).

The pywebview shell calls :func:`closing_guard` from the window ``closing``
event.  A running job (or a pending approval) must not disappear silently: the
user is asked to either cancel-and-exit (the normal shutdown path performs
cancel -> interrupted -> R96 cleanup) or keep waiting (the close is cancelled).
"""
from __future__ import annotations

CLOSE_TITLE = "任务正在运行"
CLOSE_MESSAGE = (
    "有任务正在运行或等待批准。\n\n"
    "选择“是”：取消任务并退出；未导出的产物会被清理（已导出的文件保留）。\n"
    "选择“否”：继续等待，窗口保持打开。"
)


def job_active(state: dict | None) -> bool:
    if not state:
        return False
    return state.get("status") == "running" or bool(state.get("pending_approval"))


def _ask_with_window(window, title: str, message: str) -> bool:
    if window is None:
        raise RuntimeError("no window available for the close prompt")
    if hasattr(window, "create_confirmation_dialog"):
        return bool(window.create_confirmation_dialog(title, message))
    raise RuntimeError("this window backend cannot show a confirmation dialog")


def closing_guard(service, window=None, ask=None) -> bool:
    """Return True when the window may close, False to keep waiting."""
    state = service.state() if hasattr(service, "state") else None
    if not job_active(state):
        return True
    question = ask or (lambda title, message: _ask_with_window(window, title, message))
    try:
        approved = bool(question(CLOSE_TITLE, CLOSE_MESSAGE))
    except Exception:  # noqa: BLE001 - never close silently when the prompt fails
        return False
    if not approved:
        return False
    service.close()
    return True
