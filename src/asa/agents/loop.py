"""AgentLoop / AgentRunner pattern (nanobot-inspired, single process).

The loop owns a ``MessageBus`` and a worker thread.  A flow-level cancel must be
able to stop every session: ``stop()`` drains pending requests with a
``FLOW_CANCELLED`` error, asks the worker to exit and joins it.  In-flight model
calls cannot be interrupted (the provider is synchronous), but no new request is
accepted after cancellation.
"""
from __future__ import annotations

import threading
from concurrent.futures import Future

from ..core.errors import AsaError
from .bus import Message, MessageBus


class AgentRunner:
    def __init__(self, session, tools=None, executor=None):
        self.session = session
        self.tools = tools
        self.executor = executor

    def run(self, payload: dict, validator=None, **kwargs) -> dict:
        if self.tools is not None:
            return self.session.ask_loop(payload, self.tools.definitions(self.session.role),
                                         self.executor, validator=validator, **kwargs)
        return self.session.ask(payload, validator=validator, **kwargs)


class AgentLoop:
    """Consumes one request at a time, runs the model/tool loop, returns result."""

    def __init__(self, session, tools=None, executor=None):
        self.session = session
        self.runner = AgentRunner(session, tools, executor)
        self.bus = MessageBus()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._work, name=f"asa-agent-{session.role}", daemon=True)
        self._thread.start()

    # -- worker ----------------------------------------------------
    def _work(self) -> None:
        while not self._stop.is_set():
            msg = self.bus.recv(timeout=0.2)
            if msg is None:
                continue
            payload, validator, fut = msg.payload["payload"], msg.payload["validator"], msg.meta["future"]
            kwargs = msg.payload.get("kwargs") or {}
            try:
                fut.set_result(self.runner.run(payload, validator, **kwargs))
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)

    # -- public ----------------------------------------------------
    @property
    def alive(self) -> bool:
        return self._thread.is_alive() and not self._stop.is_set()

    def submit(self, payload: dict, validator=None, **kwargs) -> dict:
        if self._stop.is_set():
            raise AsaError("F-321", f"agent session {self.session.role} is stopped")
        fut: Future = Future()
        self.bus.send(Message("request", {"payload": payload, "validator": validator, "kwargs": kwargs},
                              {"future": fut}))
        return fut.result()

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        # Fail everything still queued so callers never hang.
        while True:
            msg = self.bus.recv()
            if msg is None:
                break
            fut = msg.meta.get("future")
            if fut is not None and not fut.done():
                fut.set_exception(AsaError("F-321", f"agent session {self.session.role} cancelled"))
        self._thread.join(timeout=2)
