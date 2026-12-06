"""Minimal message bus, inspired by nanobot's MessageBus."""
from __future__ import annotations

import queue
from dataclasses import dataclass, field


@dataclass
class Message:
    kind: str
    payload: dict
    meta: dict = field(default_factory=dict)


class MessageBus:
    def __init__(self):
        self.inbox: queue.Queue[Message] = queue.Queue()
        self.outbox: queue.Queue[Message] = queue.Queue()

    def send(self, msg: Message) -> None:
        self.inbox.put(msg)

    def recv(self, timeout: float | None = None) -> Message | None:
        try:
            return self.inbox.get(timeout=timeout) if timeout is not None else self.inbox.get_nowait()
        except queue.Empty:
            return None

    def publish(self, msg: Message) -> None:
        self.outbox.put(msg)

    def collect(self, timeout: float | None = None) -> Message | None:
        try:
            return self.outbox.get(timeout=timeout) if timeout is not None else self.outbox.get_nowait()
        except queue.Empty:
            return None
