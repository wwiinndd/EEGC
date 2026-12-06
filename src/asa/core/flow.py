"""Durable flow state (flow.json) and event ledger."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .errors import AsaError

TERMINAL = {"done", "failed", "aborted", "interrupted"}


class Flow:
    def __init__(self, root: str | Path, flow_id: str | None = None):
        self.root = Path(root)
        self.flow_id = flow_id or f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.data: dict = {
            "schema": "asa.flow/v1",
            "flow_id": self.flow_id,
            "phase": "created",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "counters": {},
            "events": [],
        }

    @property
    def dir(self) -> Path:
        return self.root / self.flow_id

    @property
    def flow_path(self) -> Path:
        return self.dir / "flow.json"

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.flow_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.flow_path)

    @classmethod
    def load(cls, flow_path: str | Path) -> "Flow":
        flow_path = Path(flow_path)
        obj = cls(flow_path.parent.parent, flow_id=flow_path.parent.name)
        obj.data = json.loads(flow_path.read_text(encoding="utf-8"))
        return obj

    def set_phase(self, phase: str) -> None:
        if self.data["phase"] in TERMINAL:
            raise AsaError("F-090", f"flow is terminal: {self.data['phase']}")
        self.data["phase"] = phase
        self.event("phase", phase=phase)
        self.save()
        if phase in TERMINAL:
            self._write_telemetry(phase)

    def _write_telemetry(self, phase: str) -> None:
        """T33: persist telemetry for every terminal flow (best-effort)."""
        try:
            from .telemetry import write_telemetry

            write_telemetry(self.dir, outcome_override=phase)
        except Exception:  # noqa: BLE001 - telemetry must never block a flow
            return

    def event(self, kind: str, **payload) -> None:
        self.data["events"].append({"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **payload})

    def inc(self, name: str, by: int = 1) -> int:
        self.data["counters"][name] = int(self.data["counters"].get(name, 0)) + by
        self.save()
        return self.data["counters"][name]
