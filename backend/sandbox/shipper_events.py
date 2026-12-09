"""Bounded shipper outages; authoring metadata is separate from active availability."""
from datetime import timedelta
from typing import Literal
import uuid

from pydantic import AwareDatetime, Field

from backend.app.dashboard_models import ContractModel


class ShipperCommand(ContractModel):
    type: Literal["SHIPPER_BREAKDOWN", "SHIPPER_UNAVAILABLE"]
    shipper_id: str = Field(min_length=1, max_length=80)
    duration_seconds: int = Field(strict=True, ge=1, le=7200)
    scheduled_at: AwareDatetime | None = None
    expected_revision: int = Field(strict=True, ge=0)
    request_id: str = Field(min_length=1, max_length=80)


class ShipperEvent(ContractModel):
    event_id: str
    type: Literal["SHIPPER_BREAKDOWN", "SHIPPER_UNAVAILABLE"]
    shipper_id: str
    sequence: int
    source: Literal["scenario", "sandbox"]
    accepted_at: AwareDatetime
    scheduled_at: AwareDatetime
    ends_at: AwareDatetime
    status: Literal["scheduled", "active", "expired"] = "scheduled"
    applied_at: AwareDatetime | None = None
    expired_at: AwareDatetime | None = None


class ShipperEffect(ContractModel):
    shipper_id: str
    phase: Literal["stopping_at_node", "finishing_service", "stopped", "horizon_stopped"]
    event_ids: list[str]
    ends_at: AwareDatetime | None


class ShipperOverlayView(ContractModel):
    revision: int
    shippers: list[ShipperEffect]
    policy: str


def prepare_shipper(engine, command):
    if command.shipper_id not in engine._shippers:
        raise ValueError("Choose a shipper belonging to this session")
    start = engine.now if command.scheduled_at is None else command.scheduled_at
    end = start + timedelta(seconds=command.duration_seconds)
    if not engine.now <= start < engine._scenario.horizon or end <= start:
        raise ValueError("Require current clock <= start < horizon and a positive duration")
    return start.astimezone(engine.now.tzinfo), end.astimezone(engine.now.tzinfo)


class ShipperOverlay:
    def __init__(self):
        self.events, self.revision = {}, 0

    def active(self, sid=None):
        return [e for e in self.events.values() if e.status == "active" and (sid is None or e.shipper_id == sid)]

    def schedule(self, command, start, end, now, sequence):
        event = ShipperEvent(event_id=str(uuid.uuid4()), type=command.type, shipper_id=command.shipper_id,
                             sequence=sequence, source="sandbox" if command.scheduled_at is None else "scenario",
                             accepted_at=now, scheduled_at=start, ends_at=end)
        self.events[event.event_id] = event
        return event

    def view(self, engine):
        effects = []
        for sid in sorted({e.shipper_id for e in self.active()} | set(engine.shipper_holds)):
            active = self.active(sid)
            phase = "horizon_stopped" if engine.finished else "stopped" if sid in engine.shipper_holds else (
                "stopping_at_node" if sid in engine._moving else "finishing_service")
            effects.append({"shipper_id":sid, "phase":phase, "event_ids":[e.event_id for e in active],
                            "ends_at":max((e.ends_at for e in active), default=None)})
        return {"revision":self.revision, "shippers":effects,
                "policy":"OR outages; [start,end); finish entered edge/atomic service; resume exact continuation; never resume at horizon"}
