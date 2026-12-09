"""Session-local active road masks and entry-frozen traversal time multipliers."""
from datetime import timedelta
from typing import Literal
import uuid

from pydantic import AwareDatetime, Field

from backend.app.dashboard_models import ContractModel


class RoadCommand(ContractModel):
    edge_id: str = Field(min_length=5, max_length=80, pattern=r"^\d+:\d+:\d+$")
    duration_seconds: int = Field(strict=True, ge=1, le=7200)
    scheduled_at: AwareDatetime | None = None
    expected_revision: int = Field(strict=True, ge=0)
    request_id: str = Field(min_length=1, max_length=80)


class RoadBlockCommand(RoadCommand):
    type: Literal["ROAD_BLOCK"]


class CongestionCommand(RoadCommand):
    type: Literal["TRAFFIC_CONGESTION"]
    multiplier: float = Field(strict=True, gt=1, le=5, allow_inf_nan=False)


class RoadEvent(ContractModel):
    event_id: str
    type: Literal["ROAD_BLOCK", "TRAFFIC_CONGESTION"]
    edge_id: str
    multiplier: float
    sequence: int
    source: Literal["scenario", "sandbox"]
    accepted_at: AwareDatetime
    scheduled_at: AwareDatetime
    ends_at: AwareDatetime
    status: Literal["scheduled", "active", "expired"] = "scheduled"
    applied_at: AwareDatetime | None = None
    expired_at: AwareDatetime | None = None


class RoadEdgeEffect(ContractModel):
    edge_id: str
    blocked: bool
    multiplier: float


class RoadOverlayView(ContractModel):
    revision: int
    edges: list[RoadEdgeEffect]
    policy: str


def prepare_road(engine, command, graph):
    edge = tuple(map(int, command.edge_id.split(":")))
    if len(edge) != 3 or not graph.has_edge(*edge) or command.edge_id != ":".join(map(str, edge)):
        raise ValueError("Unknown directed edge; use its exact u:v:key ID")
    start = engine.now if command.scheduled_at is None else command.scheduled_at
    end = start + timedelta(seconds=command.duration_seconds)
    if not engine.now <= start < end <= engine._scenario.horizon:
        raise ValueError("Require current clock <= start < end <= horizon")
    return start.astimezone(engine.now.tzinfo), end.astimezone(engine.now.tzinfo)


class RoadOverlay:
    def __init__(self):
        self.events, self.revision = {}, 0

    def effects(self):
        result = {}
        for event in self.events.values():
            if event.status != "active":
                continue
            edge = tuple(map(int, event.edge_id.split(":")))
            item = result.setdefault(edge, {"blocked":False, "multiplier":1.})
            if event.type == "ROAD_BLOCK": item["blocked"] = True
            else: item["multiplier"] = max(item["multiplier"], event.multiplier)
        return result

    def effect(self, edge):
        return self.effects().get(tuple(edge), {"blocked":False,"multiplier":1.})

    def schedule(self, command, start, end, now, sequence):
        event = RoadEvent(event_id=str(uuid.uuid4()), type=command.type, edge_id=command.edge_id,
                          multiplier=getattr(command,"multiplier",1.), sequence=sequence,
                          source="sandbox" if command.scheduled_at is None else "scenario",
                          accepted_at=now, scheduled_at=start, ends_at=end)
        self.events[event.event_id] = event
        return event

    def view(self):
        return {"revision":self.revision, "edges":[{"edge_id":":".join(map(str,e)),**v} for e,v in sorted(self.effects().items())],
                "policy":"OR blocks; max congestion; [start,end); forecast uses active overlays only; traversal factor frozen on entry"}


class ExecutionTraffic:
    def __init__(self, base, overlay):
        self.base, self.overlay = base, overlay

    def __getattr__(self, name): return getattr(self.base,name)

    def traverse_seconds(self, edge, departure):
        import networkx as nx
        effect = self.overlay.effect(edge)
        if effect["blocked"]: raise nx.NetworkXNoPath("Cannot enter a blocked directed edge")
        return self.base.traverse_seconds(edge,departure) * effect["multiplier"]

    def move_distance(self, move, start, until):
        # Time-stretch the entry profile. Per-move state is essential: two vehicles
        # may enter the same edge at the same clock on opposite sides of a command.
        factor = move.get("traffic_multiplier",1.)
        return self.base.distance_during(move["edge"],start,start+(until-start)/factor)
