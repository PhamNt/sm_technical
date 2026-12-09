"""HTTP boundary for live simulation and the NEW_TASK vertical slice."""
from typing import Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import AwareDatetime, Field

from backend.app.dashboard_models import ContractModel, GeoCollection, Metrics, ShipperView, TaskView, TripView, LateRiskTask
from backend.sandbox.events import NewTaskCommand, TaskEvent
from backend.sandbox.road_overlay import RoadBlockCommand, CongestionCommand, RoadEvent, RoadOverlayView
from backend.sandbox.shipper_events import ShipperCommand, ShipperEvent, ShipperOverlayView


class CreateSession(ContractModel):
    scenario_id: Literal["load_30", "load_60", "load_100"]
    algorithm: Literal["greedy_fleet_v2", "alns_online_v1"]
    request_id: str = Field(min_length=1, max_length=80)


class AdvanceSession(ContractModel):
    seconds: int = Field(strict=True, ge=1, le=300)
    expected_revision: int = Field(strict=True, ge=0)
    request_id: str = Field(min_length=1, max_length=80)


class LiveRiskResponse(ContractModel):
    session_id: str
    revision: int
    at: AwareDatetime
    model_version: str
    tasks: list[LateRiskTask]
    support_scope: Literal['original_commit_only']
    provenance: dict[str, str]
    warnings: list[str]


class LiveSnapshot(ContractModel):
    session_id: str
    at: AwareDatetime
    horizon: AwareDatetime
    elapsed_simulation_seconds: float
    finished: bool
    objective_contract: Literal["released-fleet-v1"]
    tasks: list[TaskView]
    shippers: list[ShipperView]
    trips: list[TripView]
    metrics: Metrics


class SessionView(ContractModel):
    id: str
    scenario_id: str
    algorithm: Literal["greedy_fleet_v2", "alns_online_v1"]
    revision: int
    status: Literal["active", "finished", "resource_limit", "failed"]
    snapshot: LiveSnapshot
    routes: GeoCollection
    events: list[dict]
    event_count: int
    queue_size: int
    event_schedule: list[TaskEvent]
    road_events: list[RoadEvent]
    road_overlay: RoadOverlayView
    shipper_events: list[ShipperEvent]
    shipper_overlay: ShipperOverlayView
    requested_until: AwareDatetime
    reached_target: bool
    limits: dict[str, int]


class TaskEventResponse(ContractModel):
    session: SessionView
    event: TaskEvent


class RoadEventResponse(ContractModel):
    session: SessionView
    event: RoadEvent


class ShipperEventResponse(ContractModel):
    session: SessionView
    event: ShipperEvent


router = APIRouter(prefix="/sandbox", tags=["live-sandbox-v1"])


@router.post("/sessions", response_model=SessionView, status_code=201)
def create(body: CreateSession, request: Request):
    return request.app.state.sandbox.create(body.scenario_id, body.algorithm, body.request_id)


@router.get("/sessions/{session_id}", response_model=SessionView)
def read(session_id: str, request: Request):
    return request.app.state.sandbox.get(session_id).read()


@router.post("/sessions/{session_id}/advance", response_model=SessionView)
def advance(session_id: str, body: AdvanceSession, request: Request):
    return request.app.state.sandbox.get(session_id).advance(body.seconds, body.expected_revision, body.request_id)


@router.get('/sessions/{session_id}/risk', response_model=LiveRiskResponse)
def risk(session_id: str, request: Request):
    from backend.sandbox.late_risk import live_risk
    from backend.sandbox.session import SandboxError
    session = request.app.state.sandbox.get(session_id)
    try:
        return live_risk(session)
    except SandboxError:
        raise
    except Exception:
        raise SandboxError(503, 'risk_model_unavailable', 'Chưa tải được mô hình dự báo. Mô phỏng vẫn hoạt động bình thường.') from None


@router.post("/sessions/{session_id}/events", response_model=TaskEventResponse | RoadEventResponse | ShipperEventResponse, status_code=201)
def submit_event(session_id: str, body: NewTaskCommand | RoadBlockCommand | CongestionCommand | ShipperCommand, request: Request):
    return request.app.state.sandbox.get(session_id).submit_event(body)


@router.delete("/sessions/{session_id}", status_code=204)
def delete(session_id: str, request: Request, expected_revision: int = Query(ge=0), request_id: str = Query(min_length=1, max_length=80)):
    request.app.state.sandbox.delete(session_id, expected_revision, request_id)
    return Response(status_code=204)
