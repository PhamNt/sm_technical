"""Versioned read-only dashboard contracts. Coordinates are [longitude, latitude]."""
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

Algorithm = Literal["greedy_fleet_v2", "alns_online_v1"]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorDetail(ContractModel):
    code: str
    message: str
    errors: list[dict[str, JsonValue]] | None = None


class ErrorResponse(ContractModel):
    detail: ErrorDetail


class ReplayRequest(ContractModel):
    scenario_id: str = Field(min_length=1, max_length=100)
    algorithm: Algorithm


class ReplayJob(ContractModel):
    replay_id: str
    scenario_id: str
    algorithm: Algorithm
    status: Literal["queued", "preparing", "ready", "failed", "evicted"]
    error: dict[str, str] | None = None


class LateRiskTask(ContractModel):
    task_id: str
    trip_id: str | None
    shipper_id: str | None
    scored_at: AwareDatetime
    predicted_pickup_completion: AwareDatetime | None
    deadline: AwareDatetime | None
    slack_seconds: float | None
    late_probability: float | None = Field(ge=0,le=1)
    status: Literal["scored","overdue_at_commit","unsupported"]
    reason: str | None
    model_version: str
    source: str


class LateRiskResponse(ContractModel):
    replay_id: str
    at: AwareDatetime
    model_version: str
    tasks: list[LateRiskTask]
    provenance: dict[str,str]
    support_scope: str
    warnings: list[str]


class ScenarioInfo(ContractModel):
    scope: Literal["experiment_catalog_metadata"] = "experiment_catalog_metadata"
    scenario_id: str
    task_count: int
    total_parcels: int
    deadline_minutes: int
    demand_seed: int
    traffic_seed: int
    start_time: AwareDatetime
    horizon: AwareDatetime
    service_seconds: dict[str, float]
    shippers: list[dict[str, JsonValue]]
    algorithms: list[Algorithm]
    provenance: dict[str, str]


class ScenarioCatalog(ContractModel):
    api_version: Literal["dashboard-v1"] = "dashboard-v1"
    scope: Literal["experiment_catalog_metadata"] = "experiment_catalog_metadata"
    scenarios: list[ScenarioInfo]


class GeoFeature(ContractModel):
    type: Literal["Feature"] = "Feature"
    id: str
    geometry: dict[str, JsonValue]
    properties: dict[str, JsonValue]


class GeoCollection(ContractModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[GeoFeature]


class TaskView(ContractModel):
    task_id: str
    shop_id: str
    quantity_parcels: int
    release_time: AwareDatetime
    ready_time: AwareDatetime
    deadline: AwareDatetime
    status: Literal["PENDING", "ASSIGNED", "COMPLETED"]
    assigned_trip: str | None
    pickup_completed: bool
    pickup_completed_at: AwareDatetime | None
    depot_unloaded: bool
    depot_unloaded_at: AwareDatetime | None


class PositionView(ContractModel):
    coordinates: tuple[float, float]
    basis: Literal["road_node", "traffic_v2_edge_interpolation"]
    edge_id: str | None = None
    fraction: float | None = None


class ShipperView(ContractModel):
    shipper_id: str
    capacity_parcels: int
    current_load_parcels: int
    state: str
    current_location: str | None
    last_road_node_id: int
    active_trip: str | None
    position: PositionView


class TripView(ContractModel):
    trip_id: str
    shipper_id: str
    task_ids: list[str]
    stops: list[dict[str, JsonValue]]
    status: Literal["ACTIVE", "COMPLETED", "TRUNCATED_AT_HORIZON"]
    submitted_at: AwareDatetime
    started_at: AwareDatetime | None
    completed_at: AwareDatetime | None
    depot_arrived_at: AwareDatetime | None
    predicted_return_at: AwareDatetime
    predicted_unloaded_at: AwareDatetime
    executed_travel_seconds: float
    executed_distance_meters: float


class Metrics(ContractModel):
    released_tasks: int
    pickup_completed_tasks: int
    unpicked_released_tasks: int
    realized_objective_U_L_T: tuple[int, float, float] | None
    on_time_pickup_tasks: int
    late_pickup_tasks: int
    pickup_lateness_seconds: float
    executed_travel_seconds: float
    executed_distance_meters: float
    picked_parcels: int
    depot_unloaded_parcels: int
    onboard_parcels: int
    started_trips: int
    completed_trips: int
    unfinished_trips: int
    committed_predicted_leg_seconds: float
    predicted_executed_travel_seconds: float | None


class Snapshot(ContractModel):
    api_version: Literal["dashboard-v1"] = "dashboard-v1"
    replay_id: str
    at: AwareDatetime
    elapsed_simulation_seconds: float
    horizon: AwareDatetime
    finished: bool
    objective_contract: Literal["released-fleet-v1"] = "released-fleet-v1"
    tasks: list[TaskView]
    shippers: list[ShipperView]
    trips: list[TripView]
    metrics: Metrics


class EventView(ContractModel):
    index: int
    time: AwareDatetime
    elapsed_seconds: float
    event: str
    details: dict[str, JsonValue]


class EventPage(ContractModel):
    replay_id: str
    until: AwareDatetime
    events: list[EventView]
    next_after_index: int
    has_more: bool


class RunResult(ContractModel):
    replay_id: str
    scenario_id: str
    algorithm: Algorithm
    horizon: AwareDatetime
    metrics: Metrics
    simulated_horizon_seconds: float
    runtime_seconds: dict[str, float]
    execution_counts: dict[str, int]
    provenance: dict[str, str]
    operational_sha256: str
    scope: Literal["verified_final_historical_result"] = "verified_final_historical_result"


class Comparison(ContractModel):
    scenario_id: str
    comparable: bool
    matching_inputs: dict[str, str]
    outcome_alns: Literal["win", "tie", "loss"]
    results: list[RunResult]


class EventTimes(ContractModel):
    replay_id: str
    scope: Literal["historical_event_navigation"] = "historical_event_navigation"
    times: list[AwareDatetime]


class ExperimentRun(ContractModel):
    metrics: Metrics
    planner_runtime_seconds: float
    total_runtime_seconds: float


class ExperimentCase(ContractModel):
    scenario_id: str
    tasks: int
    deadline_minutes: int
    demand_seed: int
    traffic_seed: int
    execution_origin: str
    outcome_alns: Literal["win", "tie", "loss"]
    greedy: ExperimentRun
    alns: ExperimentRun
    provenance: dict[str, str]


class ExperimentGroup(ContractModel):
    key: str
    cases: int
    wins: int
    ties: int
    losses: int
    mean_greedy_lateness_seconds: float
    mean_alns_lateness_seconds: float
    mean_greedy_travel_seconds: float
    mean_alns_travel_seconds: float
    mean_greedy_planner_seconds: float
    mean_alns_planner_seconds: float


class Experiments(ContractModel):
    scope: Literal["verified_historical_experiments"] = "verified_historical_experiments"
    case_count: int
    wins: int
    ties: int
    losses: int
    by_workload: list[ExperimentGroup]
    by_deadline: list[ExperimentGroup]
    cases: list[ExperimentCase]
    limitations: list[str]
