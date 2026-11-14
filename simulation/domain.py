"""Small logistics domain and immutable submitted plans."""

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

from backend.routing.service import normalized_departure


def utc_time(value):
    return normalized_departure(value)[1].to_pydatetime().astimezone(timezone.utc)


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Depot:
    location_id: str
    road_node_id: int
    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Shop:
    location_id: str
    road_node_id: int
    name: str
    latitude: float
    longitude: float


@dataclass
class Task:
    task_id: str
    shop_id: str
    quantity: int
    release_time: datetime
    ready_time: datetime
    deadline: datetime
    status: str = "UNRELEASED"
    picked_quantity: int = 0
    pickup_completed_at: datetime | None = None
    assigned_trip: str | None = None

    def __post_init__(self):
        positive_integer(self.quantity, "Task quantity")
        if not self.task_id or not self.shop_id:
            raise ValueError("Task/shop IDs must be nonempty")
        self.release_time, self.ready_time, self.deadline = map(utc_time, (self.release_time, self.ready_time, self.deadline))
        if not self.release_time <= self.ready_time <= self.deadline:
            raise ValueError("Require release_time <= ready_time <= deadline")


@dataclass
class Shipper:
    shipper_id: str
    capacity: int
    current_load: int = 0
    current_location: str | None = None
    road_node_id: int | None = None
    state: str = "IDLE"
    active_trip: str | None = None
    completed_trips: list[str] = field(default_factory=list)
    delivered_quantity: int = 0
    actual_travel_seconds: float = 0.0
    predicted_travel_seconds: float = 0.0
    travel_distance_m: float = 0.0
    waiting_seconds: float = 0.0

    def __post_init__(self):
        positive_integer(self.capacity, "Shipper capacity")
        if not self.shipper_id:
            raise ValueError("Shipper ID must be nonempty")


@dataclass(frozen=True)
class StopPlan:
    location_id: str
    task_ids: tuple[str, ...]


@dataclass(frozen=True)
class TripPlan:
    shipper_id: str
    stops: tuple[StopPlan, ...]
    return_to_depot: bool = True


@dataclass
class Stop:
    location_id: str
    task_ids: tuple[str, ...]
    arrival_time: datetime | None = None
    service_start_time: datetime | None = None
    service_end_time: datetime | None = None


@dataclass
class Trip:
    trip_id: str
    shipper_id: str
    stops: list[Stop]
    return_to_depot: bool = True
    status: str = "ACTIVE"
    started_at: datetime | None = None
    completed_at: datetime | None = None
    next_stop: int = 0
    committed_predicted_travel_seconds: float = 0.0
    actual_travel_seconds: float = 0.0
    predicted_travel_seconds: float = 0.0
    travel_distance_m: float = 0.0
    waiting_seconds: float = 0.0
    unloaded_quantity: int = 0


@dataclass(frozen=True)
class ServiceDurations:
    pickup_base_seconds: float = 60
    pickup_per_parcel_seconds: float = 15
    unload_base_seconds: float = 120
    unload_per_parcel_seconds: float = 5

    def __post_init__(self):
        for value in self.__dict__.values():
            if not math.isfinite(value) or value < 0:
                raise ValueError("Configured service durations must be finite and nonnegative")

    def pickup(self, quantity):
        return self.pickup_base_seconds + self.pickup_per_parcel_seconds * quantity

    def unload(self, quantity):
        return self.unload_base_seconds + self.unload_per_parcel_seconds * quantity


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    start_time: datetime
    horizon: datetime
    tasks: tuple[Task, ...]
    shippers: tuple[Shipper, ...]
    service: ServiceDurations = ServiceDurations()
    traffic_seed: int = 7301
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "start_time", utc_time(self.start_time))
        object.__setattr__(self, "horizon", utc_time(self.horizon))
        if self.horizon <= self.start_time:
            raise ValueError("Scenario horizon must be after start")
