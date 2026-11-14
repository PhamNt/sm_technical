"""Deterministic discrete-event pickup execution; no dispatch optimization."""

import copy
import heapq
import math
from datetime import timedelta
from zoneinfo import ZoneInfo

from simulation.domain import Depot, Shop, Stop, Trip, TripPlan, StopPlan, utc_time


class PlanRejected(ValueError):
    pass


class SimulationExecutionError(RuntimeError):
    pass


PRIORITY = {"TASK_RELEASED": 0, "EDGE_ARRIVED": 10, "SHIPPER_DEPARTED": 20,
            "SHIPPER_ARRIVED": 30, "DEPOT_ARRIVED": 30, "PICKUP_STARTED": 40,
            "PICKUP_COMPLETED": 50, "UNLOAD_COMPLETED": 60, "SIMULATION_FINISHED": 100}


class PlanningAPI:
    """Trusted planner contract, not a security sandbox. No scenario/traffic/event queue."""
    def __init__(self, engine):
        self.__engine = engine

    def state(self):
        return self.__engine.planning_state()

    def available_tasks(self):
        return [task for task in self.state()["tasks"] if task["status"] == "PENDING"]

    def estimate_route(self, origin_id, destination_id, departure_datetime=None):
        engine = self.__engine
        departure = engine.now if departure_datetime is None else utc_time(departure_datetime)
        if departure < engine.now:
            raise ValueError("Planning departure cannot be before current simulation time")
        return copy.deepcopy(engine._routing.route(origin_id, destination_id, departure))

    def submit_trip(self, plan):
        return self.__engine.submit_trip(plan)


class SimulationEngine:
    def __init__(self, scenario, routing_service, traffic):
        self._scenario = copy.deepcopy(scenario)
        self._routing, self._traffic = routing_service, traffic
        if hasattr(traffic, "seed") and traffic.seed != scenario.traffic_seed:
            raise ValueError("Scenario and independent traffic seeds differ")
        for key, expected in scenario.provenance.items():
            if key in ("graph_sha256", "model_sha256", "feature_sha256") and getattr(routing_service, key) != expected:
                raise ValueError(f"Scenario/routing provenance mismatch: {key}")
            if key == "locations_sha256":
                from backend.routing.locations import LOCATION_PATH
                from ml.preprocess import sha256
                if sha256(LOCATION_PATH) != expected:
                    raise ValueError("Locked scenario locations changed")
        locations = routing_service.list_locations()
        depots = [r for r in locations if r["type"] == "depot"]
        if len(depots) != 1:
            raise ValueError("Require exactly one depot")
        def location_object(cls, record):
            return cls(record["id"], record["road_node_id"], record["name"], record["latitude"], record["longitude"])
        self.depot = location_object(Depot, depots[0])
        self.shops = {r["id"]: location_object(Shop, r) for r in locations if r["type"] == "shop"}
        self._locations = {r["id"]: r for r in locations}
        if len({t.task_id for t in scenario.tasks}) != len(scenario.tasks) or len({s.shipper_id for s in scenario.shippers}) != len(scenario.shippers):
            raise ValueError("Task and shipper IDs must be unique")
        if not scenario.shippers:
            raise ValueError("Require at least one shipper")
        self._tasks = {t.task_id: copy.deepcopy(t) for t in scenario.tasks}
        for task in self._tasks.values():
            task.__post_init__()
            if task.shop_id not in self.shops or task.release_time < scenario.start_time:
                raise ValueError("Invalid task shop/release before scenario start")
            if task.status != "UNRELEASED" or task.picked_quantity or task.assigned_trip or task.pickup_completed_at:
                raise ValueError("Scenario must contain fresh task definitions")
        self._shippers = {s.shipper_id: copy.deepcopy(s) for s in scenario.shippers}
        for shipper in self._shippers.values():
            shipper.__post_init__()
            if shipper.state != "IDLE" or shipper.current_load or shipper.active_trip or shipper.completed_trips or shipper.delivered_quantity or any((shipper.actual_travel_seconds, shipper.predicted_travel_seconds, shipper.travel_distance_m, shipper.waiting_seconds)):
                raise ValueError("Scenario must contain fresh idle shippers")
            if shipper.current_location not in (None, self.depot.location_id) or shipper.road_node_id not in (None, self.depot.road_node_id):
                raise ValueError("Shippers must initially be at depot; no location teleport is allowed")
            shipper.current_location, shipper.road_node_id = self.depot.location_id, self.depot.road_node_id
        self._trips, self._first_routes, self._legs, self._moving, self._waiting = {}, {}, {}, {}, {}
        self._events, self._event_log = [], []
        self._sequence, self._clock = 0, 0.0
        self._horizon_seconds = (scenario.horizon - scenario.start_time).total_seconds()
        self._finished, self._failed = False, None
        self._planner_runtime_seconds = None
        for task in sorted(self._tasks.values(), key=lambda t: (t.release_time, t.task_id)):
            when = (task.release_time - scenario.start_time).total_seconds()
            if when <= self._horizon_seconds:
                self._push(when, "TASK_RELEASED", task.task_id)
        self._push(self._horizon_seconds, "SIMULATION_FINISHED", None)
        self.advance(scenario.start_time)  # Release time-zero tasks before any submission.

    @property
    def now(self):
        return self._scenario.start_time + timedelta(seconds=self._clock)

    @property
    def finished(self):
        return self._finished

    def planner(self):
        return PlanningAPI(self)

    def _iso(self, time=None):
        return (self.now if time is None else time).astimezone(ZoneInfo("America/New_York")).isoformat()

    def _push(self, when, kind, payload):
        when = round(float(when), 6)
        if not math.isfinite(when) or when < self._clock:
            raise ValueError("Events cannot be scheduled in the past")
        self._sequence += 1
        heapq.heappush(self._events, (when, PRIORITY[kind], self._sequence, kind, payload))

    def _log(self, kind, **details):
        self._event_log.append({"index": len(self._event_log), "time": self._iso(), "elapsed_seconds": self._clock, "event": kind, **details})

    def planning_state(self):
        max_capacity = max(s.capacity for s in self._shippers.values())
        tasks = [{"task_id": t.task_id, "shop_id": t.shop_id, "quantity": t.quantity,
                  "release_time": self._iso(t.release_time), "ready_time": self._iso(t.ready_time),
                  "deadline": self._iso(t.deadline), "status": t.status, "assigned_trip": t.assigned_trip,
                  "picked_quantity": t.picked_quantity, "pickup_completed_at": self._iso(t.pickup_completed_at) if t.pickup_completed_at else None,
                  "serviceable_by_capacity": t.quantity <= max_capacity}
                 for t in self._tasks.values() if t.status != "UNRELEASED"]
        shippers = [{"shipper_id": s.shipper_id, "capacity": s.capacity, "current_load": s.current_load,
                     "current_location": s.current_location, "road_node_id": s.road_node_id, "state": s.state,
                     "active_trip": s.active_trip, "completed_trips": list(s.completed_trips)} for s in self._shippers.values()]
        return {"now": self._iso(), "horizon": self._iso(self._scenario.horizon), "tasks": tasks, "shippers": shippers, "finished": self.finished}

    def _validate_route(self, origin, destination, departure):
        route = self._routing.route(origin, destination, departure)
        if route["origin"]["id"] != origin or route["destination"]["id"] != destination:
            raise ValueError("Routing response origin/destination mismatch")
        nodes, keys, selected = route["road_nodes"], route["directed_edge_keys"], route["selected_edges"]
        if not nodes or nodes[0] != self._locations[origin]["road_node_id"] or nodes[-1] != self._locations[destination]["road_node_id"] or len(nodes) != len(keys) + 1 or len(selected) != len(keys):
            raise ValueError("Invalid execution route nodes/edges")
        times, distances = [], []
        for index, (key, data) in enumerate(zip(keys, selected)):
            edge = tuple(key)
            if edge[:2] != (nodes[index], nodes[index + 1]) or edge != (data["u"], data["v"], data["key"]):
                raise ValueError("Directed execution edge identity mismatch")
            length = self._traffic.length(edge)  # Static graph metadata only, no future traffic access.
            time = float(data["predicted_edge_time_seconds"])
            if not math.isfinite(time) or time <= 0 or not math.isclose(length, data["road_distance_m"], abs_tol=1e-8):
                raise ValueError("Invalid predicted execution edge cost/length")
            times.append(time)
            distances.append(length)
        if not math.isclose(math.fsum(times), route["predicted_travel_time_seconds"], abs_tol=1e-8) or not math.isclose(math.fsum(distances), route["road_distance_m"], abs_tol=1e-8):
            raise ValueError("Invalid route totals")
        return copy.deepcopy(route)

    def submit_trip(self, plan):
        if self._finished or self._failed:
            raise PlanRejected("Simulation has finished or failed")
        if not isinstance(plan, TripPlan) or not plan.return_to_depot or not plan.stops:
            raise PlanRejected("Require a nonempty TripPlan with return_to_depot=True")
        shipper = self._shippers.get(plan.shipper_id)
        if shipper is None or shipper.state != "IDLE" or shipper.active_trip is not None or shipper.current_load != 0 or shipper.current_location != self.depot.location_id:
            raise PlanRejected("Shipper must be idle, empty and at depot")
        seen, quantity = set(), 0
        stops = []
        for stop in plan.stops:
            if not isinstance(stop, StopPlan) or stop.location_id not in self.shops or not isinstance(stop.task_ids, (tuple, list)) or not stop.task_ids:
                raise PlanRejected("Pickup stops must reference a shop and nonempty task IDs")
            for task_id in stop.task_ids:
                task = self._tasks.get(task_id)
                if task_id in seen or task is None or task.release_time > self.now or task.status != "PENDING" or task.assigned_trip or task.picked_quantity:
                    raise PlanRejected("Task is duplicate, unreleased, assigned, completed or unknown")
                if task.shop_id != stop.location_id:
                    raise PlanRejected("Task belongs to a different shop")
                seen.add(task_id)
                quantity += task.quantity
            stops.append(Stop(stop.location_id, tuple(stop.task_ids)))
        if quantity > shipper.capacity:
            raise PlanRejected("Whole-trip pickup quantity exceeds capacity; task splitting is forbidden")
        # Preflight every leg before committing reservations, counters or events.
        origin, first_route = self.depot.location_id, None
        try:
            for destination in [s.location_id for s in stops] + [self.depot.location_id]:
                route = self._validate_route(origin, destination, self.now)
                if first_route is None:
                    first_route = route
                origin = destination
        except Exception as error:
            raise PlanRejected(f"Invalid route/estimate; plan not committed: {error}") from error
        trip_id = f"trip_{len(self._trips) + 1:04}"
        self._trips[trip_id] = Trip(trip_id, shipper.shipper_id, stops)
        self._first_routes[trip_id] = first_route
        for task_id in seen:
            self._tasks[task_id].status, self._tasks[task_id].assigned_trip = "ASSIGNED", trip_id
        shipper.state, shipper.active_trip = "RESERVED", trip_id
        self._push(self._clock, "SHIPPER_DEPARTED", shipper.shipper_id)
        return trip_id

    def _depart(self, shipper_id):
        shipper = self._shippers[shipper_id]
        trip = self._trips[shipper.active_trip]
        if self._clock >= self._horizon_seconds:
            shipper.state = "HORIZON_STOPPED"
            return
        destination = trip.stops[trip.next_stop].location_id if trip.next_stop < len(trip.stops) else self.depot.location_id
        route = self._first_routes.pop(trip.trip_id, None)
        if route is None:
            route = self._validate_route(shipper.current_location, destination, self.now)
        if shipper.road_node_id != route["road_nodes"][0]:
            raise SimulationExecutionError("Departure would teleport shipper")
        if trip.started_at is None:
            trip.started_at = self.now
        trip.committed_predicted_travel_seconds += route["predicted_travel_time_seconds"]
        self._legs[shipper_id] = {"route": route, "destination": destination, "edge_index": 0}
        shipper.state, shipper.current_location = "TRAVELLING", None
        self._log("SHIPPER_DEPARTED", shipper_id=shipper_id, trip_id=trip.trip_id, destination=destination,
                  predicted_travel_time_seconds=route["predicted_travel_time_seconds"], snapshot_id=route.get("snapshot_id"))
        self._enter_edge(shipper_id)

    def _enter_edge(self, shipper_id):
        leg = self._legs[shipper_id]
        route, index = leg["route"], leg["edge_index"]
        if index == len(route["directed_edge_keys"]):
            kind = "DEPOT_ARRIVED" if leg["destination"] == self.depot.location_id else "SHIPPER_ARRIVED"
            self._push(self._clock, kind, shipper_id)
            return
        if self._clock >= self._horizon_seconds:
            return
        edge = tuple(route["directed_edge_keys"][index])
        if self._shippers[shipper_id].road_node_id != edge[0]:
            raise SimulationExecutionError("Execution edge does not start at shipper position")
        duration = float(self._traffic.traverse_seconds(edge, self.now))
        if not math.isfinite(duration) or duration <= 0:
            raise SimulationExecutionError("Independent traffic returned invalid duration")
        arrival = round(self._clock + duration, 6)
        if arrival <= self._clock:
            raise SimulationExecutionError("Edge duration below simulation clock precision")
        self._moving[shipper_id] = {"edge": edge, "entered": self._clock, "arrival": arrival,
                                    "predicted_seconds": route["selected_edges"][index]["predicted_edge_time_seconds"]}
        self._push(arrival, "EDGE_ARRIVED", shipper_id)

    def _edge_arrived(self, shipper_id):
        move = self._moving.pop(shipper_id)
        shipper, leg = self._shippers[shipper_id], self._legs[shipper_id]
        trip = self._trips[shipper.active_trip]
        actual, length = self._clock - move["entered"], self._traffic.length(move["edge"])
        for record in (shipper, trip):
            record.actual_travel_seconds += actual
            record.predicted_travel_seconds += move["predicted_seconds"]
            record.travel_distance_m += length
        shipper.road_node_id = move["edge"][1]
        self._log("EDGE_ARRIVED", shipper_id=shipper_id, trip_id=trip.trip_id, edge=list(move["edge"]), actual_travel_seconds=actual)
        leg["edge_index"] += 1
        self._enter_edge(shipper_id)

    def _arrive(self, shipper_id, depot=False):
        shipper = self._shippers[shipper_id]
        trip, leg = self._trips[shipper.active_trip], self._legs.pop(shipper_id)
        shipper.current_location = leg["destination"]
        if shipper.road_node_id != self._locations[shipper.current_location]["road_node_id"]:
            raise SimulationExecutionError("Arrival node/location mismatch")
        if depot:
            shipper.state = "UNLOADING"
            self._log("DEPOT_ARRIVED", shipper_id=shipper_id, trip_id=trip.trip_id, current_load=shipper.current_load)
            self._push(self._clock + self._scenario.service.unload(shipper.current_load), "UNLOAD_COMPLETED", shipper_id)
        else:
            stop = trip.stops[trip.next_stop]
            stop.arrival_time = self.now
            ready = max(self._tasks[t].ready_time for t in stop.task_ids)
            shipper.state = "WAITING"
            self._waiting[shipper_id] = self._clock
            self._log("SHIPPER_ARRIVED", shipper_id=shipper_id, trip_id=trip.trip_id, location_id=stop.location_id)
            self._push(max(self._clock, (ready - self._scenario.start_time).total_seconds()), "PICKUP_STARTED", shipper_id)

    def _pickup_started(self, shipper_id):
        shipper = self._shippers[shipper_id]
        trip = self._trips[shipper.active_trip]
        stop = trip.stops[trip.next_stop]
        stop.service_start_time = self.now
        waiting = self._clock - self._waiting.pop(shipper_id)
        shipper.waiting_seconds += waiting
        trip.waiting_seconds += waiting
        shipper.state = "PICKING"
        quantity = sum(self._tasks[t].quantity for t in stop.task_ids)
        self._log("PICKUP_STARTED", shipper_id=shipper_id, trip_id=trip.trip_id, task_ids=list(stop.task_ids), waiting_seconds=waiting)
        self._push(self._clock + self._scenario.service.pickup(quantity), "PICKUP_COMPLETED", shipper_id)

    def _pickup_completed(self, shipper_id):
        shipper = self._shippers[shipper_id]
        trip = self._trips[shipper.active_trip]
        stop = trip.stops[trip.next_stop]
        tasks = [self._tasks[t] for t in stop.task_ids]
        if any(t.status != "ASSIGNED" or t.assigned_trip != trip.trip_id or t.picked_quantity or t.ready_time > self.now for t in tasks):
            raise SimulationExecutionError("Invalid duplicate/early pickup")
        quantity = sum(t.quantity for t in tasks)
        if shipper.current_load + quantity > shipper.capacity:
            raise SimulationExecutionError("Execution capacity exceeded")
        for task in tasks:
            task.status, task.picked_quantity, task.pickup_completed_at = "COMPLETED", task.quantity, self.now
        shipper.current_load += quantity
        stop.service_end_time = self.now
        self._log("PICKUP_COMPLETED", shipper_id=shipper_id, trip_id=trip.trip_id, task_ids=list(stop.task_ids), quantity=quantity)
        trip.next_stop += 1
        shipper.state = "READY_TO_DEPART"
        self._push(self._clock, "SHIPPER_DEPARTED", shipper_id)

    def _unload_completed(self, shipper_id):
        shipper = self._shippers[shipper_id]
        trip = self._trips[shipper.active_trip]
        quantity = shipper.current_load
        shipper.delivered_quantity += quantity
        shipper.current_load = 0
        shipper.completed_trips.append(trip.trip_id)
        shipper.active_trip, shipper.state = None, "IDLE"
        trip.completed_at, trip.status, trip.unloaded_quantity = self.now, "COMPLETED", quantity
        self._log("UNLOAD_COMPLETED", shipper_id=shipper_id, trip_id=trip.trip_id, quantity=quantity)

    def _dispatch(self, kind, payload):
        if kind == "TASK_RELEASED":
            task = self._tasks[payload]
            task.status = "PENDING"
            self._log(kind, task_id=task.task_id, shop_id=task.shop_id, quantity=task.quantity)
        elif kind == "SHIPPER_DEPARTED": self._depart(payload)
        elif kind == "EDGE_ARRIVED": self._edge_arrived(payload)
        elif kind == "SHIPPER_ARRIVED": self._arrive(payload)
        elif kind == "DEPOT_ARRIVED": self._arrive(payload, depot=True)
        elif kind == "PICKUP_STARTED": self._pickup_started(payload)
        elif kind == "PICKUP_COMPLETED": self._pickup_completed(payload)
        elif kind == "UNLOAD_COMPLETED": self._unload_completed(payload)
        elif kind == "SIMULATION_FINISHED":
            self._finished = True
            for trip in self._trips.values():
                if trip.status == "ACTIVE": trip.status = "TRUNCATED_AT_HORIZON"
            self._log(kind)

    def advance(self, until):
        if self._failed:
            raise SimulationExecutionError(self._failed)
        end = (utc_time(until) - self._scenario.start_time).total_seconds()
        if end < self._clock or end > self._horizon_seconds:
            raise ValueError("Advance must stay between current clock and fixed horizon")
        while self._events and self._events[0][0] <= end and not self._finished:
            when, _, _, kind, payload = heapq.heappop(self._events)
            self._clock = when
            try:
                self._dispatch(kind, payload)
            except Exception as error:
                self._failed = f"Execution failed at {self._iso()} ({kind}): {error}"
                raise SimulationExecutionError(self._failed) from error
        if not self._finished:
            self._clock = end
        return self.planning_state()

    def advance_next_event(self):
        if self._finished:
            return False
        self.advance(self._scenario.start_time + timedelta(seconds=self._events[0][0]))
        return True

    def run(self):
        self.advance(self._scenario.horizon)
        return self.result()

    def objective(self):
        if not self._finished:
            raise ValueError("End-of-day objective is only defined at the fixed completed horizon")
        return tuple(self.kpis()["objective_lex_U_L_T"])

    def kpis(self):
        completed = [t for t in self._tasks.values() if t.status == "COMPLETED"]
        released = [t for t in self._tasks.values() if t.status != "UNRELEASED"]
        lateness = [max(0., (t.pickup_completed_at - t.deadline).total_seconds()) for t in completed]
        actual = math.fsum(s.actual_travel_seconds for s in self._shippers.values())
        predicted = math.fsum(s.predicted_travel_seconds for s in self._shippers.values())
        distance = math.fsum(s.travel_distance_m for s in self._shippers.values())
        for move in self._moving.values():
            elapsed = self._clock - move["entered"]
            entered = self._scenario.start_time + timedelta(seconds=move["entered"])
            travelled = self._traffic.distance_during(move["edge"], entered, self.now)
            actual += elapsed
            distance += travelled
            predicted += move["predicted_seconds"] * travelled / self._traffic.length(move["edge"])
        picked = sum(t.picked_quantity for t in self._tasks.values())
        delivered = sum(s.delivered_quantity for s in self._shippers.values())
        onboard = sum(s.current_load for s in self._shippers.values())
        if picked != delivered + onboard:
            raise SimulationExecutionError("Picked quantity conservation violated")
        uncompleted = len(released) - len(completed)
        total_lateness = math.fsum(lateness)
        return {"total_tasks": len(self._tasks), "released_tasks": len(released), "completed_tasks": len(completed),
                "unreleased_tasks": len(self._tasks) - len(released), "released_uncompleted_tasks": uncompleted,
                "unserved_tasks": uncompleted if self._finished else None,
                "on_time_completed_tasks": sum(x == 0 for x in lateness), "late_completed_tasks": sum(x > 0 for x in lateness),
                "total_lateness_seconds": total_lateness, "total_predicted_travel_seconds": predicted,
                "total_simulated_actual_travel_seconds": actual, "total_travel_distance_m": distance,
                "committed_predicted_leg_seconds": math.fsum(t.committed_predicted_travel_seconds for t in self._trips.values()),
                "number_of_trips": sum(t.started_at is not None for t in self._trips.values()),
                "completed_trips": sum(t.status == "COMPLETED" for t in self._trips.values()),
                "unfinished_trips": sum(t.started_at is not None and t.status != "COMPLETED" for t in self._trips.values()),
                "waiting_seconds": sum(s.waiting_seconds for s in self._shippers.values()) + sum(self._clock - start for start in self._waiting.values()),
                "picked_quantity": picked, "delivered_quantity": delivered, "onboard_quantity": onboard,
                "planner_runtime_seconds": self._planner_runtime_seconds,
                "objective_lex_U_L_T": [uncompleted, total_lateness, actual] if self._finished else None,
                "comparison_horizon": self._iso(self._scenario.horizon), "finished": self._finished,
                "travel_accounting": "Executed edges plus elapsed/covered fraction of the active edge at the fixed horizon; committed predicted legs reported separately"}

    def result(self):
        trips = [{"trip_id": t.trip_id, "shipper_id": t.shipper_id, "status": t.status,
                  "return_to_depot": t.return_to_depot, "started_at": self._iso(t.started_at) if t.started_at else None,
                  "completed_at": self._iso(t.completed_at) if t.completed_at else None,
                  "committed_predicted_travel_seconds": t.committed_predicted_travel_seconds,
                  "predicted_completed_edges_seconds": t.predicted_travel_seconds,
                  "actual_completed_edges_seconds": t.actual_travel_seconds,
                  "completed_edges_distance_m": t.travel_distance_m, "unloaded_quantity": t.unloaded_quantity,
                  "stops": [{"location_id": s.location_id, "task_ids": list(s.task_ids),
                             "arrival_time": self._iso(s.arrival_time) if s.arrival_time else None,
                             "service_start_time": self._iso(s.service_start_time) if s.service_start_time else None,
                             "service_end_time": self._iso(s.service_end_time) if s.service_end_time else None} for s in t.stops]}
                 for t in self._trips.values()]
        return {"scenario_id": self._scenario.scenario_id, "clock": self._iso(), "kpi": self.kpis(),
                "events": copy.deepcopy(self._event_log), "state": self.planning_state(), "trips": trips,
                "traffic_realization_id": getattr(self._traffic, "realization_id", "explicit_unit_test_fixture"),
                "traffic_source": "Independent synthetic edge/time field, not observed Manhattan traffic or LightGBM ground truth"}
