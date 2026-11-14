"""Fixtures below are unit worlds only; locked workloads use real V2 and routing."""

import copy
import json
from dataclasses import replace
from datetime import timedelta

import osmnx as ox
import pytest

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import Scenario, ServiceDurations, Shipper, Task, utc_time
from simulation.engine import SimulationEngine
from simulation.greedy import GreedyDispatcher
from simulation.run_greedy import drive, make_traffic, run_greedy, validate_invariants
from simulation.scenarios import load_scenarios
from simulation.traffic import IndependentTraffic
from simulation.traffic_v2 import IndependentTrafficV2

START = utc_time("2019-03-04 08:00:00")


def at(seconds):
    return START + timedelta(seconds=seconds)


class PredictedRouter:
    """Small graph with a deliberately independent predicted edge cost."""
    graph_sha256 = model_sha256 = "unit"

    def __init__(self, seconds=5.):
        self.seconds = seconds
        self.calls = []

    def list_locations(self):
        return [{"id": name, "name": name, "type": "depot" if name == "depot" else "shop", "road_node_id": i,
                 "latitude": 40.75, "longitude": -73.99 + i / 10000} for i, name in enumerate(("depot", "a", "b"), 1)]

    def route(self, origin, destination, departure):
        self.calls.append((origin, destination, departure))
        locations = {r["id"]: r for r in self.list_locations()}
        a, b = locations[origin], locations[destination]
        edge = [] if origin == destination else [(a["road_node_id"], b["road_node_id"], 0)]
        return {"origin": a, "destination": b, "road_nodes": [a["road_node_id"]] if not edge else [a["road_node_id"], b["road_node_id"]],
                "directed_edge_keys": edge, "selected_edges": [{"u": u, "v": v, "key": k, "road_distance_m": 100., "predicted_edge_time_seconds": self.seconds} for u, v, k in edge],
                "predicted_travel_time_seconds": self.seconds if edge else 0., "road_distance_m": 100. if edge else 0., "snapshot_id": "unit"}


class ExecutionTraffic:
    def __init__(self, seconds=50.):
        self.seconds, self.calls = seconds, 0

    def length(self, edge):
        return 100.

    def traverse_seconds(self, edge, departure):
        self.calls += 1
        return self.seconds

    def distance_during(self, edge, departure, until):
        return min(100., (until - departure).total_seconds() * 100 / self.seconds)


def task(identifier="t1", shop="a", quantity=2, release=0, ready=100, deadline=110):
    return Task(identifier, shop, quantity, at(release), at(ready), at(deadline))


def unit(tasks, horizon=500, capacity=3, actual=50., service=None, shippers=1):
    scenario = Scenario("unit", START, at(horizon), tuple(tasks), tuple(Shipper(f"s{i+1}", capacity) for i in range(shippers)),
                        service or ServiceDurations(10, 5, 10, 1))
    traffic, routing = ExecutionTraffic(actual), PredictedRouter()
    engine = SimulationEngine(scenario, routing, traffic)
    dispatcher = GreedyDispatcher(engine.planner(), "depot", scenario.service)
    return engine, dispatcher, traffic, routing


def test_observation_has_only_released_unassigned_tasks_and_dispatch_does_not_read_actual():
    engine, greedy, world, _ = unit([task(), task("future", release=200, ready=200, deadline=300)])
    assert [t["task_id"] for t in greedy.observe()["tasks"]] == ["t1"]
    def forbidden(*args):
        raise AssertionError("Planner read actual world")
    world.traverse_seconds = world.distance_during = forbidden
    assert greedy.dispatch() == ["trip_0001"]
    assert greedy.observe()["tasks"] == []
    assert greedy.dispatch() == []
    assert greedy.decisions[0]["task_ids"] == ["t1"]
    assert world.calls == 0


def test_waiting_deadline_and_late_pickup_are_not_hard_rejected():
    engine, greedy, world, _ = unit([task()])
    greedy.dispatch()
    decision = greedy.decisions[0]
    assert decision["predicted_waiting_seconds"] == 95
    assert utc_time(decision["predicted_pickup_completions"]["t1"]) == at(120)
    assert decision["predicted_lateness_seconds"] == 10
    assert decision["estimated_objective_U_L_T"] == [0, 10., 10.]
    engine.run()
    assert engine.kpis()["completed_tasks"] == engine.kpis()["late_completed_tasks"] == 1
    assert engine.kpis()["total_lateness_seconds"] == 10
    assert engine.kpis()["waiting_seconds"] == 50
    assert world.calls == 2


def test_predicted_objective_is_independent_of_future_actual_values():
    estimates = []
    for seconds in (1., 400.):
        engine, greedy, _, _ = unit([task(ready=0, deadline=10)], actual=seconds)
        greedy.dispatch()
        estimates.append(copy.deepcopy(greedy.decisions))
    assert estimates[0] == estimates[1]
    assert estimates[0][0]["estimated_objective_U_L_T"] == [0, 15., 10.]


def test_insertion_deadline_priority_capacity_and_deterministic_ties():
    engine, greedy, _, _ = unit([task("later", "a", 2, ready=0, deadline=200), task("urgent", "b", 2, ready=0, deadline=0)], capacity=2, shippers=2)
    greedy.dispatch()
    assert greedy.decisions[0]["task_ids"] == ["later"]  # L=0 dominates L=25.
    assert greedy.decisions[0]["shipper_id"] == "s1"
    assert greedy.decisions[1]["task_ids"] == ["urgent"]  # Expired is still collected.
    assert len({t for d in greedy.decisions for t in d["task_ids"]}) == 2
    assert all(d["quantity"] <= 2 for d in greedy.decisions)
    assert [d["estimated_objective_U_L_T"][0] for d in greedy.decisions] == [1, 0]
    assert engine.kpis()["completed_tasks"] == 0  # Objective already credits predicted completions.


def test_ties_do_not_depend_on_input_task_order():
    tasks = [task("z", "b", 1, ready=0, deadline=300), task("a", "a", 1, ready=0, deadline=300)]
    decisions = []
    for order in (tasks, tasks[::-1]):
        _, greedy, _, _ = unit(order, capacity=2, shippers=2)
        greedy.dispatch()
        decisions.append(greedy.decisions)
    assert decisions[0] == decisions[1]


def test_deadline_changes_visit_order_when_all_tasks_can_be_served():
    # Both tasks fit. The urgent task must precede the later-deadline visit.
    engine, greedy, _, _ = unit([task("z_urgent", "b", 1, ready=0, deadline=20), task("a_later", "a", 1, ready=0, deadline=200)], capacity=2)
    greedy.dispatch()
    assert greedy.decisions[0]["task_ids"] == ["z_urgent", "a_later"]
    assert greedy.decisions[0]["estimated_objective_U_L_T"] == [0, 0., 15.]


def test_batched_shop_wait_and_service_not_per_task_base_charge():
    engine, greedy, _, _ = unit([task("a", quantity=1, ready=0, deadline=300), task("b", quantity=1, ready=100, deadline=300)], capacity=2)
    greedy.dispatch()
    d = greedy.decisions[0]
    assert len(d["stops"]) == 1
    assert d["quantity"] == 2
    assert set(d["predicted_pickup_completions"].values()) == {at(120).isoformat()}
    assert utc_time(d["predicted_unloaded_at"]) == at(137)


def test_horizon_includes_depot_return_and_unload():
    engine, greedy, _, _ = unit([task(ready=0, deadline=0)], horizon=41)
    # Pickup 25 + return 5 + unload 12 = 42, so cannot submit.
    assert greedy.dispatch() == []
    assert greedy.estimated_objective() == [1, 0., 0.]
    drive(engine, greedy)
    assert engine.finished and not engine.result()["trips"]


def test_multi_trip_unload_and_no_duplicate_assignment():
    engine, greedy, _, _ = unit([task("a", quantity=2, ready=0, deadline=300), task("b", quantity=2, ready=0, deadline=300)], capacity=2)
    stats = drive(engine, greedy)
    simulation = engine.result()
    assert simulation["kpi"]["completed_tasks"] == 2
    assert simulation["kpi"]["completed_trips"] == 2
    assert simulation["kpi"]["delivered_quantity"] == 4
    assert simulation["state"]["shippers"][0]["current_load"] == 0
    assert stats["event_advance_calls"] < 30
    validate_invariants(simulation, greedy.decisions)


def test_releases_and_availability_trigger_event_driven_dispatch():
    engine, greedy, _, _ = unit([task(), task("future", release=200, ready=200, deadline=300)])
    stats = drive(engine, greedy)
    assert engine.kpis()["completed_tasks"] == 2
    assert [d["task_ids"] for d in greedy.decisions] == [["t1"], ["future"]]
    assert utc_time(greedy.decisions[1]["now"]) == at(200)
    assert stats["event_advance_calls"] < 30
    assert greedy.planning_calls == 4  # Initial, two unloads, and the later release.


def test_no_feasible_trip_or_no_shipper_terminates():
    engine, greedy, _, _ = unit([task(quantity=10)])
    stats = drive(engine, greedy)
    assert engine.finished and engine.kpis()["unserved_tasks"] == 1
    assert stats["event_advance_calls"] == 1
    assert greedy.planning_calls == 1


def test_unreleased_tasks_beyond_horizon_do_not_change_decisions():
    plans = []
    for future in ([], [task("hidden", quantity=100, release=600, ready=700, deadline=700)]):
        engine, greedy, _, _ = unit([task(), *future])
        drive(engine, greedy)
        plans.append(greedy.decisions)
        assert engine.kpis()["released_tasks"] == 1
        assert "hidden" not in {t["task_id"] for t in greedy.observe()["tasks"]}
    assert plans[0] == plans[1]


def test_snapshot_reused_within_a_dispatch_epoch():
    engine, greedy, _, router = unit([task("a", "a", 1, ready=0, deadline=200), task("b", "b", 1, ready=0, deadline=200)], capacity=2)
    greedy.dispatch()
    assert greedy.route_queries <= 6
    assert all(departure == START for _, _, departure in router.calls)


@pytest.fixture(scope="module")
def real_inputs():
    return RoutingService.from_artifacts(), ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")


def test_v1_selection_v2_default_and_no_silent_fallback(real_inputs, tmp_path):
    _, graph = real_inputs
    v1, info1 = make_traffic(graph, "v1", 7301)
    v2, info2 = make_traffic(graph, "v2", 7301)
    assert isinstance(v1, IndependentTraffic) and isinstance(v2, IndependentTrafficV2)
    assert info1["calibration_sha256"] is None and info2["calibration_sha256"]
    with pytest.raises(FileNotFoundError):
        make_traffic(graph, "v2", 7301, tmp_path / "missing.json")
    with pytest.raises(ValueError, match="Unknown traffic_version"):
        make_traffic(graph, "v3", 7301)


def test_real_lightgbm_astar_online_replay_and_v2_execution(real_inputs, monkeypatch):
    routing, graph = real_inputs
    base = load_scenarios()[0]
    # Small unit scenario using actual frozen graph, model, locations and V2.
    scenario = replace(base, tasks=tuple(replace(t, release_time=START, ready_time=START, deadline=START + timedelta(hours=1)) for t in base.tasks[:3]))
    calls = []
    original = IndependentTrafficV2.traverse_seconds
    def recording(self, edge, departure):
        calls.append((tuple(edge), departure))
        return original(self, edge, departure)
    monkeypatch.setattr(IndependentTrafficV2, "traverse_seconds", recording)
    first = run_greedy(scenario, routing, graph)
    second = run_greedy(scenario, routing, graph)
    assert calls
    assert first["replay_sha256"] == second["replay_sha256"]
    assert first["traffic"]["traffic_version"] == "v2"
    assert first["simulation"]["kpi"]["completed_tasks"] == 3
    assert first["counts"]["invalid_plan_submissions"] == 0
    assert routing.cached_snapshot_count > 0
    assert all(e.get("snapshot_id") for e in first["simulation"]["events"] if e["event"] == "SHIPPER_DEPARTED")
    v1 = run_greedy(scenario, routing, graph, traffic_version="v1")
    assert v1["traffic"]["traffic_version"] == "v1"
    assert v1["simulation"]["kpi"]["finished"] and v1["simulation"]["kpi"]["completed_tasks"] == 3


@pytest.mark.parametrize("count", [30, 60, 100])
def test_locked_workload_evidence(count):
    path = ROOT / f"data/simulation/greedy/load_{count}_v2.json"
    assert path.is_file(), "Run python -m simulation.run_greedy before workload evidence tests"
    document = json.loads(path.read_text())
    for name, digest in {**document["input_sha256"], **document["code_sha256"]}.items():
        assert sha256(ROOT / name) == digest
    assert document["traffic"]["traffic_version"] == "v2"
    assert document["traffic"]["implementation"] == "simulation.traffic_v2.IndependentTrafficV2"
    assert document["traffic"]["seed"] == 7301
    assert document["replay"]["verified"] and len(set(document["replay"]["digests"])) == 1
    assert document["simulation"]["kpi"]["released_tasks"] == count
    assert document["counts"]["invalid_plan_submissions"] == 0
    deterministic = {key: document[key] for key in ("simulation", "decisions", "estimated_objective_U_L_T", "counts", "traffic", "invariants")}
    assert replay_digest(deterministic) == document["replay_sha256"]
    validate_invariants(document["simulation"], document["decisions"])
