import copy
import json
from datetime import timedelta

import networkx as nx
import numpy as np
import pytest

from ml.preprocess import ROOT, sha256
from backend.routing.service import RoutingService
from simulation.checks import replay_digest, run_demo
from simulation.domain import Scenario, ServiceDurations, Shipper, StopPlan, Task, TripPlan, utc_time
from simulation.engine import PlanRejected, SimulationEngine
from simulation.scenarios import SCENARIO_PATH, generate_scenario, load_scenarios, serialize_scenario
from simulation.traffic import IndependentTraffic

START = utc_time("2019-03-04 08:00:00")


@pytest.fixture(scope="session")
def simulation_routing():
    return RoutingService.from_artifacts()


def at(seconds):
    return START + timedelta(seconds=seconds)


def task(identifier="t1", quantity=2, release=0, ready=100, deadline=110, shop="a"):
    return Task(identifier, shop, quantity, at(release), at(ready), at(deadline))


class FixedTraffic:
    """Unit-test fixture only, not the real scenario's traffic realization."""
    def __init__(self):
        self.calls = 0
    def length(self, edge):
        if tuple(edge) not in {(u, v, 0) for u in (1, 2, 3) for v in (1, 2, 3) if u != v}:
            raise ValueError("unknown edge")
        return 100.
    def traverse_seconds(self, edge, departure):
        self.calls += 1
        return 50.
    def distance_during(self, edge, departure, until):
        return min(100., (until - departure).total_seconds() * 2)


class ScriptRouter:
    graph_sha256, model_sha256 = "fixture_graph", "fixture_model"
    def __init__(self, predicted=5.):
        self.predicted = predicted
        self.fail_destination = None
    def list_locations(self):
        return [{"id": name, "name": name, "type": "depot" if name == "depot" else "shop",
                 "road_node_id": node, "latitude": 40.75, "longitude": -73.99 + node / 10000}
                for node, name in ((1, "depot"), (2, "a"), (3, "b"))]
    def route(self, origin, destination, departure):
        if destination == self.fail_destination:
            raise ValueError("unavailable route")
        locations = {r["id"]: r for r in self.list_locations()}
        a, b = locations[origin], locations[destination]
        same = origin == destination
        edges = [] if same else [(a["road_node_id"], b["road_node_id"], 0)]
        selected = [{"u": u, "v": v, "key": k, "road_distance_m": 100., "predicted_edge_time_seconds": self.predicted} for u, v, k in edges]
        return {"origin": a, "destination": b, "road_nodes": [a["road_node_id"]] if same else [a["road_node_id"], b["road_node_id"]],
                "directed_edge_keys": edges, "selected_edges": selected, "predicted_travel_time_seconds": 0 if same else self.predicted,
                "road_distance_m": 0 if same else 100., "snapshot_id": "fixture_snapshot"}


def engine_for(tasks, horizon=500, capacity=3, predicted=5., service=None):
    scenario = Scenario("unit", START, at(horizon), tuple(tasks), (Shipper("s1", capacity), Shipper("s2", capacity)),
                        service or ServiceDurations(10, 5, 10, 1))
    return SimulationEngine(scenario, ScriptRouter(predicted), FixedTraffic())


def plan(identifier="t1", shipper="s1", shop="a"):
    return TripPlan(shipper, (StopPlan(shop, (identifier,)),))


def test_release_ready_wait_service_and_deadline_completion():
    engine = engine_for([task(), task("future", 1, 200, 200, 300)])
    api = engine.planner()
    assert [t["task_id"] for t in api.available_tasks()] == ["t1"]
    api.submit_trip(plan())
    engine.advance(at(25))
    state = api.state()
    assert state["shippers"][0]["current_location"] is None
    assert state["shippers"][0]["road_node_id"] == 1  # Not teleported to destination.
    assert "future" not in {t["task_id"] for t in state["tasks"]}
    engine.advance(at(119))
    assert engine.kpis()["completed_tasks"] == 0
    engine.advance(at(120))
    kpi = engine.kpis()
    assert kpi["completed_tasks"] == 1 and kpi["total_lateness_seconds"] == 10
    assert kpi["waiting_seconds"] == 50
    stop = engine.result()["trips"][0]["stops"][0]
    assert utc_time(stop["arrival_time"]) == at(50)
    assert utc_time(stop["service_start_time"]) == at(100)
    assert utc_time(stop["service_end_time"]) == at(120)


def test_multiple_trips_unload_and_exact_final_kpis():
    engine = engine_for([task(), task("t2", 1, 200, 200, 300), task("pending", 1, 400, 400, 450), task("future", 1, 600, 600, 700)])
    engine.submit_trip(plan())
    with pytest.raises(ValueError): engine.objective()
    engine.advance(at(175))
    assert engine.planner().state()["shippers"][0]["state"] == "UNLOADING"
    assert engine.kpis()["delivered_quantity"] == 0 and engine.kpis()["onboard_quantity"] == 2
    engine.advance(at(200))
    assert engine.planner().state()["shippers"][0]["current_load"] == 0
    engine.submit_trip(plan("t2"))
    result = engine.run()
    kpi = result["kpi"]
    assert kpi["total_tasks"] == 4 and kpi["released_tasks"] == 3 and kpi["unreleased_tasks"] == 1
    assert kpi["completed_tasks"] == 2 and kpi["unserved_tasks"] == 1
    assert kpi["on_time_completed_tasks"] == 1 and kpi["late_completed_tasks"] == 1
    assert kpi["total_lateness_seconds"] == 10  # Pending overdue task is not counted late-completed.
    assert kpi["total_simulated_actual_travel_seconds"] == 200
    assert kpi["total_predicted_travel_seconds"] == 20 and kpi["total_travel_distance_m"] == 400
    assert kpi["number_of_trips"] == kpi["completed_trips"] == 2
    assert kpi["picked_quantity"] == kpi["delivered_quantity"] == 3 and kpi["onboard_quantity"] == 0
    assert kpi["objective_lex_U_L_T"] == [1, 10, 200]
    assert engine.objective() == (1, 10, 200)
    assert result["state"]["shippers"][0]["state"] == "IDLE"


@pytest.mark.parametrize("bad", ["duplicate", "future", "wrong_shop", "capacity", "unknown_task", "unknown_shipper", "no_return", "empty"])
def test_rejected_plans_are_atomic(bad):
    engine = engine_for([task("t1", 2), task("t2", 2), task("future", 1, 300, 300, 400)])
    candidate = {"duplicate": TripPlan("s1", (StopPlan("a", ("t1", "t1")),)),
                 "future": plan("future"), "wrong_shop": plan(shop="b"),
                 "capacity": TripPlan("s1", (StopPlan("a", ("t1", "t2")),)),
                 "unknown_task": plan("unknown"), "unknown_shipper": plan(shipper="unknown"),
                 "no_return": TripPlan("s1", (StopPlan("a", ("t1",)),), False), "empty": TripPlan("s1", ())}[bad]
    before, events = replay_digest(engine.result()), copy.deepcopy(engine._events)
    with pytest.raises(PlanRejected):
        engine.submit_trip(candidate)
    assert replay_digest(engine.result()) == before and engine._events == events
    assert not engine._trips


def test_route_preflight_failure_is_atomic():
    engine = engine_for([task()])
    engine._routing.fail_destination = "depot"  # First leg valid, return leg fails.
    before = replay_digest(engine.result())
    with pytest.raises(PlanRejected, match="plan not committed"):
        engine.submit_trip(plan())
    assert replay_digest(engine.result()) == before
    assert engine._traffic.calls == 0  # Preflight does not read future actual traffic.


def test_reservations_busy_shippers_and_completed_tasks_cannot_be_reassigned():
    engine = engine_for([task()])
    engine.submit_trip(plan())
    with pytest.raises(PlanRejected): engine.submit_trip(plan(shipper="s2"))
    with pytest.raises(PlanRejected): engine.submit_trip(plan())
    engine.advance(at(200))
    with pytest.raises(PlanRejected): engine.submit_trip(plan(shipper="s2"))
    assert engine.kpis()["completed_tasks"] == 1


def test_no_future_task_or_event_outcome_in_planner_view():
    engine = engine_for([task(), task("secret", 1, 300, 300, 400)])
    api = engine.planner()
    state = api.state()
    assert "secret" not in json.dumps(state)
    assert not hasattr(api, "traffic") and not hasattr(api, "events") and not hasattr(api, "result")
    state["tasks"][0]["quantity"] = 999
    assert api.available_tasks()[0]["quantity"] == 2
    api.estimate_route("depot", "a", at(300))
    assert engine._traffic.calls == 0
    with pytest.raises(ValueError): api.estimate_route("depot", "a", at(-1))


def test_prediction_values_do_not_define_execution_truth():
    results = []
    for predicted in (5., 25.):
        engine = engine_for([task()], predicted=predicted)
        engine.submit_trip(plan())
        results.append(engine.run())
    assert results[0]["kpi"]["total_simulated_actual_travel_seconds"] == results[1]["kpi"]["total_simulated_actual_travel_seconds"] == 100
    assert results[0]["kpi"]["total_predicted_travel_seconds"] == 10
    assert results[1]["kpi"]["total_predicted_travel_seconds"] == 50
    assert [(e["event"], e["time"]) for e in results[0]["events"]] == [(e["event"], e["time"]) for e in results[1]["events"]]


@pytest.mark.parametrize("horizon,actual,predicted,distance,picked,delivered", [(25,25,2.5,50,0,0), (75,50,5,100,0,0), (120,50,5,100,2,0), (175,100,10,200,2,0)])
def test_horizon_partial_execution_and_conservation(horizon, actual, predicted, distance, picked, delivered):
    engine = engine_for([task()], horizon=horizon)
    engine.submit_trip(plan())
    result = engine.run()
    kpi = result["kpi"]
    assert kpi["total_simulated_actual_travel_seconds"] == actual
    assert kpi["total_predicted_travel_seconds"] == predicted
    assert kpi["total_travel_distance_m"] == distance
    assert kpi["picked_quantity"] == picked and kpi["delivered_quantity"] == delivered
    assert kpi["picked_quantity"] == kpi["delivered_quantity"] + kpi["onboard_quantity"]
    assert kpi["completed_trips"] == 0 and kpi["unfinished_trips"] == 1
    assert result["events"][-1]["event"] == "SIMULATION_FINISHED"
    assert max(e["elapsed_seconds"] for e in result["events"]) <= horizon
    with pytest.raises(PlanRejected): engine.submit_trip(plan())
    assert replay_digest(engine.run()) == replay_digest(result)


def test_empty_unserviceable_scenarios_and_boundary_releases_terminate():
    empty = engine_for([], horizon=100)
    assert empty.run()["kpi"]["objective_lex_U_L_T"] == [0, 0, 0]
    oversized = engine_for([task(quantity=4)], horizon=100)
    assert not oversized.planner().available_tasks()[0]["serviceable_by_capacity"]
    with pytest.raises(PlanRejected): oversized.submit_trip(plan())
    assert oversized.run()["kpi"]["unserved_tasks"] == 1
    boundary = engine_for([task("at_end",1,100,100,200), task("after",1,101,101,201)], horizon=100)
    result = boundary.run()
    assert result["kpi"]["released_tasks"] == result["kpi"]["unserved_tasks"] == 1
    assert result["kpi"]["unreleased_tasks"] == 1
    assert result["events"][-2]["event"] == "TASK_RELEASED"


def test_clock_order_zero_configured_service_and_replay():
    results = []
    for _ in range(2):
        engine = engine_for([task(ready=0, deadline=200)], horizon=200, service=ServiceDurations(0,0,0,0))
        engine.submit_trip(plan())
        while engine.advance_next_event():
            pass
        result = engine.result()
        assert np.diff([e["elapsed_seconds"] for e in result["events"]]).min() >= 0
        assert result["kpi"]["delivered_quantity"] == 2
        results.append(result)
    assert replay_digest(results[0]) == replay_digest(results[1])
    with pytest.raises(ValueError): engine.advance(at(199))
    with pytest.raises(ValueError): engine.advance(at(201))


def test_concurrent_shippers_have_independent_positions_and_custody():
    engine = engine_for([task("one", 1, ready=0, deadline=200), task("two", 2, ready=0, deadline=200, shop="b")], horizon=200)
    engine.submit_trip(plan("one", "s1", "a"))
    engine.submit_trip(plan("two", "s2", "b"))
    result = engine.run()
    assert result["kpi"]["completed_tasks"] == 2 and result["kpi"]["completed_trips"] == 2
    assert result["kpi"]["total_simulated_actual_travel_seconds"] == 200
    assert result["kpi"]["picked_quantity"] == result["kpi"]["delivered_quantity"] == 3
    assert all(s["current_location"] == "depot" and s["current_load"] == 0 for s in result["state"]["shippers"])


def test_domain_time_and_quantity_validation():
    with pytest.raises(ValueError): task(quantity=0)
    with pytest.raises(ValueError): task(quantity=1.5)
    with pytest.raises(ValueError): task(ready=200, deadline=100)
    with pytest.raises(ValueError): utc_time("2019-03-10 02:30:00")
    with pytest.raises(ValueError): ServiceDurations(-1, 0, 0, 0)


def test_independent_traffic_is_keyed_order_independent_and_fifo(working):
    config = json.loads((ROOT / "config/simulation.json").read_text())["traffic"]
    bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
    traffic = IndependentTraffic(working, bbox, config, 7301)
    other_seed = IndependentTraffic(working, bbox, config, 7302)
    edges = list(working.edges(keys=True))[:10]
    first = {edge: traffic.traverse_seconds(edge, START) for edge in edges}
    for edge in reversed(edges): assert traffic.traverse_seconds(edge, START) == first[edge]
    assert any(traffic.traverse_seconds(e, START) != other_seed.traverse_seconds(e, START) for e in edges)
    edge = edges[0]
    entries = [at(s) for s in (899, 900, 901, 1799, 1800)]
    arrivals = [(entry-START).total_seconds() + traffic.traverse_seconds(edge, entry) for entry in entries]
    assert arrivals == sorted(arrivals)
    duration = traffic.traverse_seconds(edge, START)
    assert traffic.distance_during(edge, START, START+timedelta(seconds=duration)) == pytest.approx(traffic.length(edge), abs=1e-4)
    before = traffic.traverse_seconds(edge, START)
    config["reference_speed_kmh"]["secondary"] = 999
    assert traffic.traverse_seconds(edge, START) == before


def test_generated_load_scenarios_are_frozen_reproducible_and_fair():
    config = json.loads((ROOT / "config/simulation.json").read_text())
    scenarios = load_scenarios()
    assert [len(s.tasks) for s in scenarios] == [30,60,100]
    assert {s.traffic_seed for s in scenarios} == {7301}
    for scenario in scenarios:
        assert serialize_scenario(scenario) == serialize_scenario(generate_scenario(len(scenario.tasks), config))
        assert len(scenario.shippers) == 4 and all(s.capacity == 10 for s in scenario.shippers)
        assert all(1 <= t.quantity <= 5 and t.release_time <= t.ready_time <= t.deadline for t in scenario.tasks)
        assert max(t.release_time for t in scenario.tasks) - min(t.release_time for t in scenario.tasks) > timedelta(hours=4)


def test_real_routing_scripted_scenario_and_identical_replays(simulation_routing):
    a, b = run_demo(simulation_routing), run_demo(simulation_routing)
    assert a["kpi"]["finished"] and a["events"][-1]["event"] == "SIMULATION_FINISHED"
    assert replay_digest(a) == replay_digest(b)
    kpi = a["kpi"]
    assert kpi["completed_tasks"] == kpi["released_tasks"] == 4 and kpi["unserved_tasks"] == 0
    assert kpi["unreleased_tasks"] == 1 and kpi["completed_trips"] == 3
    assert kpi["picked_quantity"] == kpi["delivered_quantity"] == 14 and kpi["onboard_quantity"] == 0
    assert kpi["waiting_seconds"] > 0 and kpi["late_completed_tasks"] == 1
    assert kpi["total_predicted_travel_seconds"] != kpi["total_simulated_actual_travel_seconds"]
    assert kpi["objective_lex_U_L_T"] == [0, kpi["total_lateness_seconds"], kpi["total_simulated_actual_travel_seconds"]]
