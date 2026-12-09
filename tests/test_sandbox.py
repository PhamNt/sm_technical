"""Live execution parity, HTTP lifecycle and bounded isolated session state."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.sandbox import SessionView
from backend.app.replay import RoadGeometry
from backend.sandbox.session import LIMITS, LiveSession, SandboxError, SessionRegistry, create_live_session
from cache.test_phase6_final_audit import Router, World, START
from ml.preprocess import ROOT
from simulation.alns import ALNSOnlineDispatcher
from simulation.domain import Scenario, ServiceDurations, Shipper, Task
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import drive, validate_invariants
from simulation.run_greedy_fleet import run_greedy_fleet
from simulation.scenarios import load_scenarios


class GeometryRouter(Router):
    graph_sha256, model_sha256 = "unit_graph", "unit_model"

    def __init__(self):
        super().__init__({"depot": 0, "a": 5, "b": 8})
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        for node in self.nodes.values():
            graph.add_node(node, x=-74+node/10000, y=40.75)
        for u in graph:
            for v in graph:
                if u != v:
                    graph.add_edge(u, v, key=0, length=self.length((u,v,0)), highway="residential", oneway=True)
        self.geometry = RoadGeometry(graph)

    def route(self, a, b, departure):
        route = super().route(a, b, departure)
        route["geometry"] = self.geometry.route(route["directed_edge_keys"], route["road_nodes"][0])
        if route["geometry"]["type"] == "LineString":
            route["geometry"]["coordinates"] = [tuple(p) for p in route["geometry"]["coordinates"]]
        return route


def tiny_scenario():
    def task(tid, shop, release, deadline):
        return Task(tid, shop, 3, START+timedelta(seconds=release), START+timedelta(seconds=release), START+timedelta(seconds=deadline))
    return Scenario("load_30", START, START+timedelta(seconds=60),
                    (task("A","a",0,20), task("D","b",0,40), task("B","b",5,40), task("hidden","a",80,100)),
                    (Shipper("s1",10),Shipper("s2",10)), ServiceDurations(0,0,2,0))


def tiny_session(scenario_id="load_30", algorithm="greedy_fleet_v2", limits=None):
    routing = GeometryRouter()
    config = json.loads((ROOT/"config/alns.json").read_text())
    return LiveSession(tiny_scenario(), routing, World(routing), routing.geometry, algorithm, config, limits)


@pytest.mark.parametrize("algorithm", ["greedy_fleet_v2", "alns_online_v1"])
def test_irregular_steps_match_original_runner_and_drain_zero_duration_timestamp(algorithm):
    session = tiny_session(algorithm=algorithm)
    routing = GeometryRouter()
    scenario = tiny_scenario()
    engine = SimulationEngine(scenario, routing, World(routing))
    args = (engine.planner(), engine.depot.location_id, scenario.service)
    planner = FleetGreedyDispatcher(*args) if algorithm == "greedy_fleet_v2" else ALNSOnlineDispatcher(
        *args, configuration=json.loads((ROOT/"config/alns.json").read_text()))
    drive(engine, planner)
    for seconds in [1, 4, 1, 9, 2, 17, 26]:
        result = session.advance(seconds, session.revision, str(session.revision))
        assert all(START+timedelta(seconds=e[0]) > session.engine.now for e in session.engine._events) or session.engine.finished
        assert all(t["task_id"] != "hidden" for t in result["snapshot"]["tasks"])
        assert all(s["current_load_parcels"] <= 10 for s in result["snapshot"]["shippers"])
        m = result["snapshot"]["metrics"]
        assert m["picked_parcels"] == m["depot_unloaded_parcels"] + m["onboard_parcels"]
    assert session.engine.result() == engine.result()
    assert session.dispatcher.decisions == planner.decisions
    assert session.dispatcher.solution_history == planner.solution_history
    assert session.dispatcher.planning_calls == planner.planning_calls
    if algorithm == "alns_online_v1":
        assert session.dispatcher.search_history == planner.search_history
        assert session.dispatcher.search_history
    validate_invariants(session.engine.result(), session.dispatcher.decisions)
    assert session.engine.now == scenario.horizon
    with pytest.raises(SandboxError, match="horizon"):
        session.advance(1, session.revision, "past-horizon")


def test_snapshot_uses_live_partial_edge_distance_and_released_state():
    session = tiny_session()
    view = session.advance(1, 0, "one")["snapshot"]
    moving = next(s for s in view["shippers"] if s["state"] == "TRAVELLING")
    assert moving["position"]["fraction"] == pytest.approx(.2)
    assert moving["position"]["edge_id"] == "1:2:0"
    assert view["metrics"]["executed_travel_seconds"] == 1
    assert view["metrics"]["executed_distance_meters"] == 1
    assert [t["task_id"] for t in view["tasks"]] == ["A","D"]
    assert view["metrics"]["realized_objective_U_L_T"] is None


def test_concurrent_duplicate_is_exactly_once_and_conflicting_revision_is_rejected():
    session = tiny_session()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: session.advance(20, 0, "same"), range(2)))
    assert results[0] == results[1]
    assert session.revision == 1
    assert session.engine.now == START+timedelta(seconds=20)
    with pytest.raises(SandboxError) as conflict:
        session.advance(20, 0, "other")
    assert conflict.value.code == "revision_conflict"
    with pytest.raises(SandboxError) as mismatch:
        session.advance(21, 0, "same")
    assert mismatch.value.code == "idempotency_conflict"
    results[0]["snapshot"]["tasks"].clear()
    assert session.advance(20, 0, "same")["snapshot"]["tasks"]


def test_two_writers_with_same_revision_cannot_both_advance():
    session = tiny_session()
    def attempt(key):
        try: return session.advance(1, 0, key)["revision"]
        except SandboxError as error: return error.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["first","second"]))
    assert sorted(map(str,outcomes)) == ["1","revision_conflict"]
    assert session.engine.now == START+timedelta(seconds=1)


def test_independent_sessions_and_timestamp_budget():
    a, b = tiny_session(), tiny_session()
    untouched = b.read()
    a.advance(20, 0, "advance-a")
    assert b.read() == untouched
    assert a.engine._events is not b.engine._events
    assert a.engine._routing is not b.engine._routing
    assert a.engine._traffic is not b.engine._traffic
    assert a.dispatcher.evaluator._commitments is not b.dispatcher.evaluator._commitments
    limited = tiny_session(limits={**LIMITS,"max_events_per_advance":1})
    result = limited.advance(60,0,"bounded")
    assert not result["reached_target"]
    assert result["snapshot"]["at"] == (START+timedelta(seconds=5)).isoformat()
    assert limited.engine._events[0][0] > limited.engine._clock


def test_registry_limits_expiry_and_idempotent_create_delete():
    registry = SessionRegistry(tiny_session)
    first = registry.create("load_30","greedy_fleet_v2","create-1")
    assert registry.create("load_30","greedy_fleet_v2","create-1") == first
    second = registry.create("load_30","greedy_fleet_v2","create-2")
    with pytest.raises(SandboxError) as full:
        registry.create("load_30","greedy_fleet_v2","create-3")
    assert full.value.status == 429
    registry.delete(first["id"],0,"delete")
    registry.delete(first["id"],0,"delete")
    with pytest.raises(SandboxError) as closed:
        registry.create("load_30","greedy_fleet_v2","create-1")
    assert closed.value.status == 410
    session = registry.get(second["id"])
    session.last_used -= LIMITS["idle_timeout_seconds"]+1
    with pytest.raises(SandboxError): registry.get(second["id"])
    assert session.closed
    registry.close()


def test_old_idempotency_results_never_reapply_and_resource_limit_stops():
    session = tiny_session(limits={**LIMITS,"cached_responses":1})
    session.advance(1,0,"old")
    session.advance(1,1,"new")
    with pytest.raises(SandboxError) as expired: session.advance(1,0,"old")
    assert expired.value.code == "idempotency_expired"
    assert session.revision == 2
    exhausted = tiny_session(limits={**LIMITS,"max_event_log":2})
    with pytest.raises(SandboxError): exhausted.advance(1,0,"stop")


def test_failed_step_is_not_reexecuted_and_session_can_still_be_closed(monkeypatch):
    registry = SessionRegistry(tiny_session)
    created = registry.create("load_30","greedy_fleet_v2","create")
    session = registry.get(created["id"])
    def fail(*args): raise RuntimeError("unit failure")
    monkeypatch.setattr(session.engine, "advance", fail)
    with pytest.raises(SandboxError) as failed: session.advance(1,0,"failure")
    assert failed.value.code == "advance_failed"
    assert session.read()["status"] == "failed"
    with pytest.raises(SandboxError): session.advance(1,0,"failure")
    registry.delete(session.id,session.revision,"close-failed")


def test_api_validation_lifecycle_and_live_response_shape():
    routing = GeometryRouter()
    registry = SessionRegistry(tiny_session)
    with TestClient(create_app(routing,Mock(),registry)) as client:
        body = {"scenario_id":"load_30","algorithm":"greedy_fleet_v2","request_id":"new"}
        created = client.post('/sandbox/sessions',json=body)
        assert created.status_code == 201, created.text
        data = created.json();sid = data["id"]
        assert "replay_id" not in data["snapshot"]
        assert client.post('/sandbox/sessions',json=body).json() == data
        for seconds in [0,301,True,1.5]:
            assert client.post(f'/sandbox/sessions/{sid}/advance',json={"seconds":seconds,"expected_revision":0,"request_id":"bad"}).status_code == 422
        assert client.post('/sandbox/sessions',json={**body,"events":[]}).status_code == 422
        advanced = client.post(f'/sandbox/sessions/{sid}/advance',json={"seconds":20,"expected_revision":0,"request_id":"next"})
        assert advanced.status_code == 200,advanced.text
        assert advanced.json()["revision"] == 1
        assert client.get(f'/sandbox/sessions/{sid}').json()["snapshot"] == advanced.json()["snapshot"]
        assert client.delete(f'/sandbox/sessions/{sid}',params={"expected_revision":0,"request_id":"stale-delete"}).status_code == 409
        assert client.delete(f'/sandbox/sessions/{sid}',params={"expected_revision":1,"request_id":"delete"}).status_code == 204
        assert client.delete(f'/sandbox/sessions/{sid}',params={"expected_revision":1,"request_id":"delete"}).status_code == 204
        assert client.get(f'/sandbox/sessions/{sid}').status_code == 404


def test_real_manhattan_load30_matches_original_greedy_runner_without_writing_artifacts():
    # One small existing scenario, not the 300-case benchmark.
    original = run_greedy_fleet(next(s for s in load_scenarios() if s.scenario_id == "load_30"))
    session = create_live_session("load_30","greedy_fleet_v2")
    steps = 0
    while not session.engine.finished:
        session.advance(300, session.revision, f"real-{steps}")
        SessionView.model_validate(session.read())
        steps += 1
        assert steps <= 200
    assert session.engine.result() == original["simulation"]
    assert session.dispatcher.decisions == original["decisions"]
    assert session.dispatcher.solution_history == original["solution_history"]
    assert session.dispatcher.planning_calls == original["counts"]["planning_calls"]
    assert session.read()["snapshot"]["metrics"]["realized_objective_U_L_T"] == original["simulation"]["kpi"]["objective_lex_U_L_T"]
