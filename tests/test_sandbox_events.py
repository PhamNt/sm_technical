"""NEW_TASK lifecycle, authoring visibility, ordering and atomic command boundaries."""
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.sandbox import SessionView
from backend.sandbox.events import NewTaskCommand
from backend.sandbox.session import LIMITS, LiveSession, SandboxError, SessionRegistry
from simulation.alns import ALNSOnlineDispatcher
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import drive, validate_invariants
from test_sandbox import GeometryRouter, World, START, tiny_session


def command(session, **changes):
    return NewTaskCommand(**{"shop_id":"a", "quantity":2, "ready_delay_seconds":0,
                            "deadline_offset_seconds":40, "expected_revision":session.revision,
                            "request_id":"new", **changes})


def frozen(session):
    return copy.deepcopy({"result": session.engine.result(), "queue": session.engine._events,
                          "tasks": session.engine._tasks, "sequence": session.engine._sequence,
                          "previous":session.previous,"revision":session.revision,"requests":session.requests,
                          "responses":session.responses,"schedule":session.engine.task_events,
                          "decisions":session.dispatcher.decisions,"history":session.dispatcher.solution_history,
                          "commitments":session.dispatcher.evaluator._commitments})


@pytest.mark.parametrize("algorithm", ["greedy_fleet_v2","alns_online_v1"])
def test_immediate_task_runs_real_dispatcher_and_preserves_existing_commitments(algorithm):
    session = tiny_session(algorithm=algorithm)
    commitments = copy.deepcopy(session.dispatcher.evaluator._commitments)
    response = session.submit_event(command(session, task_id="instant"))
    assert response["event"]["status"] == "applied"
    assert datetime.fromisoformat(response["event"]["applied_at"]) == START
    assert session.engine.now == START
    assert session.engine._tasks["instant"].status == "ASSIGNED"
    assert any("instant" in decision["task_ids"] for decision in session.dispatcher.decisions)
    for trip_id, commitment in commitments.items():
        assert session.dispatcher.evaluator._commitments[trip_id] == commitment
    session.advance(60, session.revision, "finish")
    result = session.engine.result()
    assert result["state"]["finished"]
    assert session.engine._tasks["instant"].status == "COMPLETED"
    assert sum(e["event"] == "TASK_RELEASED" and e.get("task_id") == "instant" for e in result["events"]) == 1
    assert sum(e["event"] == "PICKUP_COMPLETED" and "instant" in e.get("task_ids",[]) for e in result["events"]) == 1
    validate_invariants(result,session.dispatcher.decisions)
    assert result["kpi"]["picked_quantity"] == result["kpi"]["delivered_quantity"]+result["kpi"]["onboard_quantity"]


def test_scheduled_task_is_not_visible_to_planner_or_snapshot_before_release():
    session = tiny_session()
    before = session.dispatcher.observe()
    calls = session.dispatcher.planning_calls
    response = session.submit_event(command(session, task_id="later", scheduled_at=START+timedelta(seconds=10)))
    assert response["event"]["source"] == "scenario"
    assert response["event"]["status"] == "scheduled"
    assert session.dispatcher.observe() == before
    assert session.dispatcher.planning_calls == calls
    assert "later" not in {t["task_id"] for t in response["session"]["snapshot"]["tasks"]}
    assert session.engine._tasks["later"].status == "UNRELEASED"
    session.advance(9,session.revision,"before")
    assert "later" not in {t["task_id"] for t in session.dispatcher.observe()["tasks"]}
    result = session.advance(1,session.revision,"release")
    assert "later" in {t["task_id"] for t in result["snapshot"]["tasks"]}
    assert result["event_schedule"][0]["status"] == "applied"
    assert datetime.fromisoformat(result["event_schedule"][0]["applied_at"]) == START+timedelta(seconds=10)


@pytest.mark.parametrize("algorithm", ["greedy_fleet_v2","alns_online_v1"])
def test_all_simultaneous_releases_precede_dispatch_and_tie_order_is_accepted_order(algorithm):
    session = tiny_session(algorithm=algorithm)
    for i in [2,1]:
        session.submit_event(command(session, task_id=f"new-{i}", request_id=f"schedule-{i}",
                                     scheduled_at=START+timedelta(seconds=5)))
    seen = []
    original = session.dispatcher.dispatch
    def dispatch():
        seen.append((session.engine._clock,{t["task_id"] for t in session.dispatcher.observe()["tasks"]}))
        return original()
    session.dispatcher.dispatch = dispatch
    session.advance(5, session.revision, "same-timestamp")
    releases = [e for e in session.engine._event_log if e["event"] == "TASK_RELEASED" and e["elapsed_seconds"] == 5]
    assert [e["task_id"] for e in releases] == ["B","new-2","new-1"]
    assert all({"B","new-1","new-2"} <= tasks for at,tasks in seen if at == 5)
    assert seen
    assert session.engine._events[0][0] > 5


@pytest.mark.parametrize("changes", [
    {"shop_id":"missing"}, {"shop_id":"depot"}, {"ready_delay_seconds":41},
    {"scheduled_at":START-timedelta(seconds=1)}, {"scheduled_at":START+timedelta(seconds=60)},
    {"scheduled_at":START+timedelta(seconds=30),"deadline_offset_seconds":31},
    {"deadline_offset_seconds":61}, {"task_id":"A"}, {"task_id":"hidden"},
])
def test_invalid_semantics_cannot_mutate_any_execution_or_command_state(changes):
    session = tiny_session()
    before = frozen(session)
    with pytest.raises(SandboxError): session.submit_event(command(session,**changes))
    assert frozen(session) == before


def test_duplicate_idempotency_is_exactly_once_and_request_keys_cannot_cross_operations():
    session = tiny_session()
    body = command(session)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b = list(pool.map(lambda _:session.submit_event(body),range(2)))
    assert a == b
    assert session.revision == 1
    assert len(session.engine.task_events) == 1
    assert len([e for e in session.engine._event_log if e["event"] == "NEW_TASK_APPLIED"]) == 1
    with pytest.raises(SandboxError) as clash: session.advance(1,1,body.request_id)
    assert clash.value.code == "idempotency_conflict"
    with pytest.raises(SandboxError): session.submit_event(command(session, task_id=a["event"]["task_id"],request_id="different"))
    with pytest.raises(SandboxError): session.submit_event(body.model_copy(update={"quantity":3}))
    session.advance(1,1,"advance")
    assert session.submit_event(body) == a  # Immediate retry must not use the later clock.


def test_automatic_ids_skip_explicit_collisions_and_scheduled_reservations():
    session = tiny_session()
    session.submit_event(command(session, task_id="live_task_0002", scheduled_at=START+timedelta(seconds=5)))
    result = session.submit_event(command(session, request_id="auto"))
    assert result["event"]["task_id"] == "live_task_0003"
    assert len(session.engine._tasks) == 6


def test_event_limits_and_stale_revision_reject_without_mutation_and_sessions_stay_isolated():
    a,b = tiny_session(limits={**LIMITS,"max_new_tasks":1}),tiny_session()
    untouched = frozen(b)
    a.submit_event(command(a, task_id="one", scheduled_at=START+timedelta(seconds=10)))
    before = frozen(a)
    with pytest.raises(SandboxError) as full: a.submit_event(command(a, request_id="two"))
    assert full.value.status == 429
    assert frozen(a) == before
    with pytest.raises(SandboxError): a.submit_event(command(a, request_id="stale",expected_revision=0))
    assert frozen(a) == before
    assert frozen(b) == untouched


def test_api_validates_schema_before_mutation_and_does_not_add_a_replay_write_endpoint():
    registry = SessionRegistry(tiny_session)
    with TestClient(create_app(GeometryRouter(),Mock(),registry)) as client:
        created = client.post('/sandbox/sessions',json={"scenario_id":"load_30","algorithm":"greedy_fleet_v2","request_id":"create"}).json()
        sid = created["id"]
        baseline = frozen(registry.get(sid))
        body = {"type":"NEW_TASK","shop_id":"a","quantity":2,"ready_delay_seconds":0,"deadline_offset_seconds":40,"expected_revision":0,"request_id":"event"}
        for changes in [{"quantity":0},{"quantity":11},{"quantity":True},{"quantity":1.5},
                        {"deadline_offset_seconds":0},{"ready_delay_seconds":-1},{"scheduled_at":"2019-03-04T08:00:05"},
                        {"type":"ROAD_BLOCK"},{"ready_time":"2019-03-04T08:00:05Z"}]:
            response = client.post(f'/sandbox/sessions/{sid}/events',json={**body,**changes})
            assert response.status_code == 422,response.text
            assert frozen(registry.get(sid)) == baseline
        accepted = client.post(f'/sandbox/sessions/{sid}/events',json=body)
        assert accepted.status_code == 201,accepted.text
        assert client.post(f'/sandbox/sessions/{sid}/events',json=body).json() == accepted.json()
        SessionView.model_validate(accepted.json()["session"])
        assert client.post('/dashboard/replays/fixture/events',json=body).status_code in (404,405)


@pytest.mark.parametrize("algorithm",["greedy_fleet_v2","alns_online_v1"])
def test_dynamic_scheduled_input_matches_the_same_definition_present_in_original_scenario(algorithm):
    session = tiny_session(algorithm=algorithm)
    session.submit_event(command(session,task_id="extra",scheduled_at=START+timedelta(seconds=5),deadline_offset_seconds=40))
    task = copy.deepcopy(session.engine._tasks["extra"])
    base = session.engine._scenario
    scenario = replace(base,tasks=(*base.tasks,task))
    router = GeometryRouter()
    engine = SimulationEngine(scenario,router,World(router))
    args = (engine.planner(),engine.depot.location_id,scenario.service)
    dispatcher = FleetGreedyDispatcher(*args) if algorithm == "greedy_fleet_v2" else ALNSOnlineDispatcher(*args,configuration=copy.deepcopy(session.dispatcher.configuration))
    drive(engine,dispatcher)
    session.advance(60,session.revision,"finish")
    assert session.engine.planning_state() == engine.planning_state()
    assert session.engine.kpis() == engine.kpis()
    assert session.dispatcher.decisions == dispatcher.decisions
    assert session.dispatcher.solution_history == dispatcher.solution_history
