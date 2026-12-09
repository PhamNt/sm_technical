"""Real safe-boundary outage execution, lifecycle and session command contracts."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.sandbox.events import NewTaskCommand
from backend.sandbox.shipper_events import ShipperCommand
from backend.sandbox.session import LiveSession, SessionRegistry, SandboxError
from simulation.domain import Scenario, Shipper, Task, ServiceDurations
from simulation.engine import PlanRejected
from ml.preprocess import ROOT
from test_sandbox_roads import setup, road, advance, DiamondRouting
from test_sandbox import START, World


def outage(s, sid="s1", duration=40, kind="SHIPPER_BREAKDOWN", **changes):
    return ShipperCommand(**{"type":kind,"shipper_id":sid,"duration_seconds":duration,
                             "expected_revision":s.revision,"request_id":f"shipper-{s.revision}",**changes})


def task(s, **changes):
    return NewTaskCommand(**{"shop_id":"a","quantity":2,"ready_delay_seconds":0,"deadline_offset_seconds":100,
                             "expected_revision":s.revision,"request_id":f"task-{s.revision}",**changes})


def assert_integrity(s):
    k = s.engine.kpis()
    assert k["picked_quantity"] == k["delivered_quantity"]+k["onboard_quantity"]
    assert all(0 <= ship.current_load <= ship.capacity <= 10 for ship in s.engine._shippers.values())
    for tid,t in s.engine._tasks.items():
        completed = [e for e in s.engine._event_log if e["event"]=="PICKUP_COMPLETED" and tid in e["task_ids"]]
        assert len(completed) <= 1
        if completed: assert t.pickup_completed_at >= t.ready_time
    for trip in s.engine._trips:
        assert len([e for e in s.engine._event_log if e["event"]=="UNLOAD_COMPLETED" and e["trip_id"]==trip]) <= 1


@pytest.mark.parametrize("algorithm",["greedy_fleet_v2","alns_online_v1"])
def test_idle_unavailable_blocks_new_assignment_then_recovers(algorithm):
    s = setup(algorithm,tasks=False)
    s.submit_event(outage(s,kind="SHIPPER_UNAVAILABLE",duration=20))
    s.submit_event(task(s))
    assert s.engine._shippers["s1"].state == "SHIPPER_UNAVAILABLE"
    assert not s.engine._trips
    advance(s,19)
    assert not s.engine._trips
    advance(s,1)
    assert s.engine._moving["s1"]["entered"] == 20
    advance(s,100)
    assert s.engine.kpis()["delivered_quantity"] == 2
    assert_integrity(s)


@pytest.mark.parametrize("algorithm",["greedy_fleet_v2","alns_online_v1"])
@pytest.mark.parametrize("kind",["SHIPPER_BREAKDOWN","SHIPPER_UNAVAILABLE"])
def test_in_transit_stops_at_next_node_and_resumes_exact_commitment(algorithm,kind):
    s = setup(algorithm)
    commitments = copy.deepcopy(s.dispatcher.evaluator._commitments)
    plan = copy.deepcopy(s.read()["snapshot"]["trips"][0]["stops"])
    advance(s,5)
    before = copy.deepcopy(s.engine._moving["s1"])
    event = s.submit_event(outage(s,kind=kind))["event"]
    assert s.engine._moving["s1"] == before
    assert s.read()["shipper_overlay"]["shippers"][0]["phase"] == "stopping_at_node"
    advance(s,5)
    view = s.read()
    assert not s.engine._moving and s.engine._shippers["s1"].road_node_id == 2
    assert view["snapshot"]["shippers"][0]["position"]["coordinates"] == s.geometry.node(2)
    assert view["snapshot"]["tasks"][0]["status"] == "ASSIGNED"
    advance(s,34)
    assert not s.engine._moving
    advance(s,1)
    assert s.engine._moving["s1"]["edge"] == (2,3,0)
    assert s.engine._moving["s1"]["entered"] == 45
    assert s.dispatcher.evaluator._commitments == commitments
    assert s.read()["snapshot"]["trips"][0]["stops"] == plan
    assert s.shipper_overlay.events[event["event_id"]].status == "expired"
    advance(s,75)
    assert s.engine.kpis()["delivered_quantity"] == 2
    assert s.engine._trips["trip_0001"].waiting_seconds == 35
    assert_integrity(s)


def test_short_outage_expires_before_safe_node_without_stopping_or_teleport():
    s = setup()
    s.submit_event(outage(s,duration=5))
    advance(s,5)
    assert s.engine._moving["s1"]["arrival"] == 10
    assert not s.shipper_overlay.active() and not s.engine.shipper_holds
    advance(s,5)
    assert s.engine._moving["s1"]["edge"] == (2,3,0)
    assert not [e for e in s.engine._event_log if e["event"]=="SHIPPER_STOPPED"]


def test_future_outage_has_no_planner_or_state_effect_until_start():
    a,b = setup(),setup()
    a.submit_event(outage(a,scheduled_at=START+timedelta(seconds=15)))
    assert a.shipper_overlay.revision == 0 and a.read()["shipper_overlay"]["shippers"] == []
    assert a.engine.planning_state() == b.engine.planning_state()
    assert a.dispatcher.solution_history == b.dispatcher.solution_history
    advance(a,14);advance(b,14)
    assert a.engine.planning_state() == b.engine.planning_state()
    advance(a,6)
    assert a.engine._shippers["s1"].road_node_id == 3
    assert not a.engine._moving and a.engine._tasks["A"].status == "ASSIGNED"
    advance(a,35)
    assert a.engine._tasks["A"].status == "COMPLETED"
    assert_integrity(a)


@pytest.mark.parametrize("second_start",[10,20])
def test_overlapping_events_and_same_timestamp_end_start_have_no_transient_resume(second_start):
    s = setup()
    s.submit_event(outage(s,duration=20))
    s.submit_event(outage(s,kind="SHIPPER_UNAVAILABLE",duration=20,scheduled_at=START+timedelta(seconds=second_start)))
    advance(s,20)
    assert s.engine._shippers["s1"].state == "SHIPPER_UNAVAILABLE"
    assert not [e for e in s.engine._event_log if e["event"]=="SHIPPER_RECOVERED"]
    advance(s,second_start)
    assert s.engine._moving["s1"]["entered"] == 20+second_start
    assert len([e for e in s.engine._event_log if e["event"]=="SHIPPER_RECOVERED"]) == 1
    assert len([e for e in s.engine._event_log if e["event"]=="SHIPPER_STOPPED"]) == 1
    assert_integrity(s)


@pytest.mark.parametrize("algorithm",["greedy_fleet_v2","alns_online_v1"])
def test_loaded_vehicle_recovers_without_duplicate_pickup_or_reassigning_its_cargo(algorithm):
    s=setup(algorithm)
    advance(s,21)
    assert s.engine._shippers["s1"].current_load==2
    stops=copy.deepcopy(s.read()["snapshot"]["trips"][0]["stops"])
    s.submit_event(outage(s,duration=40))
    s.submit_event(task(s,scheduled_at=START+timedelta(seconds=40),deadline_offset_seconds=60))
    advance(s,39)
    assert s.engine._shippers["s1"].current_load==2
    assert s.engine.kpis()["delivered_quantity"]==0
    assert len(s.engine._trips)==1
    assert s.read()["snapshot"]["trips"][0]["stops"]==stops
    assert_integrity(s)
    advance(s,1)
    assert s.engine._trips["trip_0001"].status=="COMPLETED"
    assert s.engine.kpis()["delivered_quantity"]==2
    assert len(s.engine._trips)==2
    advance(s,59)
    assert s.engine.kpis()["picked_quantity"]==s.engine.kpis()["delivered_quantity"]==4
    assert_integrity(s)


@pytest.mark.parametrize("road_end",[20,40])
def test_road_and_shipper_recovery_never_bypass_each_other(road_end):
    s = setup()
    s.submit_event(road(s,duration=road_end))
    s.submit_event(road(s,edge="2:4:0",duration=60))
    s.submit_event(outage(s,duration=15,scheduled_at=START+timedelta(seconds=15)))
    advance(s,29)
    assert not s.engine._moving and s.engine._shippers["s1"].state=="SHIPPER_UNAVAILABLE"
    advance(s,1)
    if road_end==40:
        assert s.engine._shippers["s1"].state=="WAITING_ROAD"
        advance(s,10)
    assert s.engine._moving["s1"]["edge"]==(2,3,0)
    advance(s,120-int(s.engine._clock))
    assert s.engine.kpis()["delivered_quantity"]==2
    assert_integrity(s)


def service_session():
    r = DiamondRouting()
    scenario=Scenario("load_30",START,START+timedelta(seconds=120),
                      (Task("A","a",2,START,START+timedelta(seconds=50),START+timedelta(seconds=110)),),
                      (Shipper("s1",10),),ServiceDurations(10,0,10,0))
    return LiveSession(scenario,r,World(r),r.geometry,"greedy_fleet_v2")


@pytest.mark.parametrize("start,end,pickup,unload",[(25,60,70,90),(55,80,60,100),(75,100,60,80),(25,40,60,80)])
def test_waiting_pickup_and_unload_keep_atomic_service_and_exactly_once_callbacks(start,end,pickup,unload):
    s = service_session()
    s.submit_event(outage(s,duration=end-start,scheduled_at=START+timedelta(seconds=start)))
    advance(s,120)
    t=s.engine._tasks["A"]
    assert t.pickup_completed_at==START+timedelta(seconds=pickup)
    assert s.engine._trips["trip_0001"].completed_at==START+timedelta(seconds=unload)
    assert s.engine.kpis()["delivered_quantity"]==2
    assert not s.engine.shipper_holds
    assert_integrity(s)


@pytest.mark.parametrize("loaded",[False,True])
def test_unrecovered_at_horizon_keeps_real_task_and_cargo_outcomes(loaded):
    s = setup()
    advance(s,21 if loaded else 5)
    s.submit_event(outage(s,duration=200))
    advance(s,120-int(s.engine._clock))
    view=s.read()
    assert s.engine.finished and not s.engine._moving
    assert view["shipper_overlay"]["shippers"][0]["phase"]=="horizon_stopped"
    assert s.engine._trips["trip_0001"].status=="TRUNCATED_AT_HORIZON"
    assert s.engine.kpis()["picked_quantity"]==(2 if loaded else 0)
    assert s.engine.kpis()["onboard_quantity"]==(2 if loaded else 0)
    assert s.engine.kpis()["delivered_quantity"]==0
    assert_integrity(s)


def test_concurrent_duplicate_invalid_revision_limits_and_session_isolation():
    a,b=setup(),setup()
    original=b.read()
    command=outage(a)
    with ThreadPoolExecutor(max_workers=2) as pool: replies=list(pool.map(lambda _:a.submit_event(command),range(2)))
    assert replies[0]==replies[1] and a.revision==1 and len(a.shipper_overlay.events)==1
    stable=a.read()
    for changes in [{"shipper_id":"other-session"},{"scheduled_at":START-timedelta(seconds=1)},
                    {"scheduled_at":START+timedelta(seconds=120)}]:
        with pytest.raises(SandboxError):a.submit_event(outage(a,**changes))
        assert a.read()==stable
    with pytest.raises(SandboxError): a.submit_event(outage(a,expected_revision=0))
    with pytest.raises(SandboxError): a.submit_event(outage(a,request_id=command.request_id))
    a.limits["max_shipper_events"]=1
    with pytest.raises(SandboxError): a.submit_event(outage(a))
    assert a.read()["revision"]==1 and b.read()==original
    assert a.engine.shipper_holds is not b.engine.shipper_holds


def test_active_idle_outage_also_rejects_direct_trip_submission():
    s=setup(tasks=False)
    s.submit_event(outage(s))
    from simulation.domain import TripPlan, StopPlan
    with pytest.raises(PlanRejected):s.engine.planner().submit_trip(TripPlan("s1",(StopPlan("a",("A",)),)))


def test_http_schema_rejects_invalid_input_without_mutating_state():
    registry=SessionRegistry(lambda sid,alg:setup(alg,tasks=False))
    with TestClient(create_app(DiamondRouting(),Mock(),registry)) as client:
        original=client.post('/sandbox/sessions',json={"scenario_id":"load_30","algorithm":"greedy_fleet_v2","request_id":"new"}).json()
        sid=original["id"]
        body={"type":"SHIPPER_UNAVAILABLE","shipper_id":"s1","duration_seconds":10,"expected_revision":0,"request_id":"outage"}
        for invalid in [{"shipper_id":"bad"},{"duration_seconds":0},{"duration_seconds":7201},{"duration_seconds":True},
                        {"duration_seconds":1.5},{"scheduled_at":"2019-03-04T08:00:00"},{"type":"BREAKDOWN"}]:
            assert client.post(f'/sandbox/sessions/{sid}/events',json={**body,**invalid}).status_code==422
            assert client.get(f'/sandbox/sessions/{sid}').json()==original
        applied=client.post(f'/sandbox/sessions/{sid}/events',json=body)
        assert applied.status_code==201,applied.text
        assert applied.json()["session"]["snapshot"]["shippers"][0]["state"]=="SHIPPER_UNAVAILABLE"
        assert applied.json()["session"]["shipper_overlay"]["revision"]==1
