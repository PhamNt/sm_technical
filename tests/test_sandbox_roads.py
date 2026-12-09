"""Directed road overlays, actual node routing, entry-frozen traffic and recovery."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.replay import RoadGeometry
from backend.sandbox.events import NewTaskCommand
from backend.sandbox.road_overlay import RoadBlockCommand, CongestionCommand
from backend.sandbox.session import LiveSession, SessionRegistry, SandboxError
from simulation.domain import Scenario, Shipper, Task, ServiceDurations
from simulation.checks import replay_digest
from ml.preprocess import ROOT
from test_sandbox import START, World


class DiamondRouting:
    graph_sha256, model_sha256 = "unit_diamond", "unit_forecast"
    def __init__(self):
        self.graph = nx.MultiDiGraph(crs="EPSG:4326")
        for n,(x,y) in {1:(0,0),2:(1,0),3:(2,0),4:(1,1)}.items(): self.graph.add_node(n,x=-74+x/10000,y=40.75+y/10000)
        for u,v,length in [(1,2,10),(2,3,10),(2,4,8),(4,3,8),(3,1,10),(3,2,10)]:
            self.graph.add_edge(u,v,key=0,length=float(length),predicted_edge_time_seconds=float(length),predicted_speed_mph=2.23694,highway="residential",oneway=True)
        self.geometry = RoadGeometry(self.graph)
    def list_locations(self):
        return [{"id":id,"name":id,"type":"depot" if id=="depot" else "shop","road_node_id":n,"latitude":self.graph.nodes[n]["y"],"longitude":self.graph.nodes[n]["x"]} for id,n in [("depot",1),("a",3),("b",2)]]
    def snapshot(self,departure): return SimpleNamespace(graph=self.graph,snapshot_id="unit_forecast")
    def length(self,edge): return self.graph.edges[tuple(edge)]["length"]
    def route(self,origin,destination,departure):
        locations = {p["id"]:p for p in self.list_locations()}
        nodes = nx.astar_path(self.graph,locations[origin]["road_node_id"],locations[destination]["road_node_id"],heuristic=lambda a,b:0,weight="predicted_edge_time_seconds")
        edges = [(u,v,0) for u,v in zip(nodes,nodes[1:])]
        return {"origin":locations[origin],"destination":locations[destination],"road_nodes":nodes,"directed_edge_keys":edges,
                "selected_edges":[{"u":u,"v":v,"key":k,"road_distance_m":self.length((u,v,k)),"predicted_edge_time_seconds":self.length((u,v,k))} for u,v,k in edges],
                "predicted_travel_time_seconds":sum(self.length(e) for e in edges),"road_distance_m":sum(self.length(e) for e in edges),
                "snapshot_id":"unit_forecast","geometry":self.geometry.route(edges,nodes[0])}


def setup(algorithm="greedy_fleet_v2", shippers=1, tasks=True):
    router = DiamondRouting()
    scenario = Scenario("load_30",START,START+timedelta(seconds=120),
                        (Task("A","a",2,START,START,START+timedelta(seconds=100)),) if tasks else (),
                        tuple(Shipper(f"s{i+1}",10) for i in range(shippers)),ServiceDurations(0,0,0,0))
    return LiveSession(scenario,router,World(router),router.geometry,algorithm,json.loads((ROOT/"config/alns.json").read_text()))


def road(session,edge="2:3:0",duration=40,kind="ROAD_BLOCK",**changes):
    cls = RoadBlockCommand if kind=="ROAD_BLOCK" else CongestionCommand
    return cls(**{"type":kind,"edge_id":edge,"duration_seconds":duration,"request_id":f"r{session.revision}","expected_revision":session.revision,**changes})


def advance(s,seconds): return s.advance(seconds,s.revision,f"advance-{s.revision}")


@pytest.mark.parametrize("algorithm",["greedy_fleet_v2","alns_online_v1"])
def test_block_reroutes_only_at_next_node_and_preserves_committed_tasks(algorithm):
    s = setup(algorithm)
    trip = copy.deepcopy(s.dispatcher.evaluator._commitments)
    base = copy.deepcopy(dict(s.geometry.graph.edges))
    s.submit_event(road(s))
    assert s.engine._moving["s1"]["edge"] == (1,2,0)
    assert s.engine._moving["s1"]["arrival"] == 10
    view = advance(s,10)
    assert s.engine._moving["s1"]["edge"] == (2,4,0)
    assert view["routes"]["features"][0]["properties"]["edge_ids"] == ["2:4:0","4:3:0"]
    assert s.engine._shippers["s1"].road_node_id == 2
    assert s.dispatcher.evaluator._commitments == trip
    assert dict(s.geometry.graph.edges) == base
    assert any(e["event"]=="ROAD_REROUTED" for e in s.engine._event_log)
    advance(s,110)
    assert s.engine.kpis()["delivered_quantity"] == 2
    assert s.engine.kpis()["picked_quantity"] == s.engine.kpis()["delivered_quantity"]+s.engine.kpis()["onboard_quantity"]


def test_forward_reverse_and_future_schedule_do_not_leak_to_routing_cache():
    s = setup()
    before = s.engine._routing.route("depot","a",s.engine.now)
    s.submit_event(road(s,scheduled_at=START+timedelta(seconds=5)))
    assert s.road_overlay.revision == 0
    assert s.engine._routing.route("depot","a",START+timedelta(seconds=90)) == before
    advance(s,5)
    routed = s.engine._routing.route("depot","a",s.engine.now)
    assert (2,3,0) not in routed["directed_edge_keys"]
    assert s.engine._routing.route("a","b",s.engine.now)["directed_edge_keys"] == [(3,2,0)]
    assert routed["snapshot_id"] != before["snapshot_id"]
    assert s.engine._routing._cache
    advance(s,40)
    assert not s.engine._routing._cache
    assert s.engine._routing.route("depot","a",s.engine.now)["directed_edge_keys"] == [(1,2,0),(2,3,0)]


def test_no_path_waits_without_teleport_and_recovers_after_expiration():
    s = setup()
    s.submit_event(road(s,duration=20))
    s.submit_event(road(s,edge="2:4:0",duration=30))
    before = copy.deepcopy(s.dispatcher.evaluator._commitments)
    view = advance(s,10)
    assert view["status"] == "active"
    assert s.engine._shippers["s1"].state == "WAITING_ROAD"
    assert s.engine._shippers["s1"].road_node_id == 2
    assert "s1" not in s.engine._moving
    assert view["snapshot"]["shippers"][0]["position"]["coordinates"] == s.geometry.node(2)
    advance(s,10)
    assert s.engine._moving["s1"]["edge"] == (2,3,0)
    assert s.engine._trips["trip_0001"].waiting_seconds == 10
    assert s.dispatcher.evaluator._commitments == before
    advance(s,100)
    assert s.engine.kpis()["delivered_quantity"] == 2


def test_expire_then_start_at_same_timestamp_does_not_allow_transient_entry():
    s = setup()
    s.submit_event(road(s,duration=20))
    s.submit_event(road(s,edge="2:4:0",duration=30))
    s.submit_event(road(s,duration=20,scheduled_at=START+timedelta(seconds=20)))
    advance(s,20)
    assert s.engine._shippers["s1"].state == "WAITING_ROAD"
    assert "s1" not in s.engine._moving
    advance(s,10)
    assert s.engine._moving["s1"]["edge"] == (2,4,0)
    assert s.engine._trips["trip_0001"].waiting_seconds == 20


def test_congestion_is_frozen_per_move_even_with_same_edge_and_entry_clock():
    s = setup(shippers=2)
    s.submit_event(road(s,edge="1:2:0",kind="TRAFFIC_CONGESTION",multiplier=3.,duration=5))
    s.submit_event(NewTaskCommand(shop_id="a",quantity=1,ready_delay_seconds=0,deadline_offset_seconds=100,expected_revision=s.revision,request_id="new"))
    assert s.engine._moving["s1"]["entered"] == s.engine._moving["s2"]["entered"] == 0
    assert s.engine._moving["s1"]["traffic_multiplier"] == 1
    assert s.engine._moving["s2"]["traffic_multiplier"] == 3
    assert s.engine._moving["s1"]["arrival"] == 10
    assert s.engine._moving["s2"]["arrival"] == 30
    view = advance(s,5)
    assert s.road_overlay.effect((1,2,0))["multiplier"] == 1
    assert view["snapshot"]["metrics"]["executed_distance_meters"] == pytest.approx(5+5/3)
    assert view["snapshot"]["shippers"][1]["position"]["fraction"] == pytest.approx(1/6)
    assert s.engine._moving["s2"]["arrival"] == 30
    advance(s,115)
    assert s.engine.kpis()["delivered_quantity"] == 3


def test_overlap_uses_or_for_block_and_max_for_congestion():
    s = setup()
    s.submit_event(road(s,duration=10))
    s.submit_event(road(s,duration=20))
    s.submit_event(road(s,kind="TRAFFIC_CONGESTION",multiplier=2.,duration=15))
    s.submit_event(road(s,kind="TRAFFIC_CONGESTION",multiplier=4.,duration=25))
    assert s.road_overlay.effect((2,3,0)) == {"blocked":True,"multiplier":4.}
    advance(s,10)
    assert s.road_overlay.effect((2,3,0))["blocked"]
    advance(s,10)
    assert s.road_overlay.effect((2,3,0)) == {"blocked":False,"multiplier":4.}
    advance(s,5)
    assert s.road_overlay.effect((2,3,0)) == {"blocked":False,"multiplier":1.}


def test_block_on_current_edge_allows_completion_and_congestion_reroutes_at_node():
    s = setup()
    s.submit_event(road(s,edge="1:2:0",duration=40))
    s.submit_event(road(s,kind="TRAFFIC_CONGESTION",multiplier=3.,duration=40))
    advance(s,9)
    assert s.engine._moving["s1"]["edge"] == (1,2,0)
    assert s.read()["snapshot"]["shippers"][0]["position"]["fraction"] == pytest.approx(.9)
    advance(s,1)
    assert s.engine._moving["s1"]["edge"] == (2,4,0)
    assert s.engine._trips["trip_0001"].actual_travel_seconds == 10


def test_parallel_key_is_independent_and_horizon_never_starts_another_traversal():
    r = DiamondRouting()
    r.graph.add_edge(2,3,key=1,length=12.,predicted_edge_time_seconds=12.,predicted_speed_mph=2.23694,highway="residential",oneway=True)
    r.geometry = RoadGeometry(r.graph)
    scenario = Scenario("load_30",START,START+timedelta(seconds=120),(),(Shipper("s1",10),),ServiceDurations(0,0,0,0))
    s = LiveSession(scenario,r,World(r),r.geometry,"greedy_fleet_v2")
    s.submit_event(road(s))
    assert s.engine._routing.route("depot","a",s.engine.now)["directed_edge_keys"] == [(1,2,0),(2,3,1)]
    stopped = setup()
    stopped.submit_event(road(stopped,duration=120))
    stopped.submit_event(road(stopped,edge="2:4:0",duration=120))
    advance(stopped,120)
    assert stopped.engine.finished
    assert not stopped.engine._moving
    assert stopped.engine._shippers["s1"].state == "WAITING_ROAD"
    assert not [e for e in stopped.engine._event_log if e["event"]=="ROAD_RESUMED"]


@pytest.mark.parametrize("algorithm",["greedy_fleet_v2","alns_online_v1"])
def test_pending_tasks_are_infeasible_while_closed_then_dispatch_after_unblock(algorithm):
    s = setup(algorithm,tasks=False)
    s.submit_event(road(s,edge="1:2:0",duration=20))
    s.submit_event(NewTaskCommand(shop_id="a",quantity=2,ready_delay_seconds=0,deadline_offset_seconds=100,expected_revision=s.revision,request_id="pending"))
    assert not s.engine._trips
    assert s.engine.planning_state()["tasks"][0]["status"] == "PENDING"
    advance(s,20)
    assert s.engine.planning_state()["tasks"][0]["status"] == "ASSIGNED"
    assert s.engine._moving["s1"]["edge"] == (1,2,0)


def test_duplicate_validation_and_two_sessions_are_isolated():
    a,b = setup(),setup()
    before = b.read()
    body = road(a)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _:a.submit_event(body),range(2)))
    assert results[0] == results[1]
    assert a.revision == 1 and len(a.road_overlay.events)==1
    assert b.read() == before
    stable = replay_digest(a.read())
    with pytest.raises(SandboxError): a.submit_event(road(a,edge="3:4:0"))
    assert replay_digest(a.read()) == stable
    with pytest.raises(SandboxError): a.submit_event(road(a,duration=121))
    assert replay_digest(a.read()) == stable
    assert a.engine._routing._cache is not b.engine._routing._cache


def test_http_schema_and_horizon_validate_without_mutation():
    registry = SessionRegistry(lambda sid,alg:setup(alg))
    with TestClient(create_app(DiamondRouting(),Mock(),registry)) as client:
        created=client.post('/sandbox/sessions',json={"scenario_id":"load_30","algorithm":"greedy_fleet_v2","request_id":"create"}).json()
        sid=created["id"]
        body={"type":"TRAFFIC_CONGESTION","edge_id":"2:3:0","duration_seconds":10,"multiplier":2,"expected_revision":0,"request_id":"event"}
        for change in [{"multiplier":1},{"multiplier":6},{"multiplier":True},{"duration_seconds":0},{"duration_seconds":True},{"edge_id":"2:3"},{"scheduled_at":"2019-03-04T08:00:00"}]:
            assert client.post(f'/sandbox/sessions/{sid}/events',json={**body,**change}).status_code==422
            assert client.get(f'/sandbox/sessions/{sid}').json()==created
        accepted=client.post(f'/sandbox/sessions/{sid}/events',json=body)
        assert accepted.status_code==201,accepted.text
        assert accepted.json()["event"]["status"]=="active"
        assert accepted.json()["session"]["road_overlay"]["revision"]==1
