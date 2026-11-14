"""HTTP boundary, exact replay, and pickup-vs-depot semantics."""
import copy
import json
import threading
import time
from datetime import timedelta
from unittest.mock import patch

import networkx as nx
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Point

from backend.app.main import create_app
from backend.app.replay import (ALGORITHMS, ArtifactRepository, DashboardService, ReplayIndex,
                                RoadGeometry, final_metrics, instant)
from backend.routing.service import RoutingService
from cache.test_phase6_final_audit import Router, World, START, task, plan
from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import Scenario, Shipper, ServiceDurations
from simulation.engine import SimulationEngine
from simulation.solution import SolutionEvaluator
from simulation.run_greedy import make_traffic


def fixture_data():
    routing=Router({"depot":0,"a":5})
    scenario=Scenario("fixture",START,START+timedelta(seconds=25),
                     (task("picked","a",2,15),task("hidden","a",1,40)),(Shipper("s1",10),),ServiceDurations(0,0,10,0))
    scenario.tasks[1].release_time=scenario.tasks[1].ready_time=START+timedelta(seconds=20)
    world=World(routing,speed=.5)
    engine=SimulationEngine(scenario,routing,world)
    evaluator=SolutionEvaluator(engine.planner(),"depot",scenario.service)
    ctx=evaluator.context(); scheduled=evaluator.evaluate(ctx,(plan("s1",("a",["picked"])),)).schedules[0]
    tid=evaluator.submit(ctx,scheduled)
    simulation=engine.run()
    decision={"now":START.isoformat(),"trip_id":tid,"shipper_id":"s1","task_ids":["picked"],
              "stops":[{"location_id":"a","task_ids":["picked"]}],"predicted_return_at":scheduled.returned.isoformat(),
              "predicted_unloaded_at":scheduled.unloaded.isoformat()}
    run={"simulation":simulation,"decisions":[decision],"runtime":{"planner_seconds":.01,"total_execution_seconds":.1},
         "replay_sha256":"fixture-only"}
    from simulation.scenarios import serialize_scenario
    doc={"scenario":serialize_scenario(scenario),"greedy":copy.deepcopy(run),"alns":copy.deepcopy(run)}
    graph=nx.MultiDiGraph(crs="EPSG:4326")
    graph.add_node(1,x=-74.,y=40.75);graph.add_node(2,x=-73.999,y=40.75)
    graph.add_edge(1,2,key=0,length=5.,oneway=True,highway="residential")
    graph.add_edge(2,1,key=0,length=5.,oneway=True,highway="residential")
    # Consistent realistic coordinates for geometry assertions; fixture distances
    # retain the tiny independent Router/World test's declared edge lengths.
    original=routing.list_locations
    def locations():
        return [{**r,"latitude":40.75,"longitude":-74. if r["id"]=="depot" else -73.999} for r in original()]
    routing.list_locations=locations
    routing.model_sha256="fixture-model";routing.graph_sha256="fixture-graph"
    return doc,routing,RoadGeometry(graph)


class MemoryRepository(ArtifactRepository):
    def __init__(self,doc,routing):
        self.doc,self.routing=doc,routing
        self.original_digest=replay_digest(doc)
        self.rows={key:{"case_id":key,"scenario_sha256":"fixture-scenario","model_sha256":"fixture-model","graph_sha256":"fixture-graph",
                       "artifact_sha256":"fixture-artifact","traffic":{"calibration_sha256":"fixture-calibration","realization_id":"fixture-world",
                       "implementation":"unit-test-fixture","traffic_version":"v2"}} for key in ("fixture","other","third","fourth","fifth","sixth")}

    def catalog(self):return self.rows

    def document(self,case):
        self.row(case)
        assert replay_digest(self.doc)==self.original_digest
        return copy.deepcopy(self.doc)

    def scenario(self,case):
        s=self.doc["scenario"]
        return {"scenario_id":case,"task_count":2,"total_parcels":3,"deadline_minutes":15,"demand_seed":1,"traffic_seed":7301,
                "start_time":s["start_time"],"horizon":s["horizon"],"service_seconds":s["service"],"shippers":s["shippers"],
                "algorithms":list(ALGORITHMS),"provenance":self.provenance(self.row(case))}


@pytest.fixture
def fixture_service():
    doc,routing,geometry=fixture_data()
    svc=DashboardService(routing,MemoryRepository(doc,routing),geometry,lambda d:World(routing,.5))
    yield svc
    svc.close()


def ready(client,case="fixture",algorithm="greedy_fleet_v2",timeout=10):
    r=client.post("/dashboard/replays",json={"scenario_id":case,"algorithm":algorithm})
    assert r.status_code==202,r.text
    key=r.json()["replay_id"]
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        job=client.get("/dashboard/replays/"+key).json()
        if job["status"]=="ready":return key
        assert job["status"]!="failed",job
        time.sleep(.01)
    raise AssertionError("Replay preparation did not complete")


def test_api_fixture_pickup_completed_and_unload_after_horizon(fixture_service):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        key=ready(c)
        snap=c.get(f"/dashboard/replays/{key}/snapshot",params={"at":(START+timedelta(seconds=25)).isoformat()})
        assert snap.status_code==200,snap.text
        s=snap.json(); picked=next(t for t in s["tasks"] if t["task_id"]=="picked")
        assert picked["status"]=="COMPLETED" and picked["pickup_completed"] and not picked["depot_unloaded"]
        assert s["metrics"]["picked_parcels"]==s["metrics"]["onboard_parcels"]==2
        assert s["metrics"]["depot_unloaded_parcels"]==0 and s["metrics"]["unfinished_trips"]==1
        assert s["trips"][0]["status"]=="TRUNCATED_AT_HORIZON"
        assert s["shippers"][0]["state"]=="UNLOADING" and s["shippers"][0]["current_location"]=="depot"
        assert s["metrics"]["realized_objective_U_L_T"]==[1,0.,20.]


def test_no_future_tasks_actual_outcomes_or_optimizer_execution(fixture_service):
    with patch("simulation.run_greedy_fleet.run_greedy_fleet",side_effect=AssertionError("Optimizer ran")),patch("simulation.run_alns.run_alns",side_effect=AssertionError("Optimizer ran")):
        with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
            key=ready(c)
            initial=c.get(f"/dashboard/replays/{key}/snapshot").json()
            assert [t["task_id"] for t in initial["tasks"]]==["picked"]
            assert initial["tasks"][0]["pickup_completed_at"] is None
            assert initial["metrics"]["realized_objective_U_L_T"] is None
            assert initial["metrics"]["predicted_executed_travel_seconds"] is None
            events=c.get(f"/dashboard/replays/{key}/events").json()
            assert "hidden" not in json.dumps(initial)+json.dumps(events)
            routes=c.get(f"/dashboard/replays/{key}/routes").json()
            assert routes["features"][0]["properties"]["arrival_datetime"] is None
            assert c.get("/dashboard/traffic").status_code==404
            assert "tasks" not in c.get("/dashboard/scenarios/fixture").json()


def test_read_only_validation_boundary_and_invalid_requests_atomic(fixture_service):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        key=ready(c); url=f"/dashboard/replays/{key}/snapshot"
        before=c.get(url).json(); digest=replay_digest(fixture_service.repository.doc)
        # Even an Engine-acceptable but horizon-infeasible TripPlan has no HTTP
        # mutation path. No manual endpoint means the shared validator cannot be bypassed.
        body={"shipper_id":"s1","stops":[{"location_id":"a","task_ids":["picked"]}],"return_to_depot":True}
        assert c.post(f"/dashboard/replays/{key}/trips",json=body).status_code==405
        assert c.patch(url,json={"current_load":0,"objective":[0,0,0]}).status_code==405
        for field in ("actual_traffic","engine_state","objective","tasks","traffic_seed","max_iterations"):
            r=c.post("/dashboard/replays",json={"scenario_id":"fixture","algorithm":"greedy_fleet_v2",field:{}})
            assert r.status_code==422 and r.json()["detail"]["code"]=="request_validation_failed"
        assert c.post("/dashboard/replays",json={"scenario_id":"../../raw","algorithm":"greedy_fleet_v2"}).status_code==404
        assert c.get(url).json()==before and replay_digest(fixture_service.repository.doc)==digest


@pytest.mark.parametrize("bad",["2019-03-04T08:00:00","bad","2019-03-04T07:59:59-05:00","2019-03-04T08:00:26-05:00"])
def test_timestamp_validation(fixture_service,bad):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        key=ready(c)
        assert c.get(f"/dashboard/replays/{key}/snapshot",params={"at":bad}).status_code==422


def test_event_pagination_replay_seek_and_metric_units(fixture_service):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        key=ready(c); at=(START+timedelta(seconds=25)).isoformat()
        cursor=-1; found=[]
        while True:
            r=c.get(f"/dashboard/replays/{key}/events",params={"until":at,"after_index":cursor,"limit":2})
            assert r.status_code==200
            page=r.json(); found.extend(page["events"]);cursor=page["next_after_index"]
            if not page["has_more"]:break
        assert [e["index"] for e in found]==list(range(len(fixture_service.repository.doc["greedy"]["simulation"]["events"])))
        assert all(instant(e["time"])==START+timedelta(seconds=e["elapsed_seconds"]) for e in found)
        assert c.get(f"/dashboard/replays/{key}/events",params={"limit":501}).status_code==422
        first=c.get(f"/dashboard/replays/{key}/snapshot").json()
        c.get(f"/dashboard/replays/{key}/snapshot",params={"at":at})
        assert c.get(f"/dashboard/replays/{key}/snapshot").json()==first
        contract=c.get("/dashboard/contract").json()
        assert contract["units"]["distance"]=="meters" and contract["objective_contract"]=="released-fleet-v1"
        nav=c.get(f"/dashboard/replays/{key}/event-times").json()
        assert nav['scope']=='historical_event_navigation'
        assert set(nav)=={'scope','replay_id','times'}
        assert 'hidden' not in json.dumps(nav)
        assert [instant(t) for t in nav['times']]==sorted({instant(e['time']) for e in found})


def test_local_web_cors_preflight_and_schema(fixture_service):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        response=c.options('/dashboard/replays',headers={'Origin':'http://localhost:5173',
                           'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'})
        assert response.status_code==200
        assert response.headers['access-control-allow-origin']=='http://localhost:5173'
        assert c.get('/dashboard/contract',headers={'Origin':'https://unknown.example'}).headers.get('access-control-allow-origin') is None
        assert not fixture_service.jobs


def test_positions_follow_directed_road_geometry_and_past_distance_only(fixture_service):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        key=ready(c); at=START+timedelta(seconds=5)
        with patch.object(fixture_service.cache[key].traffic,"distance_during",wraps=fixture_service.cache[key].traffic.distance_during) as distance:
            body=c.get(f"/dashboard/replays/{key}/snapshot",params={"at":at.isoformat()}).json()
            assert all(call.args[2]<=at for call in distance.call_args_list)
        ship=body["shippers"][0]; pos=ship["position"]
        assert pos["edge_id"]=="1:2:0" and pos["fraction"]==pytest.approx(.5)
        assert fixture_service.geometry.lines[(1,2,0)].distance(Point(pos["coordinates"]))<1e-8
        assert body["metrics"]["executed_distance_meters"]==2.5
        features=c.get(f"/dashboard/replays/{key}/routes",params={"at":at.isoformat()}).json()["features"]
        assert features[0]["properties"]["edge_ids"]==["1:2:0"]
        assert features[0]["geometry"]["coordinates"][0]==[-74.,40.75]
        assert len(c.get("/dashboard/graph").json()["features"])==2
        assert c.get("/dashboard/locations").json()["features"][0]["geometry"]["type"]=="Point"


def test_comparison_rejects_different_inputs(fixture_service,monkeypatch):
    original=fixture_service.repository.result
    def mismatch(case,algorithm):
        result=original(case,algorithm)
        if algorithm=="alns_online_v1":result["provenance"]["traffic_realization_id"]="other-world"
        return result
    monkeypatch.setattr(fixture_service.repository,"result",mismatch)
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        r=c.get("/dashboard/comparisons/fixture")
        assert r.status_code==409 and r.json()["detail"]["code"]=="comparison_input_mismatch"


def test_job_queue_is_bounded_deduplicated_and_nonblocking(fixture_service,monkeypatch):
    gate=threading.Event();entered=threading.Event();original=fixture_service.repository.document
    def blocked(case):
        entered.set();gate.wait(5);return original(case)
    monkeypatch.setattr(fixture_service.repository,"document",blocked)
    try:
        with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
            first=c.post("/dashboard/replays",json={"scenario_id":"fixture","algorithm":"greedy_fleet_v2"})
            assert first.status_code==202 and entered.wait(1)
            assert c.get(f"/dashboard/replays/{first.json()['replay_id']}/snapshot").status_code==409
            assert c.post("/dashboard/replays",json={"scenario_id":"fixture","algorithm":"greedy_fleet_v2"}).json()["replay_id"]==first.json()["replay_id"]
            assert c.post("/dashboard/replays",json={"scenario_id":"fixture","algorithm":"alns_online_v1"}).status_code==202
            third=c.post("/dashboard/replays",json={"scenario_id":"other","algorithm":"greedy_fleet_v2"})
            assert third.status_code==429 and third.json()["detail"]["code"]=="replay_queue_full"
            gate.set()
    finally:gate.set()


def test_lru_eviction_and_failed_verification_are_explicit(fixture_service,monkeypatch):
    with TestClient(create_app(fixture_service.routing,fixture_service)) as c:
        keys=[ready(c,case) for case in ("fixture","other","third","fourth","fifth")]
        assert c.get('/dashboard/replays/'+keys[0]).json()["status"]=="evicted"
        assert len(fixture_service.cache)==4
        def corrupt(case):raise ValueError("corrupt artifact")
        monkeypatch.setattr(fixture_service.repository,"document",corrupt)
        key=c.post("/dashboard/replays",json={"scenario_id":"sixth","algorithm":"greedy_fleet_v2"}).json()["replay_id"]
        deadline=time.monotonic()+3
        while c.get('/dashboard/replays/'+key).json()["status"] not in ("failed",):
            assert time.monotonic()<deadline;time.sleep(.01)
        assert c.get('/dashboard/replays/'+key).json()["error"]["code"]=="replay_verification_failed"


@pytest.fixture(scope="module")
def real_service():
    routing=RoutingService.from_artifacts();svc=DashboardService(routing,repository=ArtifactRepository(routing,dataset="historical"))
    yield svc
    svc.close()


def test_actual_catalog_results_provenance_geometry_and_openapi(real_service):
    with TestClient(create_app(real_service.routing,real_service)) as c:
        rows=c.get("/dashboard/scenarios");assert rows.status_code==200,rows.text
        assert len(rows.json()["scenarios"])==48
        assert c.get("/dashboard/scenarios").json()==rows.json()
        case="n180_d30_g11001_t7302"
        result=c.get('/dashboard/comparisons/'+case);assert result.status_code==200,result.text
        assert result.json()["comparable"] and result.json()["outcome_alns"]=="win"
        g,a=result.json()["results"]
        assert g["metrics"]["onboard_parcels"]==10 and a["metrics"]["onboard_parcels"]==0
        assert g['simulated_horizon_seconds']==32400
        assert 'event_advance_calls' in g['execution_counts'] and 'event_advance_calls' not in g['runtime_seconds']
        graph=c.get("/dashboard/graph").json();assert len(graph["features"])==1068
        assert len({f["id"] for f in graph["features"]})==1068
        assert len(c.get('/dashboard/locations').json()["features"])==21
        key=ready(c,case,timeout=15)
        horizon=rows.json()['scenarios'][0]['horizon']
        snap=c.get(f'/dashboard/replays/{key}/snapshot',params={'at':horizon})
        assert snap.status_code==200,snap.text
        assert snap.json()['metrics']['onboard_parcels']==10
        assert snap.json()['trips'][-3:]
        moving=ready(c,'n180_d30_g11002_t7301',timeout=15)
        ships=c.get(f'/dashboard/replays/{moving}/snapshot',params={'at':horizon}).json()['shippers']
        ship=next(s for s in ships if s['state']=='TRAVELLING')
        assert ship['position']['edge_id']=='4443775465:42435642:0'
        assert ship['position']['fraction']==pytest.approx(.21331241549,abs=1e-6)
        schema=c.get('/openapi.json').json()
        assert 'Snapshot' in schema['components']['schemas']
        error_schema=schema['paths']['/dashboard/replays']['post']['responses']['422']['content']['application/json']['schema']
        assert error_schema['$ref'].endswith('/ErrorResponse')
        assert not any('submit' in path for path in schema['paths'])


@pytest.mark.parametrize("case",["n60_d15_g11001_t7301","n180_d30_g11001_t7302","n180_d30_g11002_t7301","n180_d30_g11002_t7302","n180_d60_g11002_t7302"])
def test_real_replay_horizon_matches_archived_kpi_and_partial_edges(case,working):
    routing=RoutingService.from_artifacts();repo=ArtifactRepository(routing,dataset="historical")
    doc=repo.document(case);before=replay_digest(doc);geometry=RoadGeometry(working)
    for algorithm in ALGORITHMS:
        world,_=make_traffic(working,'v2',doc['scenario']['traffic_seed'])
        replay=ReplayIndex(doc,algorithm,geometry,routing,world)
        result=replay.snapshot(replay.horizon,'test')
        expected=final_metrics(doc[ALGORITHMS[algorithm]]['simulation']['kpi'])
        for key in ('pickup_completed_tasks','depot_unloaded_parcels','onboard_parcels','unfinished_trips'):
            assert result['metrics'][key]==expected[key]
        for ship in result['shippers']:
            if ship['state']=='TRAVELLING':
                assert ship['position']['basis']=='traffic_v2_edge_interpolation'
                assert 0<ship['position']['fraction']<1
        replay.snapshot(replay.start,'test')
        assert replay.snapshot(replay.horizon,'test')==result
    assert replay_digest(doc)==before


def test_historical_inputs_and_results_unchanged():
    base=ROOT/'data/simulation/phase7_multiseed'
    manifest=json.loads((base/'manifest.json').read_text());verification=json.loads((base/'verification.json').read_text())
    for p,h in manifest['protected_sha256'].items():assert sha256(ROOT/p)==h
    for p,h in verification['output_sha256'].items():assert sha256(base/p)==h


def test_experiments_api_uses_verified_rows_without_running_optimizers():
    routing=RoutingService.from_artifacts()
    with patch('simulation.run_alns.run_alns',side_effect=AssertionError('Optimizer execution forbidden')):
        with TestClient(create_app(routing,DashboardService(routing,repository=ArtifactRepository(routing,dataset="historical")))) as client:
            response=client.get('/dashboard/experiments')
            assert response.status_code==200,response.text
            body=response.json()
            source=json.loads((ROOT/'data/simulation/phase7_multiseed/summary.json').read_text())
            assert body['case_count']==len(source['pairs'])==48
            assert [body[k] for k in ('wins','ties','losses')]==[source['outcomes'][k] for k in ('win','tie','loss')]
            assert len(body['by_workload'])==4 and len(body['by_deadline'])==3
            assert sum(c['greedy']['metrics']['onboard_parcels'] for c in body['cases'])==30
            assert sum(c['alns']['metrics']['onboard_parcels'] for c in body['cases'])==0
            assert sum(c['outcome_alns']=='loss' for c in body['cases'])==7
            for case,row in zip(body['cases'],source['pairs']):
                assert case['scenario_id']==row['case_id']
                assert case['greedy']['metrics']==final_metrics(row['greedy']['kpi'])


def test_all_96_run_records_have_exact_replay_horizon(working):
    routing=RoutingService.from_artifacts();repo=ArtifactRepository(routing,dataset="historical");geometry=RoadGeometry(working)
    checked=0
    for case in repo.catalog():
        doc=repo.document(case)
        for algorithm in ALGORITHMS:
            world,_=make_traffic(working,'v2',doc['scenario']['traffic_seed'])
            index=ReplayIndex(doc,algorithm,geometry,routing,world)
            final=index.snapshot(index.horizon,'verify-all')
            assert final['metrics']['realized_objective_U_L_T']==pytest.approx(doc[ALGORITHMS[algorithm]]['simulation']['kpi']['objective_lex_U_L_T'],abs=1e-5)
            assert all(instant(t['release_time'])<=index.horizon for t in final['tasks'])
            checked+=1
    assert checked==96
