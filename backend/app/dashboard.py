"""Thin dashboard HTTP adapter. No plan submission or writable simulation state."""
from fastapi import APIRouter, Query, Request
from pydantic import AwareDatetime

from backend.app.dashboard_models import (Comparison, EventPage, GeoCollection, ReplayJob, ReplayRequest,
                                         RunResult, ScenarioCatalog, ScenarioInfo, Snapshot, TripView, Algorithm, ErrorResponse, EventTimes, Experiments)
from backend.app.replay import DashboardError
from backend.app.dashboard_models import LateRiskResponse

router=APIRouter(prefix="/dashboard",tags=["dashboard-v1"],
                 responses={status:{"model":ErrorResponse} for status in (404,409,422,429,503)})
DEVELOPMENT_ORIGINS=("http://localhost:5173","http://127.0.0.1:5173")


def service(request):
    return request.app.state.dashboard


@router.get("/contract")
def contract():
    return {"api_version":"dashboard-v1","objective_contract":"released-fleet-v1",
            "development_origins":list(DEVELOPMENT_ORIGINS),
            "deadline":"pickup completion at shop","U":"released tasks without pickup completion at horizon",
            "L":"total pickup lateness seconds","T":"executed travel seconds through horizon, including partial edges",
            "depot_delivery":"separate; recorded at UNLOAD_COMPLETED, not at pickup or depot arrival",
            "cutoff":"No post-horizon drain. Active trips become TRUNCATED_AT_HORIZON; onboard load remains visible",
            "units":{"time":"seconds","distance":"meters","quantity":"parcels","coordinates":"[longitude,latitude], EPSG:4326"},
            "timestamp_policy":"ISO 8601 with explicit UTC offset; display zone America/New_York",
            "timeline":"Read-only verified artifact replay, at is inclusive; defaults to scenario start, never wall clock",
            "views":{"operational":"snapshot/events/trips/routes respect requested cutoff and released-only task visibility",
                     "catalog":"offline experiment metadata, including scenario totals; never supplied to a planner",
                     "results":"explicit final historical analytics; never supplied to a planner"},
            "positions":"Simulated V2 distance interpolation along projected OSM edge geometry, not GPS observations",
            "predicted_travel":"Committed leg forecast available during replay; executed-edge predicted aggregate available only at horizon/final results",
            "runtime":"Historical planner/total wall times; thinking time does not advance simulated time; execution origins differ",
            "execution":"Artifact replay only; no optimizer execution or manual TripPlan submission endpoint",
            "preparation_limits":{"workers":1,"outstanding_jobs":2,"cached_replays":4,"job_records":8},
            "errors":{"shape":{"detail":{"code":"stable_error_code","message":"description"}}}}


@router.get("/scenarios",response_model=ScenarioCatalog)
def scenarios(request:Request):
    repo=service(request).repository
    return {"scenarios":[repo.scenario(k) for k in repo.catalog()]}


@router.get("/scenarios/{scenario_id}",response_model=ScenarioInfo)
def scenario(scenario_id:str,request:Request):
    return service(request).repository.scenario(scenario_id)


@router.get("/graph",response_model=GeoCollection)
def graph(request:Request):
    return service(request).graph()


@router.get("/locations",response_model=GeoCollection)
def locations(request:Request):
    svc=service(request)
    svc.repository.catalog()
    return {"type":"FeatureCollection","features":[{"type":"Feature","id":p["id"],
            "geometry":{"type":"Point","coordinates":[p["longitude"],p["latitude"]]},
            "properties":{"location_id":p["id"],"role":p["type"],"road_node_id":p["road_node_id"],"name":p["name"]}}
            for p in svc.routing.list_locations()]}


@router.post("/replays",response_model=ReplayJob,status_code=202)
def prepare(body:ReplayRequest,request:Request):
    return service(request).prepare(body.scenario_id,body.algorithm)


@router.get("/replays/{replay_id}",response_model=ReplayJob)
def replay(replay_id:str,request:Request):
    return service(request).status(replay_id)


@router.get("/replays/{replay_id}/snapshot",response_model=Snapshot)
def snapshot(replay_id:str,request:Request,at:AwareDatetime|None=None):
    return service(request).read(replay_id,"snapshot",at,replay_id)


@router.get("/replays/{replay_id}/risk",response_model=LateRiskResponse)
def risk(replay_id:str,request:Request,at:AwareDatetime|None=None):
    return service(request).risk(replay_id,at)


@router.get("/replays/{replay_id}/events",response_model=EventPage)
def events(replay_id:str,request:Request,until:AwareDatetime|None=None,after_index:int=Query(-1,ge=-1),limit:int=Query(200,ge=1,le=500)):
    return service(request).read(replay_id,"event_page",until,after_index,limit,replay_id)


@router.get("/replays/{replay_id}/event-times",response_model=EventTimes)
def event_times(replay_id:str,request:Request):
    return service(request).read(replay_id,"event_times",replay_id)


@router.get("/experiments",response_model=Experiments)
def experiments(request:Request):
    return service(request).repository.experiments()


@router.get("/replays/{replay_id}/trips",response_model=list[TripView])
def trips(replay_id:str,request:Request,at:AwareDatetime|None=None):
    return service(request).read(replay_id,"snapshot",at,replay_id)["trips"]


@router.get("/replays/{replay_id}/routes",response_model=GeoCollection)
def routes(replay_id:str,request:Request,at:AwareDatetime|None=None):
    return service(request).read(replay_id,"routes",at)


@router.get("/scenarios/{scenario_id}/results/{algorithm}",response_model=RunResult)
def result(scenario_id:str,algorithm:Algorithm,request:Request):
    return service(request).repository.result(scenario_id,algorithm)


@router.get("/comparisons/{scenario_id}",response_model=Comparison)
def comparison(scenario_id:str,request:Request):
    repo=service(request).repository
    results=[repo.result(scenario_id,algorithm) for algorithm in ("greedy_fleet_v2","alns_online_v1")]
    inputs=("scenario_sha256","graph_sha256","model_sha256","calibration_sha256","traffic_realization_id","objective_contract")
    if any(results[0]["provenance"][k]!=results[1]["provenance"][k] for k in inputs):
        raise DashboardError(409,"comparison_input_mismatch","Runs do not have matching scenario/traffic/model inputs")
    g,a=(r["metrics"]["realized_objective_U_L_T"] for r in results)
    return {"scenario_id":scenario_id,"comparable":True,"matching_inputs":{k:results[0]["provenance"][k] for k in inputs},
            "outcome_alns":"win" if tuple(a)<tuple(g) else "loss" if tuple(a)>tuple(g) else "tie","results":results}
