"""Verified artifact replay. Owns replay caches, never an Engine or optimizer.

Positions between events integrate the frozen V2 field up to the requested time.
An incomplete leg's chosen path is reconstructed from its departure snapshot;
unexecuted edges have geometry only, never manufactured actual outcomes.
"""
import copy
import json
import logging
import math
import threading
from collections import Counter
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import osmnx as ox
from pyproj import Transformer
from shapely import transform

from backend.routing.graph import edge_geometry
from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import utc_time
from backend.app.dashboard_models import ReplayJob
from backend.app.late_risk import LazyRiskScorer, committed_rows, WARNINGS
from backend.app.replay_traffic import ReferenceReplayTraffic

ALGORITHMS = {"greedy_fleet_v2":"greedy", "alns_online_v1":"alns"}
OP_KEYS = ("baseline_version","algorithm","objective_contract","configuration","simulation","decisions","solution_history",
           "search_history","search_totals","estimated_solution_score_U_L_T","traffic","invariants","counts")


class DashboardError(Exception):
    def __init__(self, status, code, message):
        self.status,self.code,self.message = status,code,message
        super().__init__(message)


def instant(value):
    value = datetime.fromisoformat(value) if isinstance(value,str) else value
    if value.tzinfo is None or value.utcoffset() is None:
        raise DashboardError(422,"timezone_required","Use an ISO 8601 timestamp with UTC offset")
    return value.astimezone(timezone.utc)


def stamp(value):
    return value.isoformat() if value is not None else None


def edge_id(edge):
    return ":".join(map(str,edge))


def final_metrics(k):
    return {"released_tasks":k["released_tasks"],"pickup_completed_tasks":k["completed_tasks"],
            "unpicked_released_tasks":k["unserved_tasks"],"realized_objective_U_L_T":k["objective_lex_U_L_T"],
            "on_time_pickup_tasks":k["on_time_completed_tasks"],"late_pickup_tasks":k["late_completed_tasks"],
            "pickup_lateness_seconds":k["total_lateness_seconds"],"executed_travel_seconds":k["total_simulated_actual_travel_seconds"],
            "executed_distance_meters":k["total_travel_distance_m"],"picked_parcels":k["picked_quantity"],
            "depot_unloaded_parcels":k["delivered_quantity"],"onboard_parcels":k["onboard_quantity"],
            "started_trips":k["number_of_trips"],"completed_trips":k["completed_trips"],"unfinished_trips":k["unfinished_trips"],
            "committed_predicted_leg_seconds":k["committed_predicted_leg_seconds"],
            "predicted_executed_travel_seconds":k["total_predicted_travel_seconds"]}


class RoadGeometry:
    def __init__(self, graph):
        self.graph = graph
        self.lines = {tuple(map(int,(u,v,k))):edge_geometry(graph,u,v,k) for u,v,k in graph.edges(keys=True)}
        self.project = Transformer.from_crs(4326,32618,always_xy=True).transform
        self.unproject = Transformer.from_crs(32618,4326,always_xy=True).transform
        self.projected = {e:transform(line,self.project,interleaved=False) for e,line in self.lines.items()}

    def node(self, node):
        d = self.graph.nodes[node]
        return [float(d["x"]),float(d["y"])]

    def point(self, edge, fraction):
        p = transform(self.projected[edge].interpolate(fraction,normalized=True),self.unproject,interleaved=False)
        return [p.x,p.y]

    def route(self, edges, origin_node):
        coords = []
        for edge in edges:
            line = [list(c) for c in self.lines[edge].coords]
            if coords and coords[-1] != line[0]:
                raise ValueError("Disconnected directed edge geometries")
            coords.extend(line[1:] if coords else line)
        return {"type":"LineString","coordinates":coords} if coords else {"type":"Point","coordinates":self.node(origin_node)}

    def collection(self):
        features = [{"type":"Feature","id":edge_id(e),"geometry":{"type":"LineString","coordinates":[list(c) for c in line.coords]},
                     "properties":{"u":e[0],"v":e[1],"key":e[2],"length_meters":float(self.graph.edges[e]["length"]),
                                   "highway":self.graph.edges[e].get("highway")}} for e,line in self.lines.items()]
        return {"type":"FeatureCollection","features":features}


class ArtifactRepository:
    def __init__(self, routing, root=ROOT, dataset="auto"):
        self.root,self.routing = root,routing
        if dataset not in ("auto","historical","final"):
            raise ValueError("Unknown verified experiment dataset")
        final = root/"data/simulation/final_validation"
        verified_final = final/"verification.json"
        use_final = dataset == "final" or (dataset == "auto" and verified_final.exists()
                    and json.loads(verified_final.read_text())["status"] == "PASS")
        self.directory = final if use_final else root/"data/simulation/phase7_multiseed"
        self.expected_pairs = 300 if use_final else 48
        self.rows = None

    def catalog(self):
        if self.rows is None:
            verification = json.loads((self.directory/"verification.json").read_text())
            for name in ("summary.json","manifest.json"):
                if sha256(self.directory/name) != verification["output_sha256"][name]:
                    raise ValueError("Dashboard index SHA256 mismatch")
            manifest = json.loads((self.directory/"manifest.json").read_text())
            for path,digest in manifest["protected_sha256"].items():
                if sha256(self.root/path) != digest:
                    raise ValueError(f"Protected replay input changed: {path}")
            summary = json.loads((self.directory/"summary.json").read_text())
            if verification["status"] != "PASS" or summary["status"] != "PASS" or summary["completed_pairs"] != self.expected_pairs:
                raise ValueError(f"Need the complete verified {self.expected_pairs}-case dataset")
            self.rows = {r["case_id"]:r for r in summary["pairs"]}
            if len(self.rows) != self.expected_pairs:
                self.rows = None
                raise ValueError("Verified case count/identity mismatch")
        return self.rows

    def row(self, case):
        try:
            return self.catalog()[case]
        except KeyError as error:
            raise DashboardError(404,"scenario_not_found","Unknown allowed scenario ID") from error

    def document(self, case):
        row = self.row(case)
        path = (self.root/row["path"]).resolve()
        if not path.is_relative_to(self.root.resolve()) or sha256(path) != row["artifact_sha256"]:
            raise ValueError("Run artifact path/hash mismatch")
        doc = json.loads(path.read_text())
        if replay_digest(doc["scenario"]) != row["scenario_sha256"]:
            raise ValueError("Scenario SHA256 mismatch")
        for name in ALGORITHMS.values():
            run = doc[name]
            if replay_digest({k:run[k] for k in OP_KEYS if k in run}) != row[name]["replay_sha256"]:
                raise ValueError("Operational replay digest mismatch")
            if run["traffic"] != row["traffic"] or run["objective_contract"] != "released-fleet-v1":
                raise ValueError("Run provenance/contract mismatch")
            if run["simulation"]["kpi"] != row[name]["kpi"]:
                raise ValueError("Run KPI/index mismatch")
        if row["model_sha256"] != self.routing.model_sha256 or row["graph_sha256"] != self.routing.graph_sha256:
            raise ValueError("Routing/artifact provenance mismatch")
        return doc

    def provenance(self, row):
        return {"scenario_sha256":row["scenario_sha256"],"model_sha256":row["model_sha256"],"graph_sha256":row["graph_sha256"],
                "calibration_sha256":row["traffic"]["calibration_sha256"],"traffic_realization_id":row["traffic"]["realization_id"],
                "traffic_implementation":row["traffic"]["implementation"],"traffic_version":row["traffic"]["traffic_version"],
                "objective_contract":"released-fleet-v1","artifact_sha256":row["artifact_sha256"]}

    def scenario(self, case):
        row = self.row(case)
        # Header comes from the hash-locked generator configuration. Full task
        # definitions are read/verified only by replay preparation, never listed.
        cfg=json.loads((self.root/"config/simulation.json").read_text())
        start=utc_time(f"{cfg['day']} {cfg['start_hour']:02}:00:00")
        return {"scenario_id":case,"task_count":row["tasks"],"total_parcels":row["total_parcels"],
                "deadline_minutes":row["deadline_minutes"],"demand_seed":row["demand_seed"],"traffic_seed":row["traffic_seed"],
                "start_time":stamp(start),"horizon":row["greedy"]["kpi"]["comparison_horizon"],"service_seconds":cfg["service"],
                "shippers":[{"shipper_id":f"shipper_{i+1}","capacity":cfg["capacity"]} for i in range(cfg["shipper_count"])],
                "algorithms":list(ALGORITHMS),"provenance":self.provenance(row)}

    def result(self, case, algorithm):
        row = self.row(case)
        # Hash/digest verification is done before publishing final analytics too.
        doc = self.document(case)
        run = doc[ALGORITHMS[algorithm]]
        return {"replay_id":case+"__"+algorithm,"scenario_id":case,"algorithm":algorithm,"horizon":doc["scenario"]["horizon"],
                "metrics":final_metrics(run["simulation"]["kpi"]),
                "simulated_horizon_seconds":(instant(doc["scenario"]["horizon"])-instant(doc["scenario"]["start_time"])).total_seconds(),
                "runtime_seconds":{k:v for k,v in run["runtime"].items() if k.endswith("_seconds")},
                "execution_counts":{**run.get("counts",{}),**{k:v for k,v in run["runtime"].items() if not k.endswith("_seconds")}},
                "provenance":self.provenance(row),"operational_sha256":run["replay_sha256"]}

    def experiments(self):
        rows=list(self.catalog().values())
        cases=[]
        for row in rows:
            g,a=(tuple(row[name]["kpi"]["objective_lex_U_L_T"]) for name in ("greedy","alns"))
            outcome="win" if a<g else "loss" if a>g else "tie"
            if outcome!=row["alns_lexicographic_outcome"]:raise ValueError("Experiment outcome mismatch")
            cases.append({"scenario_id":row["case_id"],**{k:row[k] for k in ("tasks","deadline_minutes","demand_seed","traffic_seed")},
                          "execution_origin":row["origin"],"outcome_alns":outcome,"provenance":self.provenance(row),
                          **{name:{"metrics":final_metrics(row[name]["kpi"]),
                                   "planner_runtime_seconds":row[name]["runtime"]["planner_seconds"],
                                   "total_runtime_seconds":row[name]["runtime"]["total_execution_seconds"]} for name in ("greedy","alns")}})
        def groups(key):
            result=[]
            for value in sorted({row[key] for row in rows}):
                subset=[row for row in rows if row[key]==value];n=len(subset)
                counts=Counter(row["alns_lexicographic_outcome"] for row in subset)
                item={"key":str(value),"cases":n,"wins":counts["win"],"ties":counts["tie"],"losses":counts["loss"]}
                for name in ("greedy","alns"):
                    item[f"mean_{name}_lateness_seconds"]=math.fsum(r[name]["kpi"]["total_lateness_seconds"] for r in subset)/n
                    item[f"mean_{name}_travel_seconds"]=math.fsum(r[name]["kpi"]["total_simulated_actual_travel_seconds"] for r in subset)/n
                    item[f"mean_{name}_planner_seconds"]=math.fsum(r[name]["runtime"]["planner_seconds"] for r in subset)/n
                result.append(item)
            return result
        counts=Counter(c["outcome_alns"] for c in cases)
        return {"case_count":len(cases),"wins":counts["win"],"ties":counts["tie"],"losses":counts["loss"],
                "by_workload":groups("tasks"),"by_deadline":groups("deadline_minutes"),"cases":cases,
                "limitations":[f"{len(cases)} crossed cases share demand seeds, traffic seeds and workload prefixes; they are not independent samples",
                               "Traffic V2 is a data-informed synthetic simulation, not observed Manhattan traffic",
                               "Recorded runtimes mix historical serial runs and two-worker runs; not a controlled speedup estimate",
                               "No statistical significance or real-world traffic effectiveness claim"]}


class ReplayIndex:
    def __init__(self, doc, algorithm, geometry, routing, traffic):
        self.scenario = doc["scenario"]
        self.run = doc[ALGORITHMS[algorithm]]
        self.geometry,self.routing,self.traffic = geometry,routing,traffic
        self.start,self.horizon = instant(self.scenario["start_time"]),instant(self.scenario["horizon"])
        self.events = self.run["simulation"]["events"]
        self.decisions = self.run["decisions"]
        self.locations = {v["id"]:v for v in routing.list_locations()}
        self.depot = next(v["id"] for v in self.locations.values() if v["type"] == "depot")
        self.legs,self.spans = [],[]
        active,last_location = {},{s["shipper_id"]:self.depot for s in self.scenario["shippers"]}
        for event in self.events:
            sid = event.get("shipper_id")
            kind = event["event"]
            if kind == "SHIPPER_DEPARTED":
                leg = {"id":f"{event['trip_id']}:{event['index']}","shipper_id":sid,"trip_id":event["trip_id"],
                       "origin":last_location[sid],"destination":event["destination"],"departure":instant(event["time"]),
                       "snapshot_id":event["snapshot_id"],"predicted_seconds":event["predicted_travel_time_seconds"],"edges":[],"arrival":None}
                self.legs.append(leg); active[sid] = leg
            elif kind == "EDGE_ARRIVED":
                leg = active[sid]; edge = tuple(event["edge"])
                if edge not in geometry.lines:
                    raise ValueError("Unknown directed edge in trace")
                previous = leg.get("last_edge_at",leg["departure"])
                end = instant(event["time"])
                if abs((end-previous).total_seconds()-event["actual_travel_seconds"]) > 1e-5:
                    raise ValueError("Execution edge timing mismatch")
                self.spans.append({"shipper_id":sid,"trip_id":leg["trip_id"],"edge":edge,"start":previous,"end":end})
                leg["edges"].append(edge); leg["last_edge_at"] = end
            elif kind in ("SHIPPER_ARRIVED","DEPOT_ARRIVED"):
                leg = active.pop(sid)
                leg["arrival"] = instant(event["time"])
                last_location[sid] = leg["destination"]
        final_ships = {v["shipper_id"]:v for v in self.run["simulation"]["state"]["shippers"]}
        for sid,leg in active.items():
            route = routing.route(leg["origin"],leg["destination"],leg["departure"])
            chosen = [tuple(e) for e in route["directed_edge_keys"]]
            if route["snapshot_id"] != leg["snapshot_id"] or chosen[:len(leg["edges"])] != leg["edges"]:
                raise ValueError("Incomplete route reconstruction disagrees with departure trace")
            if final_ships[sid]["state"] != "TRAVELLING" or len(chosen) <= len(leg["edges"]):
                raise ValueError("Unsupported incomplete leg state")
            edge = chosen[len(leg["edges"])]
            self.spans.append({"shipper_id":sid,"trip_id":leg["trip_id"],"edge":edge,
                               "start":leg.get("last_edge_at",leg["departure"]),"end":None})
            leg["edges"] = chosen
        for leg in self.legs:
            current = self.locations[leg["origin"]]["road_node_id"]
            for e in leg["edges"]:
                if e[0] != current: raise ValueError("Trace edges are not contiguous")
                current = e[1]
            if current != self.locations[leg["destination"]]["road_node_id"]:
                raise ValueError("Trace route does not terminate at destination")
            leg["geometry"] = geometry.route(leg["edges"],self.locations[leg["origin"]]["road_node_id"])
        # Refuse to publish a replay whose reconstruction disagrees with final facts.
        final = self.snapshot(self.horizon,"verification")
        expected = final_metrics(self.run["simulation"]["kpi"])
        for k,v in expected.items():
            got = final["metrics"][k]
            if isinstance(v,(float,int)) and v is not None:
                if not math.isclose(got,v,abs_tol=1e-5,rel_tol=1e-9): raise ValueError(f"Replay final metric mismatch: {k}")
            elif isinstance(v,list):
                if len(got)!=len(v) or any(not math.isclose(x,y,abs_tol=1e-5,rel_tol=1e-9) for x,y in zip(got,v)):
                    raise ValueError(f"Replay final metric mismatch: {k}")
            elif got != v: raise ValueError(f"Replay final metric mismatch: {k}")
        for ship in final["shippers"]:
            original = final_ships[ship["shipper_id"]]
            if (ship["state"],ship["current_load_parcels"],ship["current_location"],ship["active_trip"]) != (original["state"],original["current_load"],original["current_location"],original["active_trip"]):
                raise ValueError("Replay final shipper state mismatch")

    def time(self, at):
        at = self.start if at is None else instant(at)
        if not self.start <= at <= self.horizon:
            raise DashboardError(422,"outside_horizon","Replay time must lie within scenario start and horizon")
        return at

    def snapshot(self, at, replay_id):
        at = self.time(at); finished = at == self.horizon
        tasks = {}
        for source in self.scenario["tasks"]:
            if instant(source["release_time"]) <= at:
                tasks[source["task_id"]] = {"task_id":source["task_id"],"shop_id":source["shop_id"],"quantity_parcels":source["quantity"],
                    **{k:source[k] for k in ("release_time","ready_time","deadline")},"status":"PENDING","assigned_trip":None,
                    "pickup_completed":False,"pickup_completed_at":None,"depot_unloaded":False,"depot_unloaded_at":None}
        ships = {s["shipper_id"]:{"shipper_id":s["shipper_id"],"capacity_parcels":s["capacity"],"current_load_parcels":0,
                 "state":"IDLE","current_location":self.depot,"last_road_node_id":self.locations[self.depot]["road_node_id"],"active_trip":None} for s in self.scenario["shippers"]}
        trips = {}
        for d in self.decisions:
            if instant(d["now"]) > at: continue
            trips[d["trip_id"]] = {"trip_id":d["trip_id"],"shipper_id":d["shipper_id"],"task_ids":list(d["task_ids"]),
                "stops":copy.deepcopy(d["stops"]),"status":"ACTIVE","submitted_at":d["now"],"started_at":None,"completed_at":None,
                "depot_arrived_at":None,"predicted_return_at":d["predicted_return_at"],"predicted_unloaded_at":d["predicted_unloaded_at"],
                "executed_travel_seconds":0.,"executed_distance_meters":0.}
            for tid in d["task_ids"]:
                if tid not in tasks: raise ValueError("Assignment references unreleased task")
                tasks[tid].update(status="ASSIGNED",assigned_trip=d["trip_id"])
        delivered,committed = 0,0.
        for e in self.events:
            if instant(e["time"]) > at: break
            kind=e["event"]; sid=e.get("shipper_id"); ship=ships.get(sid); trip=trips.get(e.get("trip_id"))
            if kind == "SHIPPER_DEPARTED":
                if trip["started_at"] is None: trip["started_at"]=e["time"]
                ship.update(state="TRAVELLING",current_location=None,active_trip=e["trip_id"])
                committed += e["predicted_travel_time_seconds"]
            elif kind == "EDGE_ARRIVED": ship["last_road_node_id"]=e["edge"][1]
            elif kind == "SHIPPER_ARRIVED": ship.update(state="WAITING",current_location=e["location_id"])
            elif kind == "PICKUP_STARTED": ship["state"]="PICKING"
            elif kind == "PICKUP_COMPLETED":
                ship["current_load_parcels"] += e["quantity"]; ship["state"]="READY_TO_DEPART"
                for tid in e["task_ids"]: tasks[tid].update(status="COMPLETED",pickup_completed=True,pickup_completed_at=e["time"])
            elif kind == "DEPOT_ARRIVED":
                ship.update(state="UNLOADING",current_location=self.depot)
                trip["depot_arrived_at"]=e["time"]
            elif kind == "UNLOAD_COMPLETED":
                delivered += e["quantity"]
                ship.update(state="IDLE",current_load_parcels=0,active_trip=None)
                trip.update(status="COMPLETED",completed_at=e["time"])
                for tid in trip["task_ids"]: tasks[tid].update(depot_unloaded=True,depot_unloaded_at=e["time"])
        travel,distance = 0.,0.
        for span in self.spans:
            if span["start"] > at: continue
            end = span["end"]
            complete = end is not None and end <= at
            elapsed = ((end if complete else at)-span["start"]).total_seconds()
            length = self.traffic.length(span["edge"])
            covered = length if complete else self.traffic.distance_during(span["edge"],span["start"],at)
            travel += elapsed; distance += covered
            trip=trips[span["trip_id"]]; trip["executed_travel_seconds"]+=elapsed;trip["executed_distance_meters"]+=covered
            if not complete:
                fraction = min(1.,max(0.,covered/length))
                ships[span["shipper_id"]]["position"]={"coordinates":self.geometry.point(span["edge"],fraction),
                    "basis":"traffic_v2_edge_interpolation","edge_id":edge_id(span["edge"]),"fraction":fraction}
        for ship in ships.values():
            if "position" not in ship:
                ship["position"]={"coordinates":self.geometry.node(ship["last_road_node_id"]),"basis":"road_node"}
        if finished:
            for trip in trips.values():
                if trip["status"] != "COMPLETED": trip["status"]="TRUNCATED_AT_HORIZON"
        picked = [t for t in tasks.values() if t["pickup_completed"]]
        latenesses = [max(0.,(instant(t["pickup_completed_at"])-instant(t["deadline"])).total_seconds()) for t in picked]
        onboard=sum(s["current_load_parcels"] for s in ships.values()); picked_q=sum(t["quantity_parcels"] for t in picked)
        if picked_q != delivered+onboard: raise ValueError("Replay quantity conservation failed")
        u=len(tasks)-len(picked); late=math.fsum(latenesses)
        metrics={"released_tasks":len(tasks),"pickup_completed_tasks":len(picked),"unpicked_released_tasks":u,
            "realized_objective_U_L_T":[u,late,travel] if finished else None,"on_time_pickup_tasks":sum(v==0 for v in latenesses),
            "late_pickup_tasks":sum(v>0 for v in latenesses),"pickup_lateness_seconds":late,"executed_travel_seconds":travel,
            "executed_distance_meters":distance,"picked_parcels":picked_q,"depot_unloaded_parcels":delivered,"onboard_parcels":onboard,
            "started_trips":sum(t["started_at"] is not None for t in trips.values()),"completed_trips":sum(t["status"]=="COMPLETED" for t in trips.values()),
            "unfinished_trips":sum(t["started_at"] is not None and t["status"]!="COMPLETED" for t in trips.values()),
            "committed_predicted_leg_seconds":committed,
            "predicted_executed_travel_seconds":self.run["simulation"]["kpi"]["total_predicted_travel_seconds"] if finished else None}
        return {"replay_id":replay_id,"at":stamp(at),"elapsed_simulation_seconds":(at-self.start).total_seconds(),
                "horizon":stamp(self.horizon),"finished":finished,
                "tasks":list(tasks.values()),"shippers":list(ships.values()),"trips":list(trips.values()),"metrics":metrics}

    def event_page(self, at, after, limit, replay_id):
        at=self.time(at)
        available=[e for e in self.events if e["index"]>after and instant(e["time"])<=at]
        page=available[:limit]
        return {"replay_id":replay_id,"until":stamp(at),"events":[{**{k:e[k] for k in ("index","time","elapsed_seconds","event")},
                "details":{k:copy.deepcopy(v) for k,v in e.items() if k not in ("index","time","elapsed_seconds","event")}} for e in page],
                "next_after_index":page[-1]["index"] if page else after,"has_more":len(available)>len(page)}

    def event_times(self,replay_id):
        # Navigation metadata only: no future task IDs, event outcomes or payloads.
        return {"replay_id":replay_id,"times":[stamp(t) for t in sorted({instant(e["time"]) for e in self.events})]}

    def routes(self, at):
        at=self.time(at)
        return {"type":"FeatureCollection","features":[{"type":"Feature","id":leg["id"],"geometry":leg["geometry"],
                "properties":{"trip_id":leg["trip_id"],"shipper_id":leg["shipper_id"],"origin_location_id":leg["origin"],
                 "destination_location_id":leg["destination"],"departure_datetime":stamp(leg["departure"]),
                 "arrival_datetime":stamp(leg["arrival"]) if leg["arrival"] is not None and leg["arrival"]<=at else None,
                 "snapshot_id":leg["snapshot_id"],"predicted_travel_seconds":leg["predicted_seconds"],
                 "edge_ids":[edge_id(e) for e in leg["edges"]],"basis":"committed_departure_path_on_verified_graph"}}
                for leg in self.legs if leg["departure"]<=at]}


class DashboardService:
    """One bounded preparation worker, at most two outstanding jobs and four LRU replays."""
    def __init__(self, routing, repository=None, geometry=None, traffic_factory=None):
        self.routing=routing; self.repository=repository or ArtifactRepository(routing)
        self.geometry=geometry; self.traffic_factory=traffic_factory
        self.lock=threading.RLock(); self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="replay-prepare")
        self.jobs=OrderedDict();self.cache=OrderedDict();self.closed=False
        self.risk_scorer=LazyRiskScorer()

    def close(self):
        self.closed=True
        self.pool.shutdown(wait=True,cancel_futures=True)

    def prepare(self, case, algorithm):
        if algorithm not in ALGORITHMS: raise DashboardError(422,"invalid_algorithm","Unsupported algorithm")
        self.repository.row(case)  # Validate before changing job registry.
        key=case+"__"+algorithm
        with self.lock:
            if key in self.jobs and self.jobs[key]["status"] in ("queued","preparing","ready"):
                return copy.deepcopy(self.jobs[key])
            if self.closed: raise DashboardError(503,"service_closed","Replay preparation is closed")
            if sum(j["status"] in ("queued","preparing") for j in self.jobs.values())>=2:
                raise DashboardError(429,"replay_queue_full","At most two replay preparation jobs may be outstanding")
            while len(self.jobs)>=8:
                victim=next((k for k,j in self.jobs.items() if j["status"] not in ("queued","preparing")),None)
                if victim is None: raise DashboardError(429,"replay_queue_full","Replay job registry full")
                self.jobs.pop(victim);self.cache.pop(victim,None)
            self.jobs[key]=ReplayJob(replay_id=key,scenario_id=case,algorithm=algorithm,status="queued").model_dump()
            response=copy.deepcopy(self.jobs[key])
            self.pool.submit(self._prepare,key,case,algorithm)
            return response

    def _prepare(self,key,case,algorithm):
        try:
            with self.lock: self.jobs[key]["status"]="preparing"
            doc=self.repository.document(case)
            with self.lock:
                if self.geometry is None:
                    path=ROOT/"data/road/manhattan_working.graphml"
                    if sha256(path)!=self.routing.graph_sha256: raise ValueError("Graph SHA256 mismatch")
                    self.geometry=RoadGeometry(ox.load_graphml(path))
            traffic=self.traffic_factory(doc) if self.traffic_factory else ReferenceReplayTraffic(self.geometry.graph,doc["scenario"]["traffic_seed"])
            if self.traffic_factory is None and traffic.realization_id != self.repository.row(case)["traffic"]["realization_id"]:
                raise ValueError("Replay V2 realization differs from artifact")
            index=ReplayIndex(doc,algorithm,self.geometry,self.routing,traffic)
            with self.lock:
                self.cache[key]=index
                while len(self.cache)>4:
                    victim,_=self.cache.popitem(last=False)
                    if victim in self.jobs:self.jobs[victim]["status"]="evicted"
                self.jobs[key]["status"]="ready"
        except Exception:
            logging.getLogger(__name__).exception("Replay preparation verification failed: %s",key)
            with self.lock:
                self.jobs[key].update(status="failed",error={"code":"replay_verification_failed","message":"Artifact or replay reconstruction failed verification"})

    def status(self,key):
        with self.lock:
            if key not in self.jobs: raise DashboardError(404,"replay_not_found","Unknown replay job")
            return copy.deepcopy(self.jobs[key])

    def read(self,key,method,*args):
        with self.lock:
            job=self.status(key)
            if job["status"]!="ready": raise DashboardError(409,"replay_not_ready","Prepare a ready replay before requesting timeline data")
            self.cache.move_to_end(key)
            index=self.cache[key]
            return copy.deepcopy(getattr(index,method)(*args))

    def risk(self,key,at=None):
        with self.lock:
            job=self.status(key)
            if job["status"]!="ready":
                raise DashboardError(409,"replay_not_ready","Prepare a ready replay before requesting timeline data")
            self.cache.move_to_end(key)
            index=self.cache[key]
            cutoff=index.time(at)
            try:
                scorer=self.risk_scorer.get()
            except Exception as error:
                raise DashboardError(503,"risk_model_unavailable","Verified internal risk model unavailable") from error
            # Cache belongs to this verified ReplayIndex, so existing four-entry
            # LRU eviction also releases every risk row. Never cache by playhead.
            if not hasattr(index,"_risk_rows") or index._risk_version!=scorer.version:
                index._risk_rows=committed_rows(index.scenario,index.run,scorer)
                index._risk_version=scorer.version
            return {"replay_id":key,"at":cutoff,"model_version":scorer.version,
                    "tasks":copy.deepcopy([r for r in index._risk_rows if r["scored_at"]<=cutoff]),
                    "provenance":{**scorer.provenance,"replay_source_sha256":self.repository.row(job["scenario_id"])["artifact_sha256"]},
                    "support_scope":"Committed due-now trips at original decision; unassigned tasks are omitted; no current-playhead reforecast",
                    "warnings":list(WARNINGS)}

    def graph(self):
        self.repository.catalog()
        with self.lock:
            if self.geometry is None:
                path=ROOT/"data/road/manhattan_working.graphml"
                if sha256(path)!=self.routing.graph_sha256: raise ValueError("Graph SHA256 mismatch")
                self.geometry=RoadGeometry(ox.load_graphml(path))
            return self.geometry.collection()
