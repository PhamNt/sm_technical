"""Fixed 12-cell Phase 7 validation, with observational timing only.

Run: python -m simulation.validate_alns_experiments
Algorithms, parameters and simulation clock are unchanged. Runtime is never
included in operational replay digests. No automatic full-grid expansion.
"""
import csv
import json
import time
from collections import Counter
from unittest.mock import patch

import numpy as np
import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation import run_alns as ar
from simulation import run_greedy_fleet as gr
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.run_greedy import make_traffic, validate_invariants
from simulation.scenarios import serialize_scenario

OUTPUT = ROOT / "data/simulation/phase7_validation"
CELLS = tuple((n,d) for n in (60,100,140,180) for d in (15,30,60))
REPEATS = ((60,15),(140,30),(180,15))  # Fixed before outcomes, both algorithms.


def percentile(values):
    return dict(zip(("p50","p95","max"),map(float,np.percentile(values,[50,95,100])))) if values else dict.fromkeys(("p50","p95","max"),0.)


def timed_run(scenario, routing, graph, configuration, algorithm):
    module, symbol = (gr,"FleetGreedyDispatcher") if algorithm == "greedy" else (ar,"ALNSOnlineDispatcher")
    original = getattr(module,symbol)
    instances = []

    class Observed(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.measurements = []
            instances.append(self)

        def dispatch(self):
            before = (self.evaluator.evaluations,self.candidate_evaluations,self.route_queries,len(self.solution_history))
            started = time.perf_counter()
            result = super().dispatch()
            elapsed = time.perf_counter()-started
            active = len(self.solution_history) > before[3]
            self.measurements.append({"call":len(self.measurements)+1,"now":self.observe()["now"],
                "planned":active,"seconds":elapsed,"submitted_trips":len(result),
                "solution_evaluations":self.evaluator.evaluations-before[0],
                "candidate_evaluations":self.candidate_evaluations-before[1],
                "route_queries":self.route_queries-before[2]})
            return result

    with patch.object(module,symbol,Observed):
        result = gr.run_greedy_fleet(scenario,routing,graph) if algorithm == "greedy" else ar.run_alns(scenario,routing,graph,configuration)
    measurements = instances[0].measurements
    result["instrumentation"] = {"dispatch_calls":len(measurements),"planning_decisions":sum(m["planned"] for m in measurements),
        "all_dispatch_latency_seconds":percentile([m["seconds"] for m in measurements]),
        "planning_decision_latency_seconds":percentile([m["seconds"] for m in measurements if m["planned"]]),
        "per_dispatch":measurements,
        "timing_scope":"dispatch includes observation/context, construction/search and submission; no-op dispatches excluded from planning-decision quantiles; measurement excluded from operational digest"}
    assert len(measurements) == result["counts"]["planning_calls"]
    assert sum(m["solution_evaluations"] for m in measurements)+1 == result["counts"]["solution_evaluations"]  # terminal score
    return result


def check_run(result, scenario, configuration):
    sim = result["simulation"]
    validate_invariants(sim,result["decisions"])
    original = {t.task_id:t for t in scenario.tasks}
    assert len(original) == len(sim["state"]["tasks"]) == len(scenario.tasks)
    for t in sim["state"]["tasks"]:
        source = original[t["task_id"]]
        assert t["quantity"] == source.quantity and t["shop_id"] == source.shop_id
        for name in ("release_time","ready_time","deadline"):
            assert utc_time(t[name]) == getattr(source,name)
    assert utc_time(sim["state"]["now"]) == scenario.horizon
    assert sim["kpi"]["total_tasks"] == len(original)
    assert not result["counts"]["invalid_plan_submissions"]
    # Validate immutable submitted stop/task sequence against final trip records.
    trips = {t["trip_id"]:t for t in sim["trips"]}
    for decision in result["decisions"]:
        trip = trips[decision["trip_id"]]
        assert [(s["location_id"],s["task_ids"]) for s in trip["stops"]] == [(s["location_id"],s["task_ids"]) for s in decision["stops"]]
    for solution in result["solution_history"]:
        assert all(original[tid].release_time <= utc_time(solution["now"]) for tid in solution["released_task_ids"])
    if "search_history" in result:
        assert len(result["search_history"]) == result["instrumentation"]["planning_decisions"]
        for history, solution in zip(result["search_history"],result["solution_history"]):
            assert history["now"] == solution["now"]
            assert history["best_score"] == solution["estimated_solution_score_U_L_T"]
            assert history["iterations"] <= history["attempted_iterations"] <= configuration["max_iterations"]
            assert history["evaluation_requests"] <= configuration["max_evaluation_requests"]
            assert history["evaluation_requests"] == history["shared_evaluations"]+history["evaluation_cache_hits"]
            best,stale = tuple(history["initial_score"]),0
            for i,step in enumerate(history["trace"]):
                candidate = tuple(step["candidate_score"])
                new_best = candidate < best
                assert new_best == step["new_best"]
                best = min(best,candidate)
                stale = 0 if new_best else stale+1
                assert tuple(step["best_score"]) == best
                assert stale <= configuration["no_improvement_limit"]
                if stale == configuration["no_improvement_limit"]:
                    assert i == len(history["trace"])-1
            assert tuple(history["best_score"]) == best
    return {"task_identity_and_times":True,"fixed_horizon":True,"committed_stops_unchanged":True,
            "no_duplicates_capacity_and_accounting":True,"released_only":True,"selected_best_and_budgets":True}


def compact(result):
    return {"kpi":result["simulation"]["kpi"],"runtime":result["runtime"],"counts":result["counts"],
            "latency":{k:v for k,v in result["instrumentation"].items() if k != "per_dispatch"},
            "replay_sha256":result["replay_sha256"],"search_totals":result.get("search_totals")}


def traffic_probe(graph, scenario):
    left,_ = make_traffic(graph,"v2",scenario.traffic_seed)
    right,_ = make_traffic(graph,"v2",scenario.traffic_seed)
    from datetime import timedelta
    edges = sorted((int(u),int(v),int(k)) for u,v,k in graph.edges(keys=True))[::41]
    probes = []
    for edge in edges:
        for offset in (0,3599,3600,14400,28799):
            at = scenario.start_time+timedelta(seconds=offset)
            a,b = left.traverse_seconds(edge,at),right.traverse_seconds(edge,at)
            assert a == b
            probes.append([edge,at.isoformat(),a])
    return {"independent_world_instances":2,"edge_time_probes":len(probes),"identical":True,"probe_sha256":replay_digest(probes)}


def run(output=OUTPUT):
    output.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    configuration = json.loads(ar.CONFIG.read_text())
    experiment = json.loads((ROOT/"config/dispatch_experiments.json").read_text())
    assert list(experiment["additional_workloads"]) == [60,100,140,180]
    assert experiment["ready_to_deadline_minutes"] == [15,30,60]
    configuration_for_generation = {**configuration,"pilot_additional_cases":[{"tasks":n,"deadline_minutes":d,"demand_seed":11001,"traffic_seed":7301} for n,d in CELLS]}
    cases = ar.pilot_scenarios(configuration_for_generation)[3:]
    protected = {**ar.protected_inputs(),**{p:sha256(ROOT/p) for p in ar.CODE}}
    for p in ar.OUTPUT.glob("*.json"):
        protected[p.relative_to(ROOT).as_posix()] = sha256(p)
    own = "simulation/validate_alns_experiments.py"
    protected[own] = sha256(ROOT/own)
    manifest = {"status":"RUNNING","cells":[list(c) for c in CELLS],"repeat_cells":[list(c) for c in REPEATS],
                "demand_seed":11001,"traffic_seed":7301,"search_seed":configuration["search_seed"],
                "configuration":configuration,"protected_sha256":protected,
                "fairness":"Same serialized demand, world, model, objective and constraints. Extra ALNS search budget; thinking time does not advance simulation. Serial Greedy then ALNS, shared RoutingService caches; wall-clock timings descriptive, not cold-cache or equal-compute comparisons.",
                "full_300_pairs_run":False}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    probe = traffic_probe(graph,cases[0])
    rows,hashes = [],{}
    try:
        for cell,scenario in zip(CELLS,cases):
            print(json.dumps({"starting":list(cell)},allow_nan=False),flush=True)
            scenario_doc = serialize_scenario(scenario)
            scenario_hash = replay_digest(scenario_doc)
            g = timed_run(scenario,routing,graph,configuration,"greedy")
            gi = check_run(g,scenario,configuration)
            a = timed_run(scenario,routing,graph,configuration,"alns")
            ai = check_run(a,scenario,configuration)
            assert replay_digest(serialize_scenario(scenario)) == scenario_hash
            assert g["traffic"] == a["traffic"]
            repeats = {}
            if cell in REPEATS:
                for algo,first in (("greedy",g),("alns",a)):
                    again = timed_run(scenario,routing,graph,configuration,algo)
                    check_run(again,scenario,configuration)
                    assert again["replay_sha256"] == first["replay_sha256"]
                    repeats[algo] = {"verified":True,"operational_digests":[first["replay_sha256"],again["replay_sha256"]],"runtime_excluded":True}
            assert all(sha256(ROOT/p) == h for p,h in protected.items())
            gk,ak = g["simulation"]["kpi"],a["simulation"]["kpi"]
            go,ao = tuple(gk["objective_lex_U_L_T"]),tuple(ak["objective_lex_U_L_T"])
            outcome = "win" if ao < go else "loss" if ao > go else "tie"
            delta = {k:ak[k]-v for k,v in gk.items() if type(v) in (int,float) and type(ak[k]) in (int,float)}
            row = {"tasks":cell[0],"deadline_minutes":cell[1],"total_parcels":sum(t.quantity for t in scenario.tasks),
                   "scenario_id":scenario.scenario_id,"scenario_sha256":scenario_hash,"demand_seed":11001,"traffic_seed":7301,
                   "search_seed":configuration["search_seed"],"model_sha256":routing.model_sha256,"graph_sha256":routing.graph_sha256,
                   "traffic":a["traffic"],"greedy":compact(g),"alns":compact(a),"delta_alns_minus_greedy":delta,
                   "alns_lexicographic_outcome":outcome,"repeats":repeats,"integrity":{"greedy":gi,"alns":ai}}
            document = {"scenario":scenario_doc,"summary":row,"greedy":g,"alns":a}
            filename = f"n{cell[0]}_d{cell[1]}.json"
            (output/filename).write_text(json.dumps(document,allow_nan=False,separators=(",",":")),encoding="utf-8")
            hashes[filename] = sha256(output/filename)
            rows.append(row)
            (output/"summary.json").write_text(json.dumps({"status":"RUNNING","pairs":rows,"artifact_sha256":hashes},indent=2,allow_nan=False),encoding="utf-8")
            print(json.dumps({"completed":list(cell),"G":go,"A":ao,"outcome":outcome,"planner_seconds":[g["runtime"]["planner_seconds"],a["runtime"]["planner_seconds"]]},allow_nan=False),flush=True)
    except Exception as error:
        failure = {"status":"PARTIAL" if rows else "BLOCKED","completed_pairs":len(rows),"failed_cell":list(cell),"error":repr(error),"pairs":rows,"artifact_sha256":hashes}
        (output/"summary.json").write_text(json.dumps(failure,indent=2,allow_nan=False),encoding="utf-8")
        raise
    flat = []
    for row in rows:
        r = {k:row[k] for k in ("tasks","deadline_minutes","total_parcels","scenario_id","scenario_sha256","demand_seed","traffic_seed","search_seed","alns_lexicographic_outcome")}
        for name in ("greedy","alns"):
            for k,v in row[name]["kpi"].items():
                if type(v) in (int,float): r[f"{name}_{k}"] = v
            for k,v in row[name]["runtime"].items(): r[f"{name}_{k}"] = v
            for k,v in row[name]["latency"]["planning_decision_latency_seconds"].items(): r[f"{name}_decision_{k}_seconds"] = v
            for k in ("planning_decisions","dispatch_calls"): r[f"{name}_{k}"] = row[name]["latency"][k]
        for k,v in row["delta_alns_minus_greedy"].items(): r[f"delta_{k}"] = v
        for k,v in row["alns"]["search_totals"].items():
            if type(v) in (int,float): r[f"alns_{k}"] = v
        flat.append(r)
    with (output/"pairs.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=sorted(set().union(*(r.keys() for r in flat))))
        writer.writeheader(); writer.writerows(flat)
    hashes["pairs.csv"] = sha256(output/"pairs.csv")
    summary = {**manifest,"status":"PASS","pairs":rows,"outcomes":dict(Counter(r["alns_lexicographic_outcome"] for r in rows)),
               "protected_unchanged":True,"traffic_probe":probe,"artifact_sha256":hashes,"suite_seconds":time.perf_counter()-started,
               "limitations":"One demand and traffic seed, no significance claim. Runtime order/cache/host dependent. Budgets constrain search only; initial Greedy construction and routing are additional costs."}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    manifest["status"] = "PASS"
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"status":"PASS","outcomes":summary["outcomes"],"suite_seconds":summary["suite_seconds"]}),flush=True)
    return summary


if __name__ == "__main__":
    run()
