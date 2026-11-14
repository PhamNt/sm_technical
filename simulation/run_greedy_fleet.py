"""Corrected baseline. Historical entrypoint remains simulation.run_greedy.

python -m simulation.run_greedy_fleet --traffic-version v2 --tasks 30 60 100
"""
import argparse
import json
import time
from pathlib import Path

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import BASELINE_VERSION, FleetGreedyDispatcher
from simulation.run_greedy import drive, make_traffic, protected_hashes, validate_invariants
from simulation.scenarios import load_scenarios
from simulation.solution import CONTRACT_VERSION

OUTPUT = ROOT / "data/simulation/greedy_fleet_v2"
CODE = ("simulation/solution.py", "simulation/greedy_fleet.py", "simulation/run_greedy_fleet.py", "config/dispatch_contract.json", "config/dispatch_experiments.json")


def historical_hashes():
    paths = ["simulation/greedy.py", "simulation/run_greedy.py", *[p.relative_to(ROOT).as_posix() for p in (ROOT/"data/simulation/greedy").glob("*.json")]]
    return {**protected_hashes(), **{p:sha256(ROOT/p) for p in paths}}


def run_greedy_fleet(scenario, routing=None, graph=None, traffic_version="v2"):
    start = time.perf_counter()
    routing = routing or RoutingService.from_artifacts()
    graph = graph if graph is not None else ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    traffic, traffic_info = make_traffic(graph, traffic_version, scenario.traffic_seed)
    engine = SimulationEngine(scenario, routing, traffic)
    planner = FleetGreedyDispatcher(engine.planner(), engine.depot.location_id, scenario.service)
    init_seconds = time.perf_counter()-start
    advance_stats = drive(engine, planner)
    simulation = engine.result()
    invariants = validate_invariants(simulation, planner.decisions)
    estimated = planner.estimated_objective()
    deterministic = {"baseline_version":BASELINE_VERSION, "objective_contract":CONTRACT_VERSION,
                     "simulation":simulation, "decisions":planner.decisions, "solution_history":planner.solution_history,
                     "estimated_solution_score_U_L_T":estimated, "traffic":traffic_info, "invariants":invariants,
                     "counts":{"planning_calls":planner.planning_calls, "candidate_evaluations":planner.candidate_evaluations,
                               "solution_evaluations":planner.evaluator.evaluations, "route_queries":planner.route_queries,
                               "invalid_plan_submissions":planner.invalid_plan_submissions}}
    return {**deterministic, "replay_sha256":replay_digest(deterministic),
            "runtime":{"planner_seconds":planner.runtime_seconds, "initialization_seconds":init_seconds,
                       **advance_stats, "total_execution_seconds":time.perf_counter()-start}}


def run_suite(task_counts=(30,60,100), traffic_version="v2", output=OUTPUT):
    frozen = historical_hashes()
    code = {p:sha256(ROOT/p) for p in CODE}
    start = time.perf_counter()
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    shared_init = time.perf_counter()-start
    scenarios = {len(s.tasks):s for s in load_scenarios()}
    records, documents = [], []
    for count in task_counts:
        first = run_greedy_fleet(scenarios[count],routing,graph,traffic_version)
        second = run_greedy_fleet(scenarios[count],routing,graph,traffic_version)
        if first["replay_sha256"] != second["replay_sha256"]:
            raise ValueError("Corrected baseline replay differs")
        first["replay"] = {"verified":True, "digests":[first["replay_sha256"],second["replay_sha256"]]}
        first["input_sha256"],first["code_sha256"] = frozen,code
        historical = json.loads((ROOT/f"data/simulation/greedy/load_{count}_{traffic_version}.json").read_text()) if (ROOT/f"data/simulation/greedy/load_{count}_{traffic_version}.json").is_file() else None
        row = {"tasks":count,"baseline_version":BASELINE_VERSION,"traffic":first["traffic"],"kpi":first["simulation"]["kpi"],
               "estimated_solution_score_U_L_T":first["estimated_solution_score_U_L_T"],"runtime":first["runtime"],
               "counts":first["counts"],"replay_sha256":first["replay_sha256"],
               "historical_kpi":historical["simulation"]["kpi"] if historical else None,
               "historical_runtime":historical["runtime"] if historical else None}
        records.append(row)
        documents.append((f"load_{count}_{traffic_version}.json",first))
        print(json.dumps(row,allow_nan=False),flush=True)
    if historical_hashes() != frozen or {p:sha256(ROOT/p) for p in CODE} != code:
        raise ValueError("Inputs or code changed during run")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    for filename,document in documents:
        (output/filename).write_text(json.dumps(document,indent=2,allow_nan=False),encoding="utf-8")
    summary = {"baseline_version":BASELINE_VERSION,"objective_contract":CONTRACT_VERSION,"scenarios":records,
               "input_sha256":frozen,"code_sha256":code,"protected_and_historical_unchanged":True,
               "shared_initialization_seconds":shared_init,"suite_seconds_including_replays":time.perf_counter()-start,
               "artifact_sha256":{p:sha256(output/p) for p,_ in documents}}
    (output/f"summary_{traffic_version}.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traffic-version",choices=("v1","v2"),default="v2")
    parser.add_argument("--tasks",nargs="+",type=int,choices=(30,60,100),default=[30,60,100])
    args = parser.parse_args()
    run_suite(args.tasks,args.traffic_version)


if __name__ == "__main__":
    main()
