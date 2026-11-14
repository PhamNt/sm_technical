"""Paired bounded pilot; never runs the 300-case benchmark grid.

python -m simulation.run_alns
Use --original-only for just the locked regression workloads.
"""
import argparse
import json
import statistics
import time
from dataclasses import replace

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.alns import ALNSOnlineDispatcher
from simulation.checks import replay_digest
from simulation.engine import SimulationEngine
from simulation.run_greedy import drive, make_traffic, validate_invariants
from simulation.run_greedy_fleet import CODE as GREEDY_CODE, historical_hashes, run_greedy_fleet
from simulation.scenarios import generate_scenario, load_scenarios, serialize_scenario
from simulation.solution import CONTRACT_VERSION

CONFIG = ROOT/"config/alns.json"
OUTPUT = ROOT/"data/simulation/alns_online_v1"
CODE = ("simulation/alns.py","simulation/run_alns.py","config/alns.json")


def protected_inputs():
    paths = [*GREEDY_CODE,*[p.relative_to(ROOT).as_posix() for p in (ROOT/"data/simulation/greedy_fleet_v2").glob("*.json")]]
    return {**historical_hashes(),**{p:sha256(ROOT/p) for p in paths}}


def pilot_scenarios(configuration, original_only=False):
    cases = load_scenarios()
    if original_only:
        return cases
    for cell in configuration["pilot_additional_cases"]:
        # Fresh configuration + fresh Scenario/Tasks. Original generator/scenario
        # files remain immutable. Base demand stays identical across deadline cells.
        config = json.loads((ROOT/"config/simulation.json").read_text())
        config["scenario_seed"] = cell["demand_seed"]-cell["tasks"]
        config["traffic_seed"] = cell["traffic_seed"]
        base = generate_scenario(cell["tasks"],config)
        from datetime import timedelta
        tasks = tuple(replace(t,deadline=t.ready_time+timedelta(minutes=cell["deadline_minutes"])) for t in base.tasks)
        name = f"pilot_n{cell['tasks']}_d{cell['deadline_minutes']}_g{cell['demand_seed']}_t{cell['traffic_seed']}"
        cases.append(replace(base,scenario_id=name,tasks=tasks))
    return cases


def search_totals(history):
    names = ("iterations","attempted_iterations","evaluation_requests","shared_evaluations","evaluation_cache_hits","accepted","current_improvements","best_improvements")
    totals = {name:sum(row[name] for row in history) for name in names}
    totals["planning_searches"] = len(history)
    totals["strictly_improved_snapshots"] = sum(tuple(row["best_score"]) < tuple(row["initial_score"]) for row in history)
    totals["initial_not_worse_violations"] = sum(not row["best_not_worse"] for row in history)
    totals["operator_usage"] = {kind:{name:sum(h["operator_usage"][kind][name] for h in history) for name in nameset}
                                for kind,nameset in (("destroy",("random","worst_contribution","related")),("repair",("greedy","regret2")))}
    totals["final_weights_by_search"] = [h["final_weights"] for h in history if h["iterations"]]
    return totals


def run_alns(scenario, routing=None, graph=None, configuration=None):
    configuration = json.loads(CONFIG.read_text()) if configuration is None else dict(configuration)
    start = time.perf_counter()
    routing = routing or RoutingService.from_artifacts()
    graph = graph if graph is not None else ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    traffic,traffic_info = make_traffic(graph,"v2",scenario.traffic_seed)
    engine = SimulationEngine(scenario,routing,traffic)
    planner = ALNSOnlineDispatcher(engine.planner(),engine.depot.location_id,scenario.service,configuration)
    initialization = time.perf_counter()-start
    advance = drive(engine,planner)
    simulation = engine.result()
    invariants = validate_invariants(simulation,planner.decisions)
    estimated = planner.estimated_objective()
    totals = search_totals(planner.search_history)
    assert not totals["initial_not_worse_violations"]
    deterministic = {"algorithm":"alns_online_v1","objective_contract":CONTRACT_VERSION,"configuration":configuration,
                     "simulation":simulation,"decisions":planner.decisions,"solution_history":planner.solution_history,
                     "search_history":planner.search_history,"search_totals":totals,
                     "estimated_solution_score_U_L_T":estimated,"traffic":traffic_info,"invariants":invariants,
                     "counts":{"planning_calls":planner.planning_calls,"candidate_evaluations":planner.candidate_evaluations,
                               "solution_evaluations":planner.evaluator.evaluations,"route_queries":planner.route_queries,
                               "invalid_plan_submissions":planner.invalid_plan_submissions}}
    return {**deterministic,"replay_sha256":replay_digest(deterministic),
            "runtime":{"planner_seconds":planner.runtime_seconds,"greedy_initialization_seconds":planner.initial_construction_seconds,
                       "alns_search_seconds":planner.search_seconds,"initialization_seconds":initialization,**advance,
                       "total_execution_seconds":time.perf_counter()-start}}


def summarize_pairs(records):
    changes = [r["alns_kpi"]["total_simulated_actual_travel_seconds"]-r["greedy_kpi"]["total_simulated_actual_travel_seconds"] for r in records]
    outcomes = [tuple(r["alns_kpi"]["objective_lex_U_L_T"]) < tuple(r["greedy_kpi"]["objective_lex_U_L_T"]) for r in records]
    ties = [r["alns_kpi"]["objective_lex_U_L_T"] == r["greedy_kpi"]["objective_lex_U_L_T"] for r in records]
    return {"cases":len(records),"lexicographic_win_tie_loss":[sum(outcomes),sum(ties),len(records)-sum(outcomes)-sum(ties)],
            "actual_travel_delta_seconds_mean":statistics.mean(changes),"actual_travel_delta_seconds_median":statistics.median(changes),
            "greedy_planner_seconds_mean":statistics.mean(r["greedy_runtime"]["planner_seconds"] for r in records),
            "alns_planner_seconds_mean":statistics.mean(r["alns_runtime"]["planner_seconds"] for r in records),
            "all_tasks_completed_cases":{"greedy":sum(r["greedy_kpi"]["unserved_tasks"] == 0 for r in records),
                                         "alns":sum(r["alns_kpi"]["unserved_tasks"] == 0 for r in records)},
            "scope":"Descriptive pilot across heterogeneous selected cells, not a full-grid estimate or statistical significance claim"}


def run_pilot(output=OUTPUT, original_only=False):
    configuration = json.loads(CONFIG.read_text())
    frozen = protected_inputs()
    code = {p:sha256(ROOT/p) for p in CODE}
    cases = pilot_scenarios(configuration,original_only)
    suite_start = time.perf_counter()
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    shared_init = time.perf_counter()-suite_start
    output.mkdir(parents=True,exist_ok=True)
    rows,artifact_hashes = [],{}
    for scenario in cases:
        greedy = run_greedy_fleet(scenario,routing,graph)
        alns = run_alns(scenario,routing,graph,configuration)
        replica = run_alns(scenario,routing,graph,configuration)
        if alns["replay_sha256"] != replica["replay_sha256"]:
            raise ValueError(f"ALNS replay differs: {scenario.scenario_id}")
        if alns["traffic"]["realization_id"] != greedy["traffic"]["realization_id"]:
            raise ValueError("Paired algorithms must use identical absolute-time traffic fields")
        scenario_doc = serialize_scenario(scenario)
        scenario_hash = replay_digest(scenario_doc)
        alns["replay"] = {"verified":True,"digests":[alns["replay_sha256"],replica["replay_sha256"]]}
        row = {"scenario_id":scenario.scenario_id,"scenario_sha256":scenario_hash,"tasks":len(scenario.tasks),
               "greedy_kpi":greedy["simulation"]["kpi"],"alns_kpi":alns["simulation"]["kpi"],
               "greedy_runtime":greedy["runtime"],"alns_runtime":alns["runtime"],"search_totals":alns["search_totals"],
               "replay_sha256":alns["replay_sha256"],"traffic":alns["traffic"]}
        document = {"scenario":scenario_doc,"scenario_sha256":scenario_hash,"greedy":greedy,"alns":alns,"input_sha256":frozen,"code_sha256":code}
        if protected_inputs() != frozen or {p:sha256(ROOT/p) for p in CODE} != code:
            raise ValueError("Protected inputs or code changed during pilot")
        filename = f"{scenario.scenario_id}.json"
        (output/filename).write_text(json.dumps(document,indent=2,allow_nan=False),encoding="utf-8")
        artifact_hashes[filename] = sha256(output/filename)
        rows.append(row)
        print(json.dumps({k:row[k] for k in ("scenario_id","tasks","greedy_kpi","alns_kpi","greedy_runtime","alns_runtime","replay_sha256")},allow_nan=False),flush=True)
    summary = {"algorithm":"alns_online_v1","configuration":configuration,"pairs":rows,"aggregate":summarize_pairs(rows),
               "input_sha256":frozen,"code_sha256":code,"artifact_sha256":artifact_hashes,"protected_unchanged":True,
               "shared_initialization_seconds":shared_init,"suite_seconds_including_replays":time.perf_counter()-suite_start,
               "computational_fairness":"Same simulation clock/observations/world/evaluator. ALNS receives extra fixed search budget; measured thinking time does not advance simulated time. Runtime is not matched to Greedy",
               "full_300_case_benchmark_run":False}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-only",action="store_true")
    args = parser.parse_args()
    run_pilot(original_only=args.original_only)


if __name__ == "__main__":
    main()
