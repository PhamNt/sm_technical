"""Run locked Phase 5 workloads with online Greedy and selectable traffic.

python -m simulation.run_greedy --traffic-version v2 --tasks 30 60 100
Both runs use identical inputs; only timings are excluded from replay digests.
"""

import argparse
import json
import time
from pathlib import Path

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.calibrate_traffic_v2 import CALIBRATION_PATH
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.engine import SimulationEngine
from simulation.greedy import GreedyDispatcher
from simulation.scenarios import SCENARIO_PATH, load_scenarios
from simulation.traffic import IndependentTraffic
from simulation.traffic_v2 import IndependentTrafficV2

OUTPUT = ROOT / "data/simulation/greedy"
PROTECTED = (
    "simulation/domain.py", "simulation/engine.py", "simulation/scenarios.py", "simulation/checks.py",
    "simulation/traffic.py", "simulation/traffic_v2.py", "simulation/calibrate_traffic_v2.py", "simulation/checks_traffic_v2.py",
    "backend/routing/service.py", "backend/routing/fastest.py", "config/simulation.json", "config/road.json", "config/traffic_v2.json",
    "data/road/manhattan_working.graphml", "data/scenarios/logistics_scenarios.json", "data/scenarios/default_locations.json",
    "data/scenarios/simulation_checks.json", "data/simulation/traffic_v2/calibration.json", "data/simulation/traffic_v2/checks.json",
    "data/uber_movement/phase3d/edge_features.parquet", "data/uber_movement/phase3d/observations.parquet",
    "data/uber_movement/phase3d/mapping.parquet", "data/uber_movement/phase3d/metadata.json",
    "ml/artifacts/edge_speed_lightgbm.txt", "ml/artifacts/edge_speed_metadata.json", "ml/artifacts/edge_speed_metrics.json",
)


def protected_hashes():
    return {name: sha256(ROOT / name) for name in PROTECTED}


def make_traffic(graph, version, seed, calibration_path=CALIBRATION_PATH):
    if version == "v2":
        traffic = IndependentTrafficV2(graph, calibration_path, seed)
        calibration_hash = sha256(calibration_path)
    elif version == "v1":
        config = json.loads((ROOT / "config/simulation.json").read_text())
        bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
        traffic = IndependentTraffic(graph, bbox, config["traffic"], seed)
        calibration_hash = None
    else:
        raise ValueError(f"Unknown traffic_version {version!r}; expected v1 or v2")
    return traffic, {"traffic_version": version, "seed": traffic.seed, "calibration_sha256": calibration_hash,
                     "implementation": f"{type(traffic).__module__}.{type(traffic).__name__}",
                     "realization_id": traffic.realization_id,
                     "source": "Independent synthetic execution world; V2 uses TRAIN-informed assumptions; no empirical accuracy claim"}


def drive(engine, dispatcher):
    """Runner owns event advancement; planner never sees the queue or outcomes."""
    advance_seconds, advances = 0., 0
    previous = None
    while not engine.finished:
        observation = dispatcher.observe()
        current = dispatcher.trigger_key(observation)
        if current != previous:
            dispatcher.dispatch()
            # Reservations immediately change the visible pending/idle sets.
            previous = dispatcher.trigger_key(dispatcher.observe())
        else:
            previous = current
        started = time.perf_counter()
        if not engine.advance_next_event():
            raise RuntimeError("Engine stopped before the fixed horizon")
        advance_seconds += time.perf_counter() - started
        advances += 1
    return {"engine_advance_seconds": advance_seconds, "event_advance_calls": advances}


def validate_invariants(simulation, decisions):
    state = simulation["state"]
    tasks = {t["task_id"]: t for t in state["tasks"]}
    shippers = {s["shipper_id"]: s for s in state["shippers"]}
    ids = [tid for d in decisions for tid in d["task_ids"]]
    assert len(ids) == len(set(ids)), "Duplicate reservations"
    picked = [tid for e in simulation["events"] if e["event"] == "PICKUP_COMPLETED" for tid in e["task_ids"]]
    assert len(picked) == len(set(picked)), "Duplicate pickups"
    for d in decisions:
        assert set(d["task_ids"]).issubset(d["visible_pending_task_ids"])
        assert all(utc_time(tasks[tid]["release_time"]) <= utc_time(d["now"]) for tid in d["task_ids"])
        assert d["quantity"] <= shippers[d["shipper_id"]]["capacity"]
        assert d["quantity"] == sum(tasks[tid]["quantity"] for tid in d["task_ids"])
        assert all(tasks[tid]["assigned_trip"] == d["trip_id"] for tid in d["task_ids"])
        assert utc_time(d["predicted_unloaded_at"]) <= utc_time(state["horizon"])
    for event in simulation["events"]:
        if event["event"] == "PICKUP_STARTED":
            assert all(utc_time(event["time"]) >= utc_time(tasks[tid]["ready_time"]) for tid in event["task_ids"])
    for trip in simulation["trips"]:
        assert trip["return_to_depot"]
        if trip["status"] == "COMPLETED":
            assert trip["completed_at"] and utc_time(trip["completed_at"]) <= utc_time(state["horizon"])
    assert simulation["kpi"]["finished"] and state["now"] == state["horizon"]
    assert simulation["kpi"]["picked_quantity"] == simulation["kpi"]["delivered_quantity"] + simulation["kpi"]["onboard_quantity"]
    completed = [t for t in tasks.values() if t["status"] == "COMPLETED"]
    assert set(picked) == {t["task_id"] for t in completed}
    assert all(t["picked_quantity"] == t["quantity"] for t in completed)
    latenesses = [max(0., (utc_time(t["pickup_completed_at"]) - utc_time(t["deadline"])).total_seconds()) for t in completed]
    assert abs(sum(latenesses) - simulation["kpi"]["total_lateness_seconds"]) < 1e-6
    assert sum(value > 0 for value in latenesses) == simulation["kpi"]["late_completed_tasks"]
    assert len(tasks) - len(completed) == simulation["kpi"]["unserved_tasks"]
    return {"unique_assignments": True, "unique_pickups": True, "released_only": True,
            "capacity": True, "ready_times": True, "predicted_return_and_unload": True,
            "return_to_depot": True, "quantity_conservation": True, "lateness_accounting": True, "fixed_horizon": True}


def run_greedy(scenario, routing=None, graph=None, traffic_version="v2", calibration_path=CALIBRATION_PATH):
    started = time.perf_counter()
    routing = routing or RoutingService.from_artifacts()
    graph = graph if graph is not None else ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    traffic, traffic_info = make_traffic(graph, traffic_version, scenario.traffic_seed, calibration_path)
    engine = SimulationEngine(scenario, routing, traffic)
    dispatcher = GreedyDispatcher(engine.planner(), engine.depot.location_id, scenario.service)
    initialization = time.perf_counter() - started
    drive_stats = drive(engine, dispatcher)
    simulation = engine.result()
    invariants = validate_invariants(simulation, dispatcher.decisions)
    estimated = dispatcher.estimated_objective()
    deterministic = {"simulation": simulation, "decisions": dispatcher.decisions, "estimated_objective_U_L_T": estimated,
                     "counts": {"planning_calls": dispatcher.planning_calls, "candidate_evaluations": dispatcher.candidate_evaluations,
                                "route_queries": dispatcher.route_queries, "invalid_plan_submissions": dispatcher.invalid_plan_submissions},
                     "traffic": traffic_info, "invariants": invariants}
    digest = replay_digest(deterministic)
    return {**deterministic, "replay_sha256": digest,
            "runtime": {"planner_seconds": dispatcher.runtime_seconds, "initialization_seconds": initialization,
                        **drive_stats, "total_execution_seconds": time.perf_counter() - started},
            "objective_policy": {"estimated": "Original submitted forward schedules on dispatch-time predicted snapshots. U=pending released tasks not predicted served; L=predicted pickup lateness of committed tasks; T=committed predicted travel. No realized travel updates.",
                                 "realized": "Unchanged Engine U,L,T at fixed horizon; T is actual executed travel including partial edges. Different from planner estimates."}}


def run_suite(task_counts=(30, 60, 100), traffic_version="v2", output=OUTPUT):
    before = protected_hashes()
    suite_start = time.perf_counter()
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    shared_initialization = time.perf_counter() - suite_start
    scenarios = {len(s.tasks): s for s in load_scenarios()}
    rows, documents = [], []
    for count in task_counts:
        if count not in scenarios:
            raise ValueError(f"No locked workload of {count} tasks")
        scenario = scenarios[count]
        first = run_greedy(scenario, routing, graph, traffic_version)
        second = run_greedy(scenario, routing, graph, traffic_version)
        if first["replay_sha256"] != second["replay_sha256"]:
            raise ValueError(f"Deterministic replay differs: {scenario.scenario_id}")
        first["replay"] = {"verified": True, "digests": [first["replay_sha256"], second["replay_sha256"]],
                           "second_run_total_seconds": second["runtime"]["total_execution_seconds"]}
        first["input_sha256"] = before
        first["code_sha256"] = {n: sha256(ROOT / n) for n in ("simulation/greedy.py", "simulation/run_greedy.py")}
        kpi = first["simulation"]["kpi"]
        row = {"scenario_id": scenario.scenario_id, "generation_seed": 5100 + count, "traffic": first["traffic"],
               "kpi": kpi, "estimated_objective_U_L_T": first["estimated_objective_U_L_T"],
               "counts": first["counts"], "runtime": first["runtime"], "replay_sha256": first["replay_sha256"]}
        rows.append(row)
        documents.append((f"{scenario.scenario_id}_{traffic_version}.json", first))
        print(json.dumps(row, allow_nan=False), flush=True)
    if protected_hashes() != before:
        raise ValueError("Protected inputs changed during execution")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, document in documents:
        (output / name).write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    summary = {"traffic_version": traffic_version, "scenarios": rows, "protected_inputs_unchanged": True, "input_sha256": before,
               "shared_routing_graph_initialization_seconds": shared_initialization,
               "suite_seconds_including_replays": time.perf_counter() - suite_start,
               "artifact_sha256": {name: sha256(output / name) for name, _ in documents}}
    (output / f"summary_{traffic_version}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traffic-version", choices=("v1", "v2"), default="v2")
    parser.add_argument("--tasks", nargs="+", type=int, choices=(30, 60, 100), default=[30, 60, 100])
    args = parser.parse_args()
    run_suite(args.tasks, args.traffic_version)


if __name__ == "__main__":
    main()
