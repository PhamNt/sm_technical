"""Run a small prescribed plan sequence twice with real Phase 4 routing."""

import hashlib
import json

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.engine import SimulationEngine
from simulation.scenarios import SCENARIO_PATH, load_scenarios, scripted_demo
from simulation.traffic import IndependentTraffic


def replay_digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def run_demo(routing=None):
    config = json.loads((ROOT / "config/simulation.json").read_text())
    routing = routing or RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
    scenario, actions = scripted_demo(config)
    traffic = IndependentTraffic(graph, bbox, config["traffic"], scenario.traffic_seed)
    engine = SimulationEngine(scenario, routing, traffic)
    api = engine.planner()
    for when, plan in actions:
        engine.advance(when)
        api.submit_trip(plan)
    return engine.run()


def main():
    routing = RoutingService.from_artifacts()
    first, second = run_demo(routing), run_demo(routing)
    first_hash, second_hash = replay_digest(first), replay_digest(second)
    if first_hash != second_hash:
        raise ValueError("Deterministic replay differs")
    if not first["kpi"]["finished"] or first["events"][-1]["event"] != "SIMULATION_FINISHED":
        raise ValueError("Demo did not terminate")
    scenarios = load_scenarios()
    document = {"demo": first, "deterministic_replay_sha256": [first_hash, second_hash], "identical_replays": True,
                "generated_scenarios": [{"scenario_id": s.scenario_id, "tasks": len(s.tasks), "shippers": len(s.shippers), "traffic_seed": s.traffic_seed} for s in scenarios],
                "traffic_assumptions": json.loads((ROOT / "config/simulation.json").read_text())["traffic"],
                "objective_policy": "At the same fixed horizon: U=released-not-picked tasks; L=sum positive pickup-completion lateness for completed tasks only; T=elapsed simulated actual travel seconds (including partial active edge). Unreleased tasks excluded. Planner runtime is unmeasured/null.",
                "provenance": {"graph_sha256": routing.graph_sha256, "model_sha256": routing.model_sha256,
                               "locations_sha256": sha256(ROOT / "data/scenarios/default_locations.json"),
                               "scenarios_sha256": sha256(SCENARIO_PATH), "config_sha256": sha256(ROOT / "config/simulation.json")},
                "code_sha256": {name: sha256(ROOT / name) for name in ("simulation/domain.py", "simulation/traffic.py", "simulation/engine.py", "simulation/scenarios.py", "simulation/checks.py")}}
    (ROOT / "data/scenarios/simulation_checks.json").write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"kpi": first["kpi"], "events": len(first["events"]), "identical_replays": True, "replay_sha256": first_hash}))


if __name__ == "__main__":
    main()
