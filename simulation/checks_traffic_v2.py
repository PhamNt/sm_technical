"""Reproducible, in-sample TRAIN diagnostics; never selects parameters by KPI.

Run: python -m simulation.calibrate_traffic_v2
     python -m simulation.checks_traffic_v2
"""

import json
import time
from datetime import timedelta

import numpy as np
import osmnx as ox
import pandas as pd

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.calibrate_traffic_v2 import CALIBRATION_PATH, FOLDER, load_train, prepare_train
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.engine import SimulationEngine
from simulation.scenarios import scripted_demo
from simulation.traffic import IndependentTraffic
from simulation.traffic_v2 import IndependentTrafficV2


def summarize(values):
    values = np.asarray(values, dtype=float)
    return dict(zip(("p10", "median", "p90"), np.quantile(values, [.1, .5, .9]).tolist()))


def run_engine(graph, calibration, routing=None):
    config = json.loads((ROOT / "config/simulation.json").read_text())
    scenario, actions = scripted_demo(config)
    traffic = IndependentTrafficV2(graph, calibration, scenario.traffic_seed)
    engine = SimulationEngine(scenario, routing or RoutingService.from_artifacts(), traffic)
    for when, plan in actions:
        engine.advance(when)
        engine.planner().submit_trip(plan)
    return engine.run()


def safety_checks(graph, calibration):
    traffic = IndependentTrafficV2(graph, calibration)
    replica = IndependentTrafficV2(graph, calibration)
    edges = sorted(graph.edges(keys=True))
    base = utc_time("2019-03-04 08:00:00")
    queries = [(edge, base + timedelta(hours=h)) for edge in edges for h in (0, 4, 9)]
    first = [traffic.traverse_seconds(*q) for q in queries]
    second = [replica.traverse_seconds(*q) for q in reversed(queries)][::-1]
    assert first == second and traffic.realization_id == replica.realization_id
    boundaries = ["2019-03-04 05:00:00", "2019-03-04 07:00:00", "2019-03-04 09:30:00",
                  "2019-03-04 10:00:00", "2019-03-04 16:00:00", "2019-03-04 19:00:00",
                  "2019-03-09 00:00:00", "2019-03-10T07:00:00+00:00", "2019-11-03T06:00:00+00:00"]
    comparisons, minimum_gap, continuity = 0, float("inf"), 0.
    for edge in edges:
        for text in boundaries:
            center = utc_time(text)
            offsets = [-1., -.001, 0., .001, 1.]
            arrivals = [offset + traffic.traverse_seconds(edge, center + timedelta(seconds=offset)) for offset in offsets]
            gaps = np.diff(arrivals)
            minimum_gap = min(minimum_gap, float(gaps.min()))
            assert gaps.min() >= -1e-6
            comparisons += len(gaps)
            continuity = max(continuity, abs(traffic.speed_mps(edge, center - timedelta(microseconds=1)) - traffic.speed_mps(edge, center + timedelta(microseconds=1))))
    error = 0.
    for edge in edges[::10]:
        depart = base + timedelta(seconds=1780)
        seconds = traffic.traverse_seconds(edge, depart)
        distance = traffic.distance_during(edge, depart, depart + timedelta(seconds=seconds))
        error = max(error, abs(distance - traffic.length(edge)))
    assert error < 1e-4 and continuity < 1e-5
    return {"deterministic_queries": len(queries), "bit_exact_reordered": True,
            "fifo_comparisons": comparisons, "fifo_violations": 0, "minimum_arrival_gap_seconds": minimum_gap,
            "continuity_max_jump_mps_at_2_microseconds": continuity, "integration_max_error_m": error}


def main():
    calibration = json.loads(CALIBRATION_PATH.read_text())
    graph = ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    config = json.loads((ROOT / "config/simulation.json").read_text())
    bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
    observations, edges, mapping = load_train()
    train, _ = prepare_train(observations, edges, mapping)
    lookup = {row.edge_id: (int(row.u), int(row.v), int(row.key)) for row in edges.itertuples()}
    # Same edge-hours and weights for all worlds. No model predictions used here.
    queries = [(lookup[row.edge_id], utc_time(row.departure_local.to_pydatetime())) for row in train.itertuples()]
    v1 = IndependentTraffic(graph, bbox, config["traffic"], 7301)
    v1_values = np.asarray([sum(v1._speed(edge, when.timestamp() + quarter * 900) for quarter in range(4)) / 4 for edge, when in queries])
    train["uber_mph"] = train.observed_speed_mps / .44704
    train["v1_mph"] = v1_values / .44704
    seed_summaries = []
    for seed in calibration["configuration"]["evaluation_seeds"]:
        field = IndependentTrafficV2(graph, calibration, seed)
        started = time.perf_counter()
        values = np.asarray([field.mean_speed_mps(edge, when) for edge, when in queries])
        print(f"Compared TRAIN edge-hours for seed {seed} in {time.perf_counter() - started:.2f}s", flush=True)
        class_summaries = {}
        for name, indices in train.groupby("road_class").indices.items():
            class_summaries[name] = {"observations": len(indices), "edges": train.iloc[indices].edge_id.nunique(),
                                     **summarize(values[indices] / .44704)}
        seed_summaries.append({"seed": seed, **summarize(values / .44704), "class": class_summaries})
        if seed == 7301:
            train["v2_mph"] = values / .44704
    def table(keys):
        rows = []
        for key, frame in train.groupby(keys):
            key = key if isinstance(key, tuple) else (key,)
            rows.append({**dict(zip(keys, key)), "observations": len(frame), "edges": frame.edge_id.nunique(),
                         **{name: summarize(frame[f"{name}_mph"]) for name in ("uber", "v1", "v2")}})
        return rows
    tables = {"class": table(["road_class"]), "hour": table(["hour"]), "class_hour": table(["road_class", "hour"])}
    errors = {}
    for group, rows in tables.items():
        errors[group] = {name: float(np.mean([abs(row[name][q] - row["uber"][q]) for row in rows for q in ("p10", "median", "p90")])) for name in ("v1", "v2")}
    ordered = train.sort_values(["edge_id", "departure_local"])
    adjacent = ordered.departure_local.sub(ordered.groupby("edge_id").departure_local.shift()).dt.total_seconds().eq(3600)
    changes = {}
    for name in ("uber", "v1", "v2"):
        previous = ordered.groupby("edge_id")[f"{name}_mph"].shift()
        current = ordered[f"{name}_mph"]
        changes[name] = {"adjacent_pairs": int(adjacent.sum()), "absolute_percent_change": summarize((100 * (current / previous - 1).abs())[adjacent]),
                         "lag_one_raw_speed_correlation": float(current[adjacent].corr(previous[adjacent]))}
    safety = safety_checks(graph, calibration)
    # Identical prescribed existing demo, same real frozen routing, two independent worlds.
    routing = RoutingService.from_artifacts()
    first, second = run_engine(graph, calibration, routing), run_engine(graph, calibration, routing)
    assert replay_digest(first) == replay_digest(second) and first["kpi"]["finished"]
    performance = {}
    benchmark = [(edge, utc_time("2019-03-04 08:00:00")) for edge in sorted(graph.edges(keys=True))]
    for name, field in (("v1", IndependentTraffic(graph, bbox, config["traffic"], 7301)), ("v2", IndependentTrafficV2(graph, calibration))):
        timings = []
        for _ in range(4):
            started = time.perf_counter()
            for edge, departure in benchmark:
                field.traverse_seconds(edge, departure)
            timings.append(time.perf_counter() - started)
        performance[name] = {"edges_per_batch": len(benchmark), "cold_seconds": timings[0], "warm_median_seconds": float(np.median(timings[1:]))}
    output = {"calibration_sha256": sha256(CALIBRATION_PATH), "sample": calibration["calibration_sample"], "units": "mph unless stated",
              "comparison": "Same genuine temporal TRAIN edge-hours; exact hourly integrals for V2, four constant quarters for V1. In-sample diagnostic, not independent validation.",
              "overall": {name: summarize(train[f"{name}_mph"]) for name in ("uber", "v1", "v2")},
              "tables": tables, "mean_absolute_quantile_error_mph": errors, "fixed_seed_summaries": seed_summaries,
              "adjacent_hour_changes": changes, "safety": safety, "runtime": performance,
              "integration": {"existing_scripted_demo_unchanged": True, "identical_replays": True, "replay_sha256": replay_digest(first), "completed_tasks": first["kpi"].get("completed_tasks"), "events": len(first["events"])},
              "source_sha256": calibration["source_sha256"],
              "code_sha256": {name: sha256(ROOT / name) for name in ("simulation/traffic_v2.py", "simulation/checks_traffic_v2.py")}}
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "checks.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("overall", "mean_absolute_quantile_error_mph", "adjacent_hour_changes", "safety", "runtime", "integration")}))


if __name__ == "__main__":
    main()
