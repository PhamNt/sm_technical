"""Repeatable real-data route correctness and performance checks; JSON only."""

import json
import random
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

from backend.routing.astar import Router
from backend.routing.fastest import WEIGHT
from backend.routing.locations import LOCATION_PATH
from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256


def median_runtime(function):
    values = []
    for _ in range(3):
        start = perf_counter()
        function()
        values.append(perf_counter() - start)
    return {"seconds_each_run": values, "median_seconds": float(np.median(values))}


def main():
    date = "2019-03-04 08:00:00"
    service = RoutingService.from_artifacts()
    build_times = []
    for _ in range(3):
        cold = RoutingService.from_artifacts()  # Loading excluded from snapshot timing.
        start = perf_counter()
        cold.snapshot(date)
        build_times.append(perf_counter() - start)
    snapshot = service.snapshot(date)
    graph = snapshot.graph
    shops = [r for r in service.list_locations() if r["type"] == "shop"]
    ids = [r["id"] for r in shops]
    matrix_timing = median_runtime(lambda: service.pairwise(ids, date))
    matrix = service.pairwise(ids, date)
    max_difference = 0.0
    for i, origin in enumerate(shops):
        for j, destination in enumerate(shops):
            dijkstra = nx.dijkstra_path_length(graph, origin["road_node_id"], destination["road_node_id"], weight=WEIGHT)
            difference = abs(dijkstra - matrix["predicted_travel_time_seconds"][i][j])
            max_difference = max(max_difference, difference)
    rng = random.Random(42)
    nodes = sorted(graph)
    for _ in range(50):
        source, destination = rng.sample(nodes, 2)
        route = snapshot.route(source, destination)
        dijkstra = nx.dijkstra_path_length(graph, source, destination, weight=WEIGHT)
        max_difference = max(max_difference, abs(route.predicted_travel_time_seconds - dijkstra))
    if max_difference > 1e-8:
        raise ValueError("A* and Dijkstra costs differ")
    examples = [service.route(a, b, date) for a, b in (("depot", "shop_01"), ("shop_02", "shop_10"), ("shop_10", "depot"))]
    origin, destination = service.location("depot")["road_node_id"], service.location("shop_01")["road_node_id"]
    query_timing = median_runtime(lambda: snapshot.route(origin, destination))
    later = service.snapshot("2019-03-04 17:00:00")
    changed = sum(not np.isclose(graph[u][v][k][WEIGHT], later.graph[u][v][k][WEIGHT], rtol=1e-12, atol=1e-12) for u, v, k in graph.edges(keys=True))
    distance_router = Router(service._graph)
    real_detour = None
    locations = service.list_locations()
    for a in locations:
        for b in locations:
            if a["id"] == b["id"]:
                continue
            short = distance_router.route(a["road_node_id"], b["road_node_id"])
            fast = snapshot.route(a["road_node_id"], b["road_node_id"])
            short_seconds = sum(snapshot.edge(*edge)[WEIGHT] for edge in short.edges)
            if fast.road_distance_m > short.distance_m + 1e-6 and fast.predicted_travel_time_seconds < short_seconds - 1e-6:
                real_detour = {"origin": a["id"], "destination": b["id"], "distance_route_m": short.distance_m,
                               "distance_route_predicted_seconds": short_seconds, "fastest_route_m": fast.road_distance_m,
                               "fastest_route_predicted_seconds": fast.predicted_travel_time_seconds,
                               "distance_route_edges": short.edges, "fastest_route_edges": fast.edges}
                break
        if real_detour:
            break
    weights = [float(d[WEIGHT]) for *_, d in graph.edges(data=True)]
    all_warnings = snapshot.warning_summary(list(graph.edges(keys=True)))
    document = {"departure_datetime": date, "snapshot_id": snapshot.snapshot_id, "graph_sha256": snapshot.graph_sha256,
                "model_sha256": snapshot.model_sha256, "locations_sha256": sha256(LOCATION_PATH),
                "nodes": len(graph), "edges": graph.number_of_edges(), "edge_time_seconds_min_max": [min(weights), max(weights)],
                "support_summary": all_warnings, "astar_dijkstra_pairs_checked": 450,
                "astar_dijkstra_max_absolute_difference_seconds": max_difference,
                "snapshot_build_preloaded_model": {"seconds_each_run": build_times, "median_seconds": float(np.median(build_times))},
                "one_astar_query": query_timing, "pairwise_20x20": matrix_timing,
                "changed_edge_weights_08h_vs17h": changed, "examples": examples, "real_graph_longer_but_faster_example": real_detour,
                "versions": {"networkx": nx.__version__},
                "code_sha256": {name: sha256(ROOT / name) for name in ("backend/routing/fastest.py", "backend/routing/service.py", "backend/routing/locations.py", "backend/routing/checks.py", "backend/app/main.py", "requirements-routing.txt")}}
    target = ROOT / "data/scenarios/routing_checks.json"
    target.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: document[k] for k in ("edges", "edge_time_seconds_min_max", "astar_dijkstra_pairs_checked", "astar_dijkstra_max_absolute_difference_seconds", "snapshot_build_preloaded_model", "one_astar_query", "pairwise_20x20", "changed_edge_weights_08h_vs17h")}))


if __name__ == "__main__":
    main()
