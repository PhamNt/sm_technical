"""Reproducible scenario roles on actual road nodes, not real business addresses."""

import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
from pyproj import Transformer

from ml.preprocess import ROOT, sha256

LOCATION_PATH = ROOT / "data/scenarios/default_locations.json"


def generate_locations(graph, seed=42, shops=20):
    if not nx.is_strongly_connected(graph):
        raise ValueError("Default locations require a strongly connected working graph")
    if len(graph) < shops + 1:
        raise ValueError("Not enough distinct road nodes")
    nodes = sorted(graph)
    rng = random.Random(seed)
    rng.shuffle(nodes)
    transformer = Transformer.from_crs(4326, 32618, always_xy=True)
    xy = np.array([transformer.transform(float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])) for n in nodes])
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    central = np.argsort(np.sum((xy - center)**2, axis=1))[:min(10, len(nodes))]
    selected = [int(rng.choice(central.tolist()))]
    # Farthest-point sampling spreads scenario shops over the road-covered area.
    while len(selected) < shops + 1:
        nearest = np.min(np.sum((xy[:, None, :] - xy[selected][None, :, :])**2, axis=2), axis=1)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    records = []
    for index, position in enumerate(selected):
        node = nodes[position]
        records.append({"id": "depot" if index == 0 else f"shop_{index:02}",
                        "name": "Scenario Depot" if index == 0 else f"Scenario Shop {index:02}",
                        "type": "depot" if index == 0 else "shop", "latitude": float(graph.nodes[node]["y"]),
                        "longitude": float(graph.nodes[node]["x"]), "road_node_id": int(node)})
    return records


def validate_locations(records, graph):
    ids, nodes = set(), set()
    for record in records:
        if not isinstance(record.get("id"), str) or not record["id"].strip() or record["id"] in ids:
            raise ValueError("Location IDs must be unique nonempty strings")
        if record.get("type") not in ("depot", "shop") or not isinstance(record.get("name"), str):
            raise ValueError("Invalid location name/type")
        node = record.get("road_node_id")
        if node not in graph:
            raise nx.NodeNotFound(f"Location {record['id']} references nonexistent node {node}")
        if node in nodes:
            raise ValueError("Scenario locations must use distinct road nodes")
        if not np.isclose(record["latitude"], graph.nodes[node]["y"], atol=1e-10, rtol=0) or not np.isclose(record["longitude"], graph.nodes[node]["x"], atol=1e-10, rtol=0):
            raise ValueError("Location coordinates must equal their real road-node coordinates")
        ids.add(record["id"])
        nodes.add(node)
    if records:
        source = records[0]["road_node_id"]
        for record in records:
            node = record["road_node_id"]
            if not nx.has_path(graph, source, node) or not nx.has_path(graph, node, source):
                raise ValueError("Scenario locations are not mutually reachable")


def main():
    graph_path = ROOT / "data/road/manhattan_working.graphml"
    feature_path = ROOT / "data/uber_movement/phase3d/edge_features.parquet"
    model_path = ROOT / "ml/artifacts/edge_speed_lightgbm.txt"
    model_meta = json.loads((ROOT / "ml/artifacts/edge_speed_metadata.json").read_text())
    graph_meta = json.loads((ROOT / "data/road/metadata.json").read_text())
    if sha256(graph_path) != graph_meta["working_graph_sha256"] or sha256(model_path) != model_meta["model_sha256"]:
        raise ValueError("Graph/model provenance mismatch")
    graph = ox.load_graphml(graph_path)
    locations = generate_locations(graph)
    validate_locations(locations, graph)
    document = {"seed": 42, "shops": 20, "algorithm": "UTM 18N farthest-point sampling from a seeded central depot",
                "semantics": "Scenario depot/shop roles on real OSM nodes; not verified real businesses or addresses",
                "provenance": {"graph_sha256": sha256(graph_path), "model_sha256": sha256(model_path), "feature_sha256": sha256(feature_path)},
                "locations": locations}
    LOCATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCATION_PATH.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(json.dumps({"locations": len(locations), "seed": 42, "path": str(LOCATION_PATH)}))


if __name__ == "__main__":
    main()
