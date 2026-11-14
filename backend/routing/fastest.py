"""A* over immutable predicted edge-second snapshots; zero heuristic."""

import math
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType

import networkx as nx

from backend.routing.graph import edge_geometry, validate_graph
from ml.edge_speed import MPH_TO_MPS

WEIGHT = "predicted_edge_time_seconds"


@dataclass(frozen=True)
class FastestPath:
    nodes: list[int]
    edges: list[tuple[int, int, int]]
    road_distance_m: float
    predicted_travel_time_seconds: float
    geometry: dict


@dataclass(frozen=True)
class WeightedSnapshot:
    graph: nx.MultiDiGraph
    snapshot_id: str
    graph_sha256: str
    model_sha256: str
    feature_sha256: str
    reference_departure_datetime: str
    time_features: tuple[float, ...]

    def __post_init__(self):
        validate_graph(self.graph)
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            for name in (WEIGHT, "predicted_speed_mph"):
                value = data.get(name)
                if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                    raise ValueError(f"Missing/nonpositive/nonfinite {name} on directed edge {(u, v, key)}")
            expected = float(data["length"]) / (float(data["predicted_speed_mph"]) * MPH_TO_MPS)
            if not math.isclose(float(data[WEIGHT]), expected, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"Inconsistent speed/time units on edge {(u, v, key)}")
        # NetworkX.freeze alone does not freeze attributes. Protect both directions
        # of its internal adjacency so ordinary attribute edits cannot corrupt costs.
        nx.freeze(self.graph)
        for u, v, key, data in list(self.graph.edges(keys=True, data=True)):
            protected = MappingProxyType(dict(data))
            self.graph._succ[u][v][key] = protected
            self.graph._pred[v][u][key] = protected
        for node, data in list(self.graph.nodes(data=True)):
            self.graph._node[node] = MappingProxyType(dict(data))
        self.graph.graph = MappingProxyType(dict(self.graph.graph))

    def edge(self, u, v, key):
        if not self.graph.has_edge(u, v, key):
            raise nx.NetworkXError(f"Directed edge {(u, v, key)} does not exist in snapshot")
        return self.graph[u][v][key]

    def route(self, source: int, destination: int) -> FastestPath:
        graph = self.graph
        for node in (source, destination):
            if node not in graph:
                raise nx.NodeNotFound(f"Road node {node} does not exist")
        nodes = nx.astar_path(graph, source, destination, heuristic=lambda a, b: 0.0, weight=WEIGHT)
        edges, coordinates, lengths, times = [], [], [], []
        for u, v in zip(nodes, nodes[1:]):
            key = min(graph[u][v], key=lambda k: (float(graph[u][v][k][WEIGHT]), k))
            data = self.edge(u, v, key)
            edges.append((u, v, key))
            lengths.append(float(data["length"]))
            times.append(float(data[WEIGHT]))
            segment = list(edge_geometry(graph, u, v, key).coords)
            if coordinates and coordinates[-1] != segment[0]:
                raise ValueError(f"Disconnected selected edge geometries at {(u, v, key)}")
            coordinates.extend(segment[1:] if coordinates else segment)
        geometry = {"type": "LineString", "coordinates": coordinates} if edges else {
            "type": "Point", "coordinates": [float(graph.nodes[source]["x"]), float(graph.nodes[source]["y"])]}
        return FastestPath(nodes, edges, math.fsum(lengths), math.fsum(times), geometry)

    def warning_summary(self, edges):
        flags = [tuple(self.edge(*edge).get("ood_flags", ())) for edge in edges]
        return {"selected_edge_count": len(edges), "flagged_edge_count": sum(bool(f) for f in flags),
                "flag_counts": dict(Counter(flag for row in flags for flag in row)),
                "interpretation": "Support diagnostics, not calibrated confidence. Unflagged edges are not guaranteed accurate."}
