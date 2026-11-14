"""A* with a consistent geographic lower bound on physical distance."""

import math
from dataclasses import dataclass

import networkx as nx

from backend.routing.graph import edge_geometry, validate_graph


def great_circle(a, b):
    lat1, lat2 = math.radians(float(a["y"])), math.radians(float(b["y"]))
    delta_lat = lat2 - lat1
    delta_lon = math.radians(float(b["x"]) - float(a["x"]))
    h = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 2 * 6_371_009 * math.asin(math.sqrt(min(1.0, max(0.0, h))))


@dataclass
class Route:
    nodes: list[int]
    edges: list[tuple[int, int, int]]
    distance_m: float
    geometry: dict


class Router:
    """Treat graph as immutable after construction; rebuild Router after edits."""

    def __init__(self, graph: nx.MultiDiGraph):
        validate_graph(graph)
        self.graph = graph
        # OSM length rounding can make raw great-circle distance overestimate.
        # For every edge w(u,v) >= scale*d(u,v); triangle inequality proves
        # consistency and admissibility along every directed route.
        scale = 1.0
        for u, v, data in graph.edges(data=True):
            distance = great_circle(graph.nodes[u], graph.nodes[v])
            if distance > 0:
                scale = min(scale, float(data["length"]) / distance)
        self.heuristic_scale = scale * (1 - 1e-12)

    def route(self, source: int, destination: int) -> Route:
        graph = self.graph
        for node in (source, destination):
            if node not in graph:
                raise nx.NodeNotFound(f"Node {node} is not in the road graph")
        nodes = nx.astar_path(
            graph, source, destination, weight="length",
            heuristic=lambda a, b: self.heuristic_scale * great_circle(graph.nodes[a], graph.nodes[b]),
        )
        edges, coords, distance = [], [], 0.0
        for u, v in zip(nodes, nodes[1:]):
            key = min(graph[u][v], key=lambda k: float(graph[u][v][k]["length"]))
            edges.append((u, v, key))
            distance += float(graph[u][v][key]["length"])
            segment = list(edge_geometry(graph, u, v, key).coords)
            if coords and coords[-1] != segment[0]:
                raise ValueError("Disconnected route geometries")
            coords.extend(segment[1:] if coords else segment)
        geometry = {"type": "LineString", "coordinates": coords} if edges else {
            "type": "Point", "coordinates": [float(graph.nodes[source]["x"]), float(graph.nodes[source]["y"])]}
        return Route(nodes, edges, distance, geometry)
