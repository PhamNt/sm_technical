"""Validation, directed geometry, and MapLibre-compatible export."""

import json
import math
from pathlib import Path

import networkx as nx
from pyproj import CRS
from shapely.geometry import LineString, mapping


def validate_graph(graph: nx.MultiDiGraph) -> dict:
    if not isinstance(graph, nx.MultiDiGraph) or not graph:
        raise ValueError("Expected a nonempty directed MultiDiGraph")
    if CRS.from_user_input(graph.graph.get("crs")) != CRS.from_epsg(4326):
        raise ValueError("Expected WGS84 (EPSG:4326)")
    for node, data in graph.nodes(data=True):
        x, y = float(data["x"]), float(data["y"])
        if not (math.isfinite(x) and math.isfinite(y) and -180 <= x <= 180 and -90 <= y <= 90):
            raise ValueError(f"Invalid coordinates at node {node}")
    for u, v, key, data in graph.edges(keys=True, data=True):
        length = float(data["length"])
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"Invalid length at {(u, v, key)}")
        if not isinstance(data.get("oneway"), bool):
            raise ValueError(f"Invalid oneway flag at {(u, v, key)}")
        geometry = edge_geometry(graph, u, v, key)
        if not geometry.is_valid or any(
            not (math.isfinite(x) and math.isfinite(y) and -180 <= x <= 180 and -90 <= y <= 90)
            for x, y in geometry.coords
        ):
            raise ValueError(f"Invalid edge geometry at {(u, v, key)}")
    strong = sorted(nx.strongly_connected_components(graph), key=len, reverse=True)
    weak = sorted(nx.weakly_connected_components(graph), key=len, reverse=True)
    # Reachability in the SCC condensation DAG counts all ordered unreachable pairs.
    dag = nx.condensation(graph, strong)
    sizes = {i: len(c) for i, c in enumerate(strong)}
    reachable = sum(n * (n - 1) for n in sizes.values())
    reachable += sum(sizes[i] * sum(sizes[j] for j in nx.descendants(dag, i)) for i in dag)
    total = len(graph) * (len(graph) - 1)
    return {
        "node_count": len(graph), "edge_count": graph.number_of_edges(),
        "strong_component_sizes": [len(c) for c in strong],
        "weak_component_sizes": [len(c) for c in weak],
        "unreachable_ordered_pairs": total - reachable,
        "oneway_edge_count": sum(d["oneway"] for *_, d in graph.edges(data=True)),
        "oneway_edges_without_reverse_adjacency": sum(
            d["oneway"] and not graph.has_edge(v, u) for u, v, d in graph.edges(data=True)
        ),
        "outside_largest_scc_nodes": sorted(set(graph) - strong[0]),
    }


def edge_geometry(graph, u, v, key) -> LineString:
    data = graph[u][v][key]
    start = (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"]))
    end = (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"]))
    geometry = data.get("geometry")
    if geometry is None:
        return LineString([start, end])
    if not isinstance(geometry, LineString):
        raise ValueError(f"Expected LineString at {(u, v, key)}")
    coords = list(geometry.coords)
    distance = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    if distance(coords[-1], start) + distance(coords[0], end) < distance(coords[0], start) + distance(coords[-1], end):
        coords.reverse()
    return LineString(coords)


def export_geojson(graph, path: Path) -> None:
    validate_graph(graph)
    features = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        properties = {name: data[name] for name in ("osmid", "name", "highway", "oneway", "length") if name in data}
        properties.update(u=u, v=v, key=key)
        features.append({"type": "Feature", "id": f"{u}:{v}:{key}",
                         "properties": properties, "geometry": mapping(edge_geometry(graph, u, v, key))})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, allow_nan=False), encoding="utf-8")
