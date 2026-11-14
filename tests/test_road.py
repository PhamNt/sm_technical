import hashlib
import json
import math
import random

import networkx as nx
import osmnx as ox
import pytest
from shapely.geometry import shape

from backend.routing.astar import Router, great_circle
from backend.routing.graph import edge_geometry, export_geojson, validate_graph
from conftest import ROAD, ROOT


def test_saved_graph_and_provenance(original, metadata):
    assert isinstance(original, nx.MultiDiGraph)
    assert len(original) == metadata["node_count"] > 100
    assert original.number_of_edges() == metadata["edge_count"] > 100
    assert hashlib.sha256((ROAD / "manhattan.graphml").read_bytes()).hexdigest() == metadata["graph_sha256"]
    assert hashlib.sha256((ROOT / "config/road.json").read_bytes()).hexdigest() == metadata["config_sha256"]
    assert metadata["bbox"] == metadata["download_settings"]["bbox"]


def test_attributes_connectivity_and_working_subset(original, working, metadata):
    stats = validate_graph(original)
    assert stats == metadata["original"]
    assert nx.is_strongly_connected(working)
    assert set(working) == max(nx.strongly_connected_components(original), key=len)
    assert set(working.edges(keys=True)) == set(original.subgraph(working).edges(keys=True))
    assert metadata["removed_node_fraction"] == pytest.approx(1 - len(working) / len(original))
    assert validate_graph(working)["unreachable_ordered_pairs"] == 0


def test_real_oneway_direction(original):
    u, v, key = next((u, v, k) for u, v, k, d in original.edges(keys=True, data=True)
                     if d["oneway"] and u != v and not original.has_edge(v, u))
    # Isolate an actual OSM edge to test that a router cannot invent its reverse.
    edge = original.edge_subgraph([(u, v, key)]).copy()
    router = Router(edge)
    assert router.route(u, v).edges == [(u, v, key)]
    with pytest.raises(nx.NetworkXNoPath):
        router.route(v, u)


def test_astar_equals_dijkstra(working):
    router = Router(working)
    randomizer = random.Random(42)
    nodes = sorted(working)
    for _ in range(40):
        source, destination = randomizer.sample(nodes, 2)
        route = router.route(source, destination)
        assert route.nodes[0] == source and route.nodes[-1] == destination
        assert route.distance_m == pytest.approx(nx.dijkstra_path_length(working, source, destination, weight="length"), abs=1e-7)
        assert len(route.edges) == len(route.nodes) - 1
        assert route.distance_m == pytest.approx(sum(working[u][v][k]["length"] for u, v, k in route.edges))
        for (u, v), edge in zip(zip(route.nodes, route.nodes[1:]), route.edges):
            assert edge[:2] == (u, v)
            assert working[u][v][edge[2]]["length"] == min(d["length"] for d in working[u][v].values())
        assert shape(route.geometry).is_valid


def test_heuristic_consistent_on_real_graph(working):
    router = Router(working)
    for target in sorted(working)[::max(1, len(working) // 5)]:
        h = lambda n: router.heuristic_scale * great_circle(working.nodes[n], working.nodes[target])
        assert h(target) == 0
        for u, v, d in working.edges(data=True):
            assert h(u) <= d["length"] + h(v) + 1e-7


def test_missing_node_and_zero_route(working):
    router = Router(working)
    node = next(iter(working))
    missing = max(working) + 1
    with pytest.raises(nx.NodeNotFound):
        router.route(missing, node)
    with pytest.raises(nx.NodeNotFound):
        router.route(node, missing)
    route = router.route(node, node)
    assert route.nodes == [node] and route.edges == [] and route.distance_m == 0
    assert route.geometry["type"] == "Point"


def test_unreachable_pair_in_full_original(original, working):
    outside = next(n for n in original if n not in working)
    inside = next(iter(working))
    pair = (outside, inside) if not nx.has_path(original, outside, inside) else (inside, outside)
    assert not nx.has_path(original, *pair)
    with pytest.raises(nx.NetworkXNoPath):
        Router(original).route(*pair)


@pytest.mark.parametrize("filename", ["manhattan", "manhattan_working"])
def test_geojson(filename):
    graph = ox.load_graphml(ROAD / f"{filename}.graphml")
    document = json.loads((ROAD / f"{filename}.geojson").read_text(encoding="utf-8"))
    assert document["type"] == "FeatureCollection"
    assert len(document["features"]) == graph.number_of_edges()
    assert len({f["id"] for f in document["features"]}) == len(document["features"])
    seen = set()
    for feature in document["features"]:
        props = feature["properties"]
        u, v, key = props["u"], props["v"], props["key"]
        seen.add((u, v, key))
        assert props["length"] == graph[u][v][key]["length"]
        assert props["oneway"] == graph[u][v][key]["oneway"]
        line = shape(feature["geometry"])
        assert line.geom_type == "LineString" and line.is_valid
        assert list(line.coords) == list(edge_geometry(graph, u, v, key).coords)
        assert all(-75 < x < -73 and 40 < y < 42 for x, y in line.coords)
        if "geometry" in graph[u][v][key]:
            assert len(line.coords) == len(graph[u][v][key]["geometry"].coords)
    assert seen == set(graph.edges(keys=True))


def test_roundtrip_preserves_information(original, tmp_path):
    path = tmp_path / "roundtrip.graphml"
    ox.save_graphml(original, path)
    restored = ox.load_graphml(path)
    assert set(original.nodes) == set(restored.nodes)
    assert set(original.edges(keys=True)) == set(restored.edges(keys=True))
    assert str(original.graph["crs"]) == str(restored.graph["crs"])
    for n, d in original.nodes(data=True):
        assert restored.nodes[n]["x"] == d["x"]
        assert restored.nodes[n]["y"] == d["y"]
    for u, v, k, d in original.edges(keys=True, data=True):
        for attr in ("length", "oneway", "osmid", "highway", "name"):
            assert restored[u][v][k].get(attr) == d.get(attr)
        assert edge_geometry(original, u, v, k).equals_exact(edge_geometry(restored, u, v, k), tolerance=1e-12)


def test_curved_edge_export_preserves_vertices(original, tmp_path):
    u, v, k = next((u, v, k) for u, v, k, d in original.edges(keys=True, data=True)
                   if "geometry" in d and len(d["geometry"].coords) > 2)
    subset = original.edge_subgraph([(u, v, k)]).copy()
    path = tmp_path / "curve.geojson"
    export_geojson(subset, path)
    geometry = shape(json.loads(path.read_text())["features"][0]["geometry"])
    assert list(geometry.coords) == list(edge_geometry(original, u, v, k).coords)


def test_parallel_edge_selection(original):
    u, v = next((u, v) for u, v in original.edges() if len(original[u][v]) > 1 and u != v)
    keys = list(original[u][v])
    subset = original.edge_subgraph([(u, v, k) for k in keys]).copy()
    route = Router(subset).route(u, v)
    assert len(route.edges) == 1
    assert route.distance_m == min(d["length"] for d in original[u][v].values())


@pytest.mark.parametrize("length", [0, -1, math.nan])
def test_invalid_length_rejected(original, length):
    # Fault injection on a copied real edge; never used as a replacement dataset.
    edge = next(iter(original.edges(keys=True)))
    subset = original.edge_subgraph([edge]).copy()
    subset.edges[edge]["length"] = length
    with pytest.raises(ValueError, match="Invalid length"):
        Router(subset)
