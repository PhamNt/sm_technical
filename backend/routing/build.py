"""Download the fixed OSM study area and prepare reproducible artifacts."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import osmnx as ox

from backend.routing.astar import Router
from backend.routing.graph import export_geojson, validate_graph

ROOT = Path(__file__).resolve().parents[2]
ROAD = ROOT / "data" / "road"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config_path = ROOT / "config" / "road.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    bbox = config["bbox"]
    ox.settings.cache_folder = str(ROOT / "cache" / "osmnx")
    ox.settings.requests_timeout = 180
    ox.settings.log_console = True
    ROAD.mkdir(parents=True, exist_ok=True)
    try:
        graph = ox.graph_from_bbox(
            (bbox["west"], bbox["south"], bbox["east"], bbox["north"]),
            network_type=config["network_type"], simplify=config["simplify"],
            retain_all=config["retain_all"], truncate_by_edge=config["truncate_by_edge"],
        )
    except Exception as error:
        print(f"BLOCKED: OSM download failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
    original_stats = validate_graph(graph)
    original_path = ROAD / "manhattan.graphml"
    ox.save_graphml(graph, original_path)
    largest = max(nx.strongly_connected_components(graph), key=len)
    working = graph.subgraph(largest).copy()
    working_path = ROAD / "manhattan_working.graphml"
    ox.save_graphml(working, working_path)
    export_geojson(graph, ROAD / "manhattan.geojson")
    export_geojson(working, ROAD / "manhattan_working.geojson")
    # Validate the actual persisted graph rather than only the in-memory copy.
    reloaded = ox.load_graphml(working_path)
    router = Router(reloaded)
    nodes = sorted(reloaded)
    pairs = [(nodes[0], nodes[-1]), (nodes[-1], nodes[0]), (nodes[len(nodes)//3], nodes[2*len(nodes)//3])]
    examples = []
    for source, destination in pairs:
        route = router.route(source, destination)
        dijkstra = nx.dijkstra_path_length(reloaded, source, destination, weight="length")
        examples.append({"source": source, "destination": destination,
                         "distance_m": route.distance_m, "dijkstra_distance_m": dijkstra,
                         "node_count": len(route.nodes), "edges": route.edges})
    metadata = {
        "bbox": bbox, "timestamp": datetime.now(timezone.utc).isoformat(),
        "crs": str(graph.graph["crs"]), "osmnx_version": ox.__version__,
        "networkx_version": nx.__version__, "python_version": sys.version.split()[0],
        "source": "OpenStreetMap via OSMnx / Overpass", "attribution": "© OpenStreetMap contributors (ODbL)",
        "source_url": "https://www.openstreetmap.org/copyright",
        "overpass_url": ox.settings.overpass_url, "download_settings": config,
        "config_sha256": sha256(config_path), "graph_sha256": sha256(original_path),
        "node_count": len(graph), "edge_count": graph.number_of_edges(),
        "original": original_stats, "working": validate_graph(reloaded),
        "working_graph_sha256": sha256(working_path),
        "removed_node_fraction": 1 - len(working) / len(graph),
        "removed_edge_fraction": 1 - working.number_of_edges() / graph.number_of_edges(),
        "heuristic_scale": router.heuristic_scale, "routing_examples": examples,
        "geojson_sha256": sha256(ROAD / "manhattan.geojson"),
        "working_geojson_sha256": sha256(ROAD / "manhattan_working.geojson"),
        "taxi_2016_coverage": "Not assessed; Phase 2 required",
        "temporal_limitation": "Current OSM snapshot, not the historical 2016 road network",
    }
    (ROAD / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "downloaded", "nodes": len(graph), "edges": graph.number_of_edges(),
                      "strong_components": len(original_stats["strong_component_sizes"]),
                      "working_nodes": len(working), "graph_sha256": metadata["graph_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
