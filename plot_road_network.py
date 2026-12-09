"""Create report figures from the repository's existing OSM road/scenario data.

Run from the repository: python plot_road_network.py
Dependencies: networkx, matplotlib, shapely (no OSM download required).
Outputs default to the repository root; use --output-dir to change this.
The original graph includes boundary branches omitted from the routing SCC.
Scenario depot/shop roles are reused as supplied, never sampled or generated.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import networkx as nx
from shapely import wkt
from shapely.geometry import LineString, box


ROOT = Path(__file__).resolve().parent
WEST, SOUTH, EAST, NORTH = -74.0110, 40.7385, -73.9754, 40.7655
ROAD, NODE, SHOP, DEPOT = "#9aa6ae", "#536471", "#087eaf", "#d44928"


def read_inputs(graph_path: Path, locations_path: Path):
    """Read real node coordinates and clip every edge, including boundary edges."""
    graph = nx.read_graphml(graph_path)
    if str(graph.graph.get("crs", "")).lower() not in {"epsg:4326", "wgs84"}:
        raise ValueError("The GraphML must use WGS84 longitude/latitude (EPSG:4326).")
    positions = {}
    for node, attrs in graph.nodes(data=True):
        x, y = float(attrs["x"]), float(attrs["y"])
        if not (math.isfinite(x) and math.isfinite(y) and -180 <= x <= 180 and -90 <= y <= 90):
            raise ValueError(f"Invalid x/y coordinates for node {node}")
        positions[node] = (x, y)

    bounds = box(WEST, SOUTH, EAST, NORTH)
    segments = []
    visible_edges = 0
    for u, v, attrs in graph.edges(data=True):
        geometry = (
            wkt.loads(attrs["geometry"])
            if attrs.get("geometry") else LineString([positions[u], positions[v]])
        )
        if geometry.geom_type not in {"LineString", "MultiLineString"}:
            raise ValueError(f"Unsupported road geometry on edge {u} -> {v}")
        clipped = geometry.intersection(bounds)
        parts = list(clipped.geoms) if hasattr(clipped, "geoms") else [clipped]
        lines = [list(part.coords) for part in parts
                 if part.geom_type == "LineString" and not part.is_empty]
        if lines:
            visible_edges += 1
            segments.extend(lines)
    nodes = [xy for xy in positions.values()
             if WEST <= xy[0] <= EAST and SOUTH <= xy[1] <= NORTH]
    if not nodes or not segments:
        raise ValueError("The graph has no road network within the study bbox.")

    metadata = json.loads(locations_path.read_text(encoding="utf-8"))
    locations = metadata["locations"]
    depots = [p for p in locations if p["type"] == "depot"]
    shops = sorted((p for p in locations if p["type"] == "shop"), key=lambda p: p["id"])
    if len(depots) != 1 or len(shops) != 20:
        raise ValueError(f"Expected 1 depot and 20 shops; got {len(depots)} and {len(shops)}.")
    selected = depots + shops
    if len({p["id"] for p in selected}) != 21:
        raise ValueError("Depot/shop IDs must be unique.")
    if len({str(p["road_node_id"]) for p in selected}) != 21:
        raise ValueError("Depot/shop road nodes must be distinct.")
    for place in selected:
        node_id = str(place["road_node_id"])
        if node_id not in positions:
            raise ValueError(f"{place['id']}: road node {node_id} is absent from the graph.")
        x, y = positions[node_id]
        if not (WEST <= x <= EAST and SOUTH <= y <= NORTH):
            raise ValueError(f"{place['id']} lies outside the study bbox.")
        # GraphML coordinates remain authoritative if a JSON coordinate is missing.
        for field, value in (("longitude", x), ("latitude", y)):
            if field in place and not math.isclose(float(place[field]), value, abs_tol=1e-7, rel_tol=0):
                raise ValueError(f"{place['id']}: {field} disagrees with its GraphML node.")
    return graph, positions, segments, nodes, depots[0], shops, visible_edges


def draw_figure(data, output: Path, labeled: bool, dpi: int):
    graph, positions, segments, nodes, depot, shops, edge_count = data
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "savefig.facecolor": "white", "axes.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(10, 11), facecolor="white")
        fig.subplots_adjust(left=0.115, right=0.965, bottom=0.20, top=0.90)
        ax.add_collection(LineCollection(segments, colors=ROAD, linewidths=0.85, zorder=1))
        ax.scatter(*zip(*nodes), s=7, color=NODE, linewidths=0, zorder=2)
        shop_xy = [positions[str(p["road_node_id"])] for p in shops]
        ax.scatter(*zip(*shop_xy), s=74, marker="o", color=SHOP,
                   edgecolors="white", linewidths=1.15, zorder=4, clip_on=False)
        depot_xy = positions[str(depot["road_node_id"])]
        ax.scatter(*depot_xy, s=310, marker="*", color=DEPOT,
                   edgecolors="white", linewidths=1.1, zorder=5)
        ax.set(xlim=(WEST, EAST), ylim=(SOUTH, NORTH),
               xlabel="Longitude (WGS84)", ylabel="Latitude (WGS84)")
        # Correct for longitude convergence at the study area's central latitude.
        ax.set_aspect(1 / math.cos(math.radians((SOUTH + NORTH) / 2)))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.tick_params(labelsize=9, color="#89949c")
        for spine in ax.spines.values():
            spine.set_color("#65737e")
            spine.set_linewidth(0.9)
        if labeled:
            for place in [depot] + shops:
                x, y = positions[str(place["road_node_id"])]
                is_depot = place["type"] == "depot"
                label = "Depot" if is_depot else "Shop " + place["id"].rsplit("_", 1)[-1]
                dx = -10 if x > EAST - 0.004 else 10
                dy = -13 if y > NORTH - 0.002 else 12
                ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha="right" if dx < 0 else "left", va="top" if dy < 0 else "bottom",
                            fontsize=8.5, fontweight="bold", color=DEPOT if is_depot else "#075377",
                            bbox={"boxstyle": "round,pad=0.23", "fc": "white",
                                  "ec": "#d7dee3", "lw": 0.55, "alpha": 0.97},
                            arrowprops={"arrowstyle": "-", "color": "#74818a", "lw": 0.65},
                            zorder=6, annotation_clip=False)
        fig.suptitle("Midtown Manhattan | Road network", x=0.54, y=0.965,
                     fontsize=19, fontweight="bold", color="#243746")
        fig.text(0.54, 0.927,
                 f"{len(nodes):,} nodes  /  {edge_count:,} directed edges  /  1 depot  /  20 shops"
                 + ("  |  Labeled locations" if labeled else "  |  Overview"),
                 ha="center", fontsize=10, color="#536471")
        handles = [
            Line2D([], [], color=ROAD, lw=1.5, label="Road edge"),
            Line2D([], [], marker="o", linestyle="none", color=NODE, markersize=4, label="Road node"),
            Line2D([], [], marker="*", linestyle="none", color=DEPOT, markersize=15, label="Depot"),
            Line2D([], [], marker="o", linestyle="none", color=SHOP, markersize=8, label="Shop (20)"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.13),
                   ncol=4, frameon=False, fontsize=10)
        fig.text(0.54, 0.105,
                 f"Study bbox: longitude [{WEST:.4f}, {EAST:.4f}] | latitude [{SOUTH:.4f}, {NORTH:.4f}]",
                 ha="center", fontsize=8.5, color="#536471")
        fig.text(0.54, 0.08,
                 "Existing scenario locations on OSM nodes; businesses/addresses are not verified.\n"
                 "Source: project GraphML and default_locations.json | © OpenStreetMap contributors (ODbL)",
                 ha="center", va="top", fontsize=8, color="#536471", linespacing=1.6)
        fig.savefig(output, dpi=dpi, facecolor="white",
                    metadata={"Title": "Midtown Manhattan road network",
                              "Description": f"Graph: {graph.number_of_nodes()} nodes, "
                                             f"{graph.number_of_edges()} directed edges; clipped to study bbox."})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/road/manhattan.graphml")
    parser.add_argument("--locations", type=Path, default=ROOT / "data/scenarios/default_locations.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    data = read_inputs(args.graph, args.locations)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Graph: {args.graph.resolve()}")
    print(f"Locations: {args.locations.resolve()}")
    print(f"Within bbox: {len(data[3])} nodes, {data[6]} directed edges; 1 depot, 20 shops.")
    for labeled, name in ((False, "road_network_overview.png"), (True, "road_network_labeled.png")):
        output = args.output_dir / name
        draw_figure(data, output, labeled, args.dpi)
        print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
