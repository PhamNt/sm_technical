"""Fetch only OSM histories needed to validate existing Uber ID candidates."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import osmnx as ox
import pandas as pd
import requests

from ml.preprocess import ROOT, sha256

OUT = ROOT / "data/uber_movement/phase3d/history"
START, END = "2019-03-01T00:00:00Z", "2019-03-12T00:00:00Z"


def active_versions(elements):
    earlier = [x for x in elements if x["timestamp"] <= START]
    return ([max(earlier, key=lambda x: x["version"])] if earlier else []) + [x for x in elements if START < x["timestamp"] < END]


def fetch(kind, identifier):
    path = OUT / f"{kind}_{identifier}.json"
    if path.exists():
        return json.loads(path.read_text())["elements"]
    url = f"https://api.openstreetmap.org/api/0.6/{kind}/{identifier}/history.json"
    response = requests.get(url, timeout=40, headers={"User-Agent": "SmartLogistics-NYC/Phase3D (academic OSM-history validation)"})
    response.raise_for_status()
    elements = active_versions(response.json()["elements"])
    kept = [{k: v for k, v in x.items() if k in ("id", "version", "timestamp", "visible", "nodes", "lat", "lon", "tags")} for x in elements]
    path.write_text(json.dumps({"source_url": url, "response_sha256": hashlib.sha256(response.content).hexdigest(),
                                "window": [START, END], "elements": kept}), encoding="utf-8")
    return kept


def fetch_batch(kind, identifiers):
    values, errors = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(fetch, kind, i): i for i in identifiers}
        for number, future in enumerate(as_completed(futures), 1):
            identifier = futures[future]
            try:
                values[identifier] = future.result()
            except (requests.RequestException, ValueError, KeyError) as error:
                errors[identifier] = str(error)[:250]
            if number % 50 == 0 or number == len(futures):
                print(f"{kind}: {number}/{len(futures)} checked; errors={len(errors)}", flush=True)
    return values, errors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    graph = ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    road = pd.read_csv(ROOT / "data/uber_movement/feasibility/road.csv")
    pairs = set(graph.edges())
    rows = [x for x in road.itertuples() if (int(x.osm_start_node_id), int(x.osm_end_node_id)) in pairs]
    way_ids = sorted({int(x.osm_way_id) for x in rows})
    ways, way_errors = fetch_batch("way", way_ids)
    node_ids = set()
    for row in rows:
        for version in ways.get(int(row.osm_way_id), []):
            nodes = version.get("nodes", [])
            u, v = int(row.osm_start_node_id), int(row.osm_end_node_id)
            if nodes.count(u) == nodes.count(v) == 1:
                a, b = sorted([nodes.index(u), nodes.index(v)])
                node_ids.update(nodes[a:b+1])
    print(f"Only {len(node_ids)} historical nodes needed for candidate subsegments", flush=True)
    _, node_errors = fetch_batch("node", sorted(node_ids))
    manifest = {"source": "OpenStreetMap API histories; ODbL", "window": [START, END],
                "ways_requested": len(way_ids), "nodes_requested": len(node_ids),
                "way_errors": way_errors, "node_errors": node_errors,
                "files_sha256": {p.name: sha256(p) for p in sorted(OUT.glob("*.json")) if p.name != "manifest.json"}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
