"""Offline Phase 3C feasibility checks; never trains or changes existing artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import osmnx as ox
import pandas as pd

from ml.preprocess import ROOT, sha256

FOLDER = ROOT / "data/uber_movement/feasibility"


def observation_stats(values):
    observed = np.isfinite(values) & (values > 0)
    return {
        "rows": len(values), "columns": values.shape[1],
        "positive_observations": int(observed.sum()),
        "rows_with_any_observation": int(observed.any(axis=1).sum()),
        "missing_zero_fraction": float((values == 0).mean()),
        "observed_edges_per_column_min_median_max": np.quantile(observed.sum(axis=0), [0, .5, 1]).tolist(),
        "observed_counts_by_day": observed.reshape(len(values), 11, 24).sum(axis=(0, 2)).tolist(),
        "observed_fraction_by_hour_of_day": observed.reshape(len(values), 11, 24).mean(axis=(0, 1)).tolist(),
        "observed_counts_per_column": observed.sum(axis=0).tolist(),
        "positive_mph_quantiles_min_median_p95_p99_max": np.quantile(values[observed], [0, .5, .95, .99, 1]).tolist(),
    }


def main():
    road_path = FOLDER / "road.csv"
    npz_path = FOLDER / "hourly_speed_mat_2019_3.npz"
    road = pd.read_csv(road_path)  # Preserve file order; Unnamed: 0 is NOT the NPZ row index.
    columns = ["osm_way_id", "osm_start_node_id", "osm_end_node_id"]
    assert not road[columns].isna().any().any()
    assert not road.duplicated(columns).any()
    # Pin downloaded bytes to the repository Git blob identities already inspected.
    for path, expected in ((road_path, "e44e4f9ad62726994604e5fb642a8ecfb40e3065"),
                           (npz_path, "05f6bb7852a29fd49b9caeed13c27bba543b19e7")):
        content = path.read_bytes()
        assert hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == expected
    with np.load(npz_path, allow_pickle=False) as archive:
        assert archive.files == ["arr_0"]
        matrix = archive["arr_0"]
    assert matrix.shape == (len(road), 264)
    graph_path = ROOT / "data/road/manhattan_working.graphml"
    phase1 = json.loads((ROOT / "data/road/metadata.json").read_text())
    assert sha256(graph_path) == phase1["working_graph_sha256"]
    graph = ox.load_graphml(graph_path)
    triples = {tuple(row): i for i, row in enumerate(road[columns].to_numpy())}
    pairs = {}
    for i, row in enumerate(road[columns].to_numpy()):
        pairs.setdefault((int(row[1]), int(row[2])), []).append(i)
    candidates = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        ways = data["osmid"] if isinstance(data["osmid"], list) else [data["osmid"]]
        strict = [triples[(w, u, v)] for w in ways if (w, u, v) in triples]
        endpoint_only = pairs.get((u, v), [])
        if endpoint_only:
            candidates.append({"u": u, "v": v, "key": key, "strict_rows": strict,
                               "directed_endpoint_rows": endpoint_only,
                               "geometry_verified": False})
    strict_candidates = [c for c in candidates if c["strict_rows"]]
    # This is an ID-candidate diagnostic, explicitly not validated spatial coverage.
    assert all(len(c["strict_rows"]) == 1 for c in strict_candidates)
    candidate_values = matrix[[c["strict_rows"][0] for c in strict_candidates]]
    observed_candidates = int((candidate_values > 0).any(axis=1).sum())
    report = {
        "status": "PARTIAL", "source": json.loads((FOLDER / "source.json").read_text()),
        "road_schema": {k: str(v) for k, v in road.dtypes.items()}, "road_rows": len(road),
        "row_mapping": "NPZ row i is road.csv positional row i per published preprocessing code; ignore exported CSV index values; no sorting performed.",
        "unit": "mph, speed_mph_mean per published processing and dataset plotting code",
        "time_axis": "2019-03-01 through 2019-03-11, column=(day-1)*24+hour per published preprocessing; NPZ retains no UTC epochs.",
        "all_city": observation_stats(matrix),
        "quality": {"negative": int((matrix < 0).sum()), "nan": int(np.isnan(matrix).sum()),
                    "infinite": int(np.isinf(matrix).sum()), "entirely_zero_columns": np.flatnonzero((matrix > 0).sum(axis=0) == 0).tolist(),
                    "dst_caveat": "Column 218 is day 10, hour 02, matching NYC spring DST gap. Do not treat it as an ordinary observed zero-speed hour. Confirm source local-time policy before training."},
        "working_graph_edges": graph.number_of_edges(),
        "directed_endpoint_candidate_edges": len(candidates), "strict_triple_candidate_edges": len(strict_candidates),
        "strict_candidates_with_any_observation": observed_candidates,
        "strict_id_candidate_fraction_of_graph": len(strict_candidates) / graph.number_of_edges(),
        "strict_observed_candidate_fraction_of_graph": observed_candidates / graph.number_of_edges(),
        "strict_id_candidate_temporal_stats": observation_stats(candidate_values),
        "validated_geometry_edge_coverage": None,
        "geometry_limitation": "road.csv has IDs but no coordinates/polyline. Historical Overpass attempts failed (406 / 429 / timeout); current-vs-2019 geometry, direction legality and topology are not validated. ID candidates are not confirmed matches.",
        "license": "Downloaded repository LICENSE is MIT for software. Do not assume it overrides upstream Uber Movement or OSM data terms; the linked Movement toolkit distinguishes CC Attribution Non-Commercial speeds from ODbL OSM data.",
        "artifact_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (road_path, npz_path, graph_path, FOLDER / "LICENSE", FOLDER / "usage.txt", Path(__file__))},
    }
    (FOLDER / "checks.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (FOLDER / "edge_candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "road_rows", "working_graph_edges", "strict_triple_candidate_edges",
                                           "strict_candidates_with_any_observation", "validated_geometry_edge_coverage")}))


if __name__ == "__main__":
    main()
