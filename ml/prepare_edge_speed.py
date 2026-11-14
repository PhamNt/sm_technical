"""Phase 3D: conservative historical mapping, shared features and independent splits.

No model training, speed imputation or changes to Phase 1-3 artifacts.
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString
from shapely.strtree import STRtree

from backend.routing.graph import edge_geometry
from ml.preprocess import ROOT, sha256

SOURCE = ROOT / "data/uber_movement/feasibility"
OUT = ROOT / "data/uber_movement/phase3d"
HISTORY = OUT / "history"


def list_value(value):
    return value if isinstance(value, list) else [value]


def history(kind, identifier):
    path = HISTORY / f"{kind}_{identifier}.json"
    return json.loads(path.read_text())["elements"] if path.exists() else []


def historical_segment(way_versions, u, v):
    """Accept only one stable, legal directed node sequence throughout the window."""
    if not way_versions or way_versions[0]["timestamp"] > "2019-03-01T00:00:00Z":
        return None, "missing_way_history"
    paths = []
    for way in way_versions:
        nodes = way.get("nodes", [])
        if not way.get("visible", True) or nodes.count(u) != 1 or nodes.count(v) != 1:
            return None, "historical_endpoints_absent_or_ambiguous"
        a, b = nodes.index(u), nodes.index(v)
        tags = way.get("tags", {})
        oneway = tags.get("oneway", "yes" if tags.get("junction") == "roundabout" or tags.get("highway") == "motorway" else "no")
        if oneway not in ("yes", "1", "true", "-1", "no", "0", "false"):
            return None, "historical_direction_ambiguous"
        if (oneway in ("yes", "1", "true") and a > b) or (oneway == "-1" and a < b):
            return None, "historical_direction_forbidden"
        paths.append(nodes[a:b+1] if a < b else list(reversed(nodes[b:a+1])))
    if any(path != paths[0] for path in paths[1:]):
        return None, "segment_topology_changed_within_window"
    coordinates = []
    for node in paths[0]:
        versions = history("node", node)
        if not versions or versions[0]["timestamp"] > "2019-03-01T00:00:00Z":
            return None, "missing_node_history"
        if any(not x.get("visible", True) or "lon" not in x or "lat" not in x for x in versions):
            return None, "historical_node_deleted"
        points = [(float(x["lon"]), float(x["lat"])) for x in versions]
        if any(point != points[0] for point in points[1:]):
            return None, "geometry_changed_within_window"
        coordinates.append(points[0])
    return LineString(coordinates), "historical_geometry_available"


def geometry_agreement(old, current, config):
    if old.length <= 0 or current.length <= 0:
        return False, float("inf"), float("inf"), 0.0
    hausdorff = old.hausdorff_distance(current)
    endpoint = max(math.dist(old.coords[0], current.coords[0]), math.dist(old.coords[-1], current.coords[-1]))
    ratio = current.length / old.length
    low, high = config["mapping_length_ratio"]
    return (hausdorff <= config["mapping_max_hausdorff_m"] and endpoint <= config["mapping_max_endpoint_drift_m"] and low <= ratio <= high), hausdorff, endpoint, ratio


def physical_groups(graph, lines, config):
    """Over-group corridors rather than allow reverse/parallel segment leakage."""
    edges = list(graph.edges(keys=True))
    groups = nx.utils.UnionFind(range(len(edges)))
    ways, endpoints = {}, {}
    angles = []
    for i, (u, v, k) in enumerate(edges):
        for way in list_value(graph[u][v][k]["osmid"]):
            if way in ways:
                groups.union(i, ways[way])
            ways[way] = i
        pair = tuple(sorted((u, v)))
        if pair in endpoints:
            groups.union(i, endpoints[pair])
        endpoints[pair] = i
        a, b = lines[i].coords[0], lines[i].coords[-1]
        angles.append(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180)
    tree = STRtree(lines)
    buffers = [line.buffer(config["group_parallel_buffer_m"]) for line in lines]
    for i, line in enumerate(lines):
        for j in tree.query(buffers[i]):
            j = int(j)
            if j <= i:
                continue
            difference = abs(angles[i] - angles[j])
            if min(difference, 180 - difference) > config["group_parallel_max_angle_degrees"]:
                continue
            if line.intersection(buffers[j]).length / line.length >= config["group_parallel_min_overlap"] and lines[j].intersection(buffers[i]).length / lines[j].length >= config["group_parallel_min_overlap"]:
                groups.union(i, j)
    members = {}
    for i, edge in enumerate(edges):
        members.setdefault(groups[i], []).append(edge)
    names = {root: "physical_" + hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest()[:16] for root, items in members.items()}
    return [names[groups[i]] for i in range(len(edges))]


def group_partitions(group_ids, seed, fractions):
    unique = sorted(set(group_ids), key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest())
    first, second = int(len(unique) * fractions[0]), int(len(unique) * sum(fractions[:2]))
    return {group: "train" if i < first else "val" if i < second else "test" for i, group in enumerate(unique)}


def temporal_partition(timestamp, config):
    return "train" if timestamp < pd.Timestamp(config["temporal_validation_start"]) else "val" if timestamp < pd.Timestamp(config["temporal_test_start"]) else "test"


def departure_features(times):
    """Input is NYC local wall time; caller must resolve timezone/DST first."""
    time = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    hour = time.dt.hour + time.dt.minute / 60
    day = time.dt.day_of_week
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
                         "weekday_sin": np.sin(2 * np.pi * day / 7), "weekday_cos": np.cos(2 * np.pi * day / 7),
                         "is_weekend": (day >= 5).astype(float)})


def static_features(graph, lines):
    classes = sorted({c for *_, d in graph.edges(data=True) for c in list_value(d["highway"])})
    records = []
    for (u, v, key, d), line in zip(graph.edges(keys=True, data=True), lines):
        a, b = graph.nodes[u], graph.nodes[v]
        dx, dy = line.coords[-1][0] - line.coords[0][0], line.coords[-1][1] - line.coords[0][1]
        chord = math.hypot(dx, dy)
        bearing = math.atan2(dx, dy)
        row = {"u": u, "v": v, "key": key, "edge_id": f"{u}:{v}:{key}",
               "start_latitude": float(a["y"]), "start_longitude": float(a["x"]),
               "end_latitude": float(b["y"]), "end_longitude": float(b["x"]),
               "centroid_x_m": line.centroid.x, "centroid_y_m": line.centroid.y,
               "length_m": float(d["length"]), "sinuosity": max(1.0, line.length / chord) if chord > 0 else 1.0,
               "bearing_sin": math.sin(bearing), "bearing_cos": math.cos(bearing), "oneway": float(d["oneway"]),
               "bridge": float(any(str(x) not in ("no", "false", "0") for x in list_value(d.get("bridge", "no")))),
               "tunnel": float(any(str(x) not in ("no", "false", "0") for x in list_value(d.get("tunnel", "no")))),
               "start_out_degree": float(graph.out_degree(u)), "end_in_degree": float(graph.in_degree(v))}
        row.update({"road_class_" + c: float(c in list_value(d["highway"])) for c in classes})
        records.append(row)
    frame = pd.DataFrame(records)
    features = [c for c in frame if c not in ("u", "v", "key", "edge_id")]
    return frame, features


def source_integrity():
    p2 = json.loads((ROOT / "data/taxi/metadata.json").read_text())
    p3 = json.loads((ROOT / "ml/artifacts/eta_metadata.json").read_text())
    sources = {**p2["artifact_sha256"], **p3["training_source_sha256"], **p3["code_sha256"],
               "ml/artifacts/eta_lightgbm.txt": p3["model_sha256"], "ml/artifacts/eta_metrics.json": p3["metrics_sha256"]}
    for path, expected in sources.items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Immutable source changed: {path}")
    return sources


def main():
    frozen = source_integrity()
    config_path = ROOT / "config/edge_speed.json"
    config = json.loads(config_path.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    graph = ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    transformer = Transformer.from_crs(4326, 32618, always_xy=True)
    project = lambda line: shapely.transform(line, transformer.transform, interleaved=False)
    lines = [project(edge_geometry(graph, u, v, k)) for u, v, k in graph.edges(keys=True)]
    edges, feature_names = static_features(graph, lines)
    edges["physical_group"] = physical_groups(graph, lines, config)
    partitions = group_partitions(edges.physical_group, config["seed"], config["edge_holdout_fractions"])
    edges["edge_holdout_split"] = edges.physical_group.map(partitions)
    road = pd.read_csv(SOURCE / "road.csv")
    speed = np.load(SOURCE / "hourly_speed_mat_2019_3.npz", allow_pickle=False)["arr_0"]
    if speed.shape != (len(road), 264):
        raise ValueError("NPZ row/calendar mapping mismatch")
    lookup = {}
    for row in road.itertuples():
        lookup.setdefault((int(row.osm_start_node_id), int(row.osm_end_node_id)), []).append(row.Index)
    mapping = []
    for edge_index, ((u, v, key, data), current) in enumerate(zip(graph.edges(keys=True, data=True), lines)):
        for row_index in lookup.get((u, v), []):
            old_way = int(road.iloc[row_index].osm_way_id)
            old_versions = history("way", old_way)
            old, reason = historical_segment(old_versions, u, v)
            approved, distance, endpoint, ratio = False, None, None, None
            if old is not None:
                approved, distance, endpoint, ratio = geometry_agreement(project(old), current, config)
                reason = "verified_historical_geometry_and_direction" if approved else "geometry_or_length_mismatch"
            if approved:
                old_classes = {x.get("tags", {}).get("highway") for x in old_versions}
                if not old_classes.issubset(set(list_value(data["highway"]))):
                    approved, reason = False, "road_class_changed_since_2019"
            mapping.append({"edge_index": edge_index, "edge_id": f"{u}:{v}:{key}", "uber_row": row_index,
                            "uber_way": old_way, "approved": approved, "reason": reason,
                            "hausdorff_m": distance, "endpoint_drift_m": endpoint, "length_ratio": ratio})
    mapping = pd.DataFrame(mapping)
    # Reject ambiguous parallel keys/multiple alternative Uber segments; no label duplication.
    chosen = mapping.loc[mapping.approved]
    bad_edges = set(chosen.edge_id[chosen.edge_id.duplicated(keep=False)])
    bad_rows = set(chosen.uber_row[chosen.uber_row.duplicated(keep=False)])
    ambiguous = mapping.approved & (mapping.edge_id.isin(bad_edges) | mapping.uber_row.isin(bad_rows))
    mapping.loc[ambiguous, ["approved", "reason"]] = [False, "ambiguous_many_to_many_mapping"]
    approved = mapping.loc[mapping.approved]
    slots = pd.DataFrame({"column": range(264), "departure_local": pd.date_range("2019-03-01", periods=264, freq="h")})
    localized = slots.departure_local.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    slots["valid_local_time"] = localized.notna()
    slots["departure_utc"] = localized.dt.tz_convert("UTC")
    # Histories were bounded in UTC, whereas source day/hour are local calendar bins.
    # Require the whole hourly observation interval to fit inside the proof window.
    slots["within_history_window"] = (slots.departure_utc >= pd.Timestamp(config["historical_window"][0])) & ((slots.departure_utc + pd.Timedelta(hours=1)) <= pd.Timestamp(config["historical_window"][1]))
    slots["temporal_split"] = slots.departure_local.map(lambda x: temporal_partition(x, config))
    records = []
    for row in approved.itertuples():
        for column in np.flatnonzero(np.isfinite(speed[row.uber_row]) & (speed[row.uber_row] > 0) & slots.valid_local_time.to_numpy() & slots.within_history_window.to_numpy()):
            records.append({"edge_id": row.edge_id, "uber_row": row.uber_row, "column": int(column),
                            "observed_speed_mps": float(speed[row.uber_row, column]) * config["mph_to_mps"],
                            "label_source": "observed_uber_hourly_mean"})
    observations = pd.DataFrame(records, columns=["edge_id", "uber_row", "column", "observed_speed_mps", "label_source"])
    observations = observations.merge(slots[["column", "departure_local", "temporal_split"]], on="column", how="left")
    observations = observations.merge(edges[["edge_id", "physical_group", "edge_holdout_split"]], on="edge_id", how="left")
    counts = observations.edge_id.value_counts()
    edges["observed_label_count"] = edges.edge_id.map(counts).fillna(0).astype(int)
    edges["has_observed_label"] = edges.observed_label_count > 0
    bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
    mid_lon = (edges.start_longitude + edges.end_longitude) / 2
    mid_lat = (edges.start_latitude + edges.end_latitude) / 2
    grid_x = np.floor((mid_lon - bbox["west"]) / (bbox["east"] - bbox["west"]) * 4).clip(0, 3).astype(int)
    grid_y = np.floor((mid_lat - bbox["south"]) / (bbox["north"] - bbox["south"]) * 4).clip(0, 3).astype(int)
    edges["spatial_cell"] = grid_y * 4 + grid_x
    # Evaluation schemes are separate views; never intersect their train/val/test flags.
    split_counts = {scheme: {split: {"observations": int((observations[scheme] == split).sum()),
                    "edges": int(observations.loc[observations[scheme] == split, "edge_id"].nunique()),
                    "groups": int(observations.loc[observations[scheme] == split, "physical_group"].nunique()),
                    "departure_min_local": str(observations.loc[observations[scheme] == split, "departure_local"].min()),
                    "departure_max_local": str(observations.loc[observations[scheme] == split, "departure_local"].max())}
                    for split in ("train", "val", "test")} for scheme in ("temporal_split", "edge_holdout_split")}
    # Descriptive support checks use feature/label availability, not label-derived statistics.
    observed = edges.loc[edges.has_observed_label]
    holdout_train = edges.loc[edges.has_observed_label & edges.edge_holdout_split.eq("train")]
    diagnostics = {}
    for feature in [c for c in feature_names if c.startswith("road_class_")]:
        all_class = edges.loc[edges[feature] == 1]
        labeled_class = observed.loc[observed[feature] == 1]
        train_class = holdout_train.loc[holdout_train[feature] == 1]
        supported = len(train_class) >= config["road_class_min_train_edges_for_support"] and train_class.physical_group.nunique() >= config["road_class_min_train_groups_for_support"]
        diagnostics[feature] = {"all_edges": len(all_class), "labeled_edges": len(labeled_class),
                                "label_coverage_fraction": len(labeled_class) / len(all_class),
                                "all_fraction": len(all_class) / len(edges), "labeled_fraction": len(labeled_class) / len(observed) if len(observed) else None,
                                "holdout_train_edges": len(train_class), "holdout_train_groups": train_class.physical_group.nunique(),
                                "support": "limited_observed_support" if supported else "OOD_or_insufficient_evidence"}
    edges["ood_road_class"] = False
    for feature, diagnostic in diagnostics.items():
        if diagnostic["support"] != "limited_observed_support":
            edges["ood_road_class"] |= edges[feature].eq(1)
    location_support = {}
    for cell in sorted(edges.spatial_cell.unique()):
        all_cell = edges.loc[edges.spatial_cell == cell]
        labeled_cell = observed.loc[observed.spatial_cell == cell]
        train_cell = holdout_train.loc[holdout_train.spatial_cell == cell]
        location_support[str(int(cell))] = {"all_edges": len(all_cell), "labeled_edges": len(labeled_cell),
            "holdout_train_edges": len(train_cell), "holdout_train_groups": train_cell.physical_group.nunique(),
            "support": "limited_observed_support" if len(train_cell) >= 10 and train_cell.physical_group.nunique() >= 3 else "OOD_or_insufficient_evidence"}
    edges["ood_location"] = edges.spatial_cell.map(lambda c: location_support[str(c)]["support"] != "limited_observed_support")
    length_support = {}
    for name, low, high in (("le50m", 0, 50), ("gt50_le150m", 50, 150), ("gt150_le300m", 150, 300), ("gt300m", 300, float("inf"))):
        length_support[name] = {population: int(((frame.length_m > low) & (frame.length_m <= high)).sum())
                               for population, frame in (("all_edges", edges), ("labeled_edges", observed), ("holdout_train_edges", holdout_train))}
    continuous = {}
    for feature in ["length_m", "centroid_x_m", "centroid_y_m", "sinuosity", "bearing_sin", "bearing_cos", "start_out_degree", "end_in_degree"]:
        continuous[feature] = {}
        for name, frame in (("all", edges), ("labeled", observed), ("edge_holdout_train", holdout_train)):
            continuous[feature][name] = {"count": len(frame), **({"min": float(frame[feature].min()), "median": float(frame[feature].median()),
                "mean": float(frame[feature].mean()), "p95": float(frame[feature].quantile(.95)), "max": float(frame[feature].max())} if len(frame) else {})}
    edges["outside_labeled_feature_range"] = False
    for feature in feature_names:
        edges["outside_labeled_feature_range"] |= (~edges[feature].between(observed[feature].min(), observed[feature].max())) if len(observed) else True
    if not np.isfinite(edges[feature_names].to_numpy()).all():
        raise ValueError("Some directed edges lack finite features")
    # Shared inference inputs are complete for EVERY directed edge, without imputation.
    sample_inputs = pd.concat([edges[feature_names].reset_index(drop=True), departure_features([pd.Timestamp("2019-03-04 12:00")] * len(edges))], axis=1)
    assert len(sample_inputs) == graph.number_of_edges() and np.isfinite(sample_inputs.to_numpy()).all()
    outputs = {"edge_features.parquet": edges, "mapping.parquet": mapping,
               "observations.parquet": observations, "temporal_slots.parquet": slots}
    for name, frame in outputs.items():
        frame.to_parquet(OUT / name, index=False, compression="zstd")
    summary = {
        "status": "PREPARED_WITH_LIMITATIONS" if len(observations) else "PARTIAL_NO_APPROVED_LABELS", "architecture": config["architecture"],
        "one_model_all_edges": True, "routing_speed_fallback": False, "trained": False,
        "readiness": {"observed_training_data_available": bool(len(observations)),
                      "complete_features_for_single_model_deployment": True,
                      "full_graph_accuracy_established": False,
                      "holdout_limitation": "Unseen-edge evaluation on labeled classes cannot establish accuracy on classes with no observed Uber labels."},
        "features": {k: str(v) for k, v in sample_inputs.dtypes.items()},
        "non_feature_columns": sorted(set([c for c in edges if c not in feature_names] + ["uber_row", "column", "observed_speed_mps", "label_source", "temporal_split", "departure_local"])),
        "target": {"name": "observed_speed_mps", "source": "Real positive Uber hourly mean mph * 0.44704; zeros never used as labels"},
        "all_edges_have_complete_inference_features": True, "directed_edges": len(edges),
        "physical_holdout_groups": edges.physical_group.nunique(), "largest_group_edges": int(edges.physical_group.value_counts().max()),
        "grouping_policy": config["physical_grouping"], "config": config,
        "mapping_candidates": len(mapping), "mapping_approved_edges": approved.edge_id.nunique(),
        "labeled_edges": len(observed), "observations": len(observations), "mapping_rejection_counts": mapping.loc[~mapping.approved, "reason"].value_counts().to_dict(),
        "observed_slot_fraction_on_approved_edges": len(observations) / (len(approved) * int(slots.within_history_window.sum())) if len(approved) else None,
        "splits": split_counts,
        "calendar_slots": {"source_columns": len(slots), "valid_local_hours": int(slots.valid_local_time.sum()),
                           "inside_history_proof_window": int(slots.within_history_window.sum()),
                           "excluded_columns_outside_history": slots.loc[slots.valid_local_time & ~slots.within_history_window, "column"].tolist()},
        "evaluation_contract": {"temporal": "Train March 1-7; validation March 8-9; test March 10-11. Same segment may occur at different times. Future-time evaluation.",
                                "edge_holdout": "All times for a conservative physical group stay in one partition. Separate experiment for unseen segments; same calendar window across partitions, not future-time evaluation.",
                                "model_scope": "Separate experimental fits for the two protocols; one shared model family and one eventual deployment model, never a per-edge or hybrid routing ensemble. Protocols reuse observations and are not independent datasets.",
                                "training_gate": "Only approved mapping with genuine positive observed speeds. No pseudo labels or class-speed fallback. No accuracy results until both experiments are trained/evaluated separately."},
        "road_class_support": diagnostics, "continuous_feature_distributions": continuous,
        "location_support_4x4": location_support, "location_grid_definition": "Diagnostic-only 4x4 equal lon/lat cells; cell=y*4+x, origin southwest. All cells include water if present.",
        "length_bin_support": length_support, "ood_location_edges": int(edges.ood_location.sum()),
        "ood_road_class_edges": int(edges.ood_road_class.sum()), "outside_labeled_feature_range_edges": int(edges.outside_labeled_feature_range.sum()),
        "ood_policy": "A single model still predicts every fully featured edge, accompanied by support flags. Flags are not calibrated uncertainty; they never substitute another speed.",
        "time_policy": "Source day/hour interpreted as NYC local civil time; 2019-03-10 02:00 is nonexistent and excluded. Final four local hours of March 11 fall outside the acquired UTC history window and are quarantined. NPZ has no epochs; confirm upstream timezone before production training.",
        "limitations": ["2019 observed speeds with present OSM features are a historical experiment, not proof of current traffic accuracy. Taxi 2016 labels are not pooled.",
                        "Conservative corridor grouping reduces leakage but can produce imbalanced holdouts and fewer independent groups.",
                        "Unlabeled groups with poor class/location/length support remain OOD regardless of model being able to output a speed.",
                        "Only 11 days: insufficient evidence for seasonality, holidays or long-term deployment. License remains upstream CC BY-NC / OSM ODbL.",
                        "Observed hourly mean speed is not an instantaneous traversal speed. length/predicted_speed yields estimated edge seconds, not directly observed simulator actual time."],
        "immutable_input_hashes": frozen,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [SOURCE / "road.csv", SOURCE / "hourly_speed_mat_2019_3.npz", config_path, Path(__file__), ROOT / "ml/fetch_edge_history.py"]},
        "history_manifest_sha256": sha256(HISTORY / "manifest.json") if (HISTORY / "manifest.json").exists() else None,
        "output_sha256": {name: sha256(OUT / name) for name in outputs},
    }
    (OUT / "metadata.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    assert source_integrity() == frozen
    print(json.dumps({k: summary[k] for k in ("status", "directed_edges", "physical_holdout_groups", "mapping_approved_edges", "labeled_edges", "observations", "splits", "ood_road_class_edges")}))


if __name__ == "__main__":
    main()
