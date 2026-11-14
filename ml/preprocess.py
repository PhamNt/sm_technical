"""Offline preparation of the user's Kaggle train.csv; never downloads data."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.strtree import STRtree

from backend.routing.graph import edge_geometry, validate_graph

ROOT = Path(__file__).resolve().parents[1]
TAXI = ROOT / "data/taxi"
COORDS = ["pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"]
REQUIRED = {"id", "vendor_id", "pickup_datetime", "dropoff_datetime", "passenger_count",
            "store_and_fwd_flag", "trip_duration", *COORDS}
FEATURES = COORDS + ["pickup_hour", "pickup_day_of_week", "pickup_month", "haversine_distance_m", "bearing_degrees"]
TARGET = "trip_duration_seconds"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def geographic_features(frame):
    lat1, lon1, lat2, lon2 = (np.radians(frame[c].to_numpy(dtype=float)) for c in COORDS)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    distance = 2 * 6371009 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    bearing = np.degrees(np.arctan2(np.sin(dlon) * np.cos(lat2),
                        np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))) % 360
    return distance, bearing


def clean(raw, rules):
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if raw.empty or raw["id"].isna().any() or raw["id"].astype(str).str.strip().eq("").any() or raw["id"].duplicated().any():
        raise ValueError("Input must be nonempty with unique, non-null, nonblank IDs")
    data = raw[["id", "pickup_datetime", "dropoff_datetime", "trip_duration", *COORDS]].copy()
    data["id"] = data["id"].astype("string")
    for column in [*COORDS, "trip_duration"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").astype("float64")
    for column in ["pickup_datetime", "dropoff_datetime"]:
        data[column] = pd.to_datetime(data[column], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    counts = []

    def retain(name, mask):
        nonlocal data
        before = len(data)
        data = data.loc[mask].copy()
        counts.append({"rule": name, "removed": before - len(data), "remaining": len(data)})

    valid = np.isfinite(data[COORDS]).all(axis=1)
    for column in COORDS:
        valid &= data[column].between(-90 if "latitude" in column else -180, 90 if "latitude" in column else 180)
    for endpoint in ("pickup", "dropoff"):
        valid &= ~(data[f"{endpoint}_latitude"].eq(0) & data[f"{endpoint}_longitude"].eq(0))
    retain("finite_WGS84_coordinates_no_zero_zero_sentinel", valid)
    retain("valid_timestamps_and_dropoff_not_before_pickup",
           data["pickup_datetime"].notna() & data["dropoff_datetime"].notna() & (data["dropoff_datetime"] >= data["pickup_datetime"]))
    retain("positive_finite_duration_at_most_4_hours", np.isfinite(data["trip_duration"]) & data["trip_duration"].gt(0) & data["trip_duration"].le(rules["max_duration_seconds"]))
    distance, _ = geographic_features(data)
    retain("straight_line_speed_at_most_150_kmh", distance / data["trip_duration"].to_numpy() * 3.6 <= rules["max_straight_line_speed_kmh"])
    return data, counts


def bbox_filter(data, bbox):
    mask = pd.Series(True, index=data.index)
    for endpoint in ("pickup", "dropoff"):
        mask &= data[f"{endpoint}_longitude"].between(bbox["west"], bbox["east"], inclusive="both")
        mask &= data[f"{endpoint}_latitude"].between(bbox["south"], bbox["north"], inclusive="both")
    return data.loc[mask].copy()


def make_features(data):
    """Only coordinates and departure time are consumed, also usable at inference."""
    features = data[COORDS].astype("float64").copy()
    departure = pd.to_datetime(data["pickup_datetime"])
    features["pickup_hour"] = departure.dt.hour.astype("int8")
    features["pickup_day_of_week"] = departure.dt.day_of_week.astype("int8")
    features["pickup_month"] = departure.dt.month.astype("int8")
    features["haversine_distance_m"], features["bearing_degrees"] = geographic_features(features)
    return features[FEATURES]


def chronological_split(data, rules):
    ordered = data.sort_values(["pickup_datetime", "id"], kind="stable").reset_index(drop=True)
    n = len(ordered)
    if n < 3:
        raise ValueError("Fewer than 3 trips remain; cannot make chronological splits")
    first = ordered["pickup_datetime"].iloc[int(n * rules["train_fraction"])]
    second = ordered["pickup_datetime"].iloc[int(n * (rules["train_fraction"] + rules["validation_fraction"]))]
    time = ordered["pickup_datetime"]
    splits = {"train": ordered.loc[time < first].reset_index(drop=True),
              "val": ordered.loc[(time >= first) & (time < second)].reset_index(drop=True),
              "test": ordered.loc[time >= second].reset_index(drop=True)}
    if any(d.empty for d in splits.values()):
        raise ValueError("Timestamp ties prevent three nonempty strictly chronological splits")
    return splits


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"count": 0}
    return {"count": len(values), "min": float(values.min()), "median": float(np.median(values)),
            "mean": float(values.mean()), "p95": float(np.quantile(values, .95)),
            "p99": float(np.quantile(values, .99)), "max": float(values.max())}


def graph_coverage(data, graph):
    projector = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    lines = [shapely.transform(edge_geometry(graph, u, v, k), projector.transform, interleaved=False) for u, v, k in graph.edges(keys=True)]
    tree = STRtree(lines)
    distances = {}
    for endpoint in ("pickup", "dropoff"):
        x, y = projector.transform(data[f"{endpoint}_longitude"].to_numpy(), data[f"{endpoint}_latitude"].to_numpy())
        indices, values = tree.query_nearest(shapely.points(x, y), return_distance=True, all_matches=False)
        result = np.empty(len(data))
        result[indices[0]] = values
        distances[endpoint] = result
    def stats(values):
        return {**distribution(values), "fraction_within_100m": float(np.mean(values <= 100)),
                "fraction_within_200m": float(np.mean(values <= 200))}
    return {"method": "Nearest full directed edge polyline; EPSG:32618 (UTM 18N), metres; no snapping/filtering",
            **{key: stats(value) for key, value in distances.items()},
            "all_endpoints": stats(np.concatenate(list(distances.values()))),
            "trips_both_within_100m": float(np.mean(np.maximum(*distances.values()) <= 100)),
            "trips_both_within_200m": float(np.mean(np.maximum(*distances.values()) <= 200))}


def temporal_counts(data):
    time = data["pickup_datetime"]
    return {"month": {str(k): int(v) for k, v in time.dt.month.value_counts().reindex(range(1, 13), fill_value=0).sort_index().items()},
            "hour": {str(k): int(v) for k, v in time.dt.hour.value_counts().reindex(range(24), fill_value=0).sort_index().items()},
            "day_of_week_monday_0": {str(k): int(v) for k, v in time.dt.day_of_week.value_counts().reindex(range(7), fill_value=0).sort_index().items()}}


def regional_coverage(data, splits, bbox, cells):
    def regions(frame):
        result = pd.DataFrame(index=frame.index)
        for endpoint in ("pickup", "dropoff"):
            x = np.floor((frame[f"{endpoint}_longitude"] - bbox["west"]) / (bbox["east"] - bbox["west"]) * cells).clip(0, cells - 1).astype(int)
            y = np.floor((frame[f"{endpoint}_latitude"] - bbox["south"]) / (bbox["north"] - bbox["south"]) * cells).clip(0, cells - 1).astype(int)
            result[endpoint] = y * cells + x
        result["hour"] = frame["pickup_hour"]
        return result
    labels = regions(data)
    labels[TARGET] = data[TARGET]
    labels["haversine_distance_m"] = data["haversine_distance_m"]
    pair = labels.groupby(["pickup", "dropoff"]).agg(
        count=(TARGET, "size"), duration_median_s=(TARGET, "median"),
        duration_p95_s=(TARGET, lambda v: v.quantile(.95)), distance_median_m=("haversine_distance_m", "median"))
    train_counts = regions(splits["train"]).groupby(["pickup", "dropoff", "hour"]).size()
    for name, frame in splits.items():
        pair[name + "_count"] = regions(frame).groupby(["pickup", "dropoff"]).size().reindex(pair.index, fill_value=0)
    support = {}
    for name in ("val", "test"):
        keys = pd.MultiIndex.from_frame(regions(splits[name]))
        counts = train_counts.reindex(keys, fill_value=0).to_numpy()
        support[name] = {"fraction_unseen_pair_hour_in_train": float(np.mean(counts == 0)),
                         "fraction_pair_hour_fewer_than_20_train_samples": float(np.mean(counts < 20))}
    return {"grid": f"{cells}x{cells}; equal lon/lat cells, id=y*{cells}+x; origin SW; diagnostic only, includes water",
            "possible_pairs": cells**4, "observed_pairs": len(pair),
            "observed_train_pair_hours": len(train_counts), "possible_pair_hours": cells**4 * 24,
            "train_pair_hour_count_distribution": distribution(train_counts.to_numpy()),
            "support_from_train": support, "pairs": pair.reset_index().to_dict(orient="records"),
            "train_pair_hour_counts": train_counts.rename("count").reset_index().to_dict(orient="records")}


def run():
    raw_path = TAXI / "raw/train.csv"
    if not raw_path.is_file():
        raise ValueError(f"Missing local dataset: {raw_path}. Place Kaggle labeled train.csv here; no download will be attempted.")
    raw_hash = sha256(raw_path)
    raw = pd.read_csv(raw_path)
    road_config = ROOT / "config/road.json"
    rules_path = ROOT / "config/taxi.json"
    road_metadata_path = ROOT / "data/road/metadata.json"
    road_meta = json.loads(road_metadata_path.read_text(encoding="utf-8"))
    bbox = json.loads(road_config.read_text(encoding="utf-8"))["bbox"]
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    if bbox != road_meta["bbox"] or sha256(road_config) != road_meta["config_sha256"]:
        raise ValueError("Phase 1 bbox/config hash mismatch")
    graph_path = ROOT / "data/road/manhattan_working.graphml"
    original_path = ROOT / "data/road/manhattan.graphml"
    for path, key in ((graph_path, "working_graph_sha256"), (original_path, "graph_sha256")):
        if sha256(path) != road_meta[key]:
            raise ValueError(f"Phase 1 graph hash mismatch: {path.name}")
    graph = ox.load_graphml(graph_path)
    graph_stats = validate_graph(graph)
    if graph_stats != road_meta["working"] or not nx.is_strongly_connected(graph):
        raise ValueError("Working graph differs from Phase 1 metadata or is not strongly connected")
    cleaned, cleaning_counts = clean(raw, rules)
    filtered = bbox_filter(cleaned, bbox)
    if filtered.empty:
        raise ValueError("No real trips remain inside the fixed bbox")
    features = make_features(filtered)
    prepared = pd.concat([filtered[["id", "pickup_datetime"]], features,
                          filtered["trip_duration"].rename(TARGET)], axis=1)
    splits = chronological_split(prepared, rules)
    coverage = graph_coverage(prepared, graph)
    regions = regional_coverage(prepared, splits, bbox, rules["grid_cells_per_axis"])
    hashes = {}
    split_metadata = {}
    for name, frame in splits.items():
        path = TAXI / f"{name}.parquet"
        frame.to_parquet(path, engine="pyarrow", index=False, compression="zstd")
        hashes[str(path.relative_to(ROOT))] = sha256(path)
        split_metadata[name] = {"rows": len(frame), "pickup_min": str(frame.pickup_datetime.min()),
                                "pickup_max": str(frame.pickup_datetime.max()),
                                "temporal_counts": temporal_counts(frame),
                                "duration_seconds": distribution(frame[TARGET]),
                                "haversine_distance_m": distribution(frame.haversine_distance_m)}
    if sha256(raw_path) != raw_hash:
        raise ValueError("Raw input changed during preprocessing; artifacts must not be used")
    ready = len(splits["train"]) >= 10000 and min(len(splits["val"]), len(splits["test"])) >= 2000
    train_months = sorted(int(v) for v in splits["train"]["pickup_month"].unique())
    temporal_support = {
        "observed_train_months": train_months,
        **{name: {"fraction_month_unseen_in_train": float((~splits[name]["pickup_month"].isin(train_months)).mean())}
           for name in ("val", "test")},
    }
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"dataset": "NYC Taxi Trip Duration 2016, Kaggle competition labeled train.csv (user-supplied; provenance not independently authenticated)",
                   "local_path": str(raw_path.relative_to(ROOT)), "url": "https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data",
                   "sha256": raw_hash, "bytes": raw_path.stat().st_size, "acquisition": "Local only; no API or dataset download"},
        "original_schema": {k: str(v) for k, v in raw.dtypes.items()},
        "original_null_counts": {k: int(v) for k, v in raw.isna().sum().items()},
        "original_pickup_range": {"min": str(pd.to_datetime(raw.pickup_datetime, errors="coerce").min()), "max": str(pd.to_datetime(raw.pickup_datetime, errors="coerce").max())},
        "timestamp_semantics": "Naive America/New_York local wall time; day_of_week Monday=0. No UTC conversion or elapsed-time derivation from timestamps.",
        "cleaning_rules": rules, "sequential_cleaning_counts": cleaning_counts,
        "rows": {"original": len(raw), "after_cleaning": len(cleaned), "both_endpoints_in_bbox": len(prepared),
                 "removed_by_bbox": len(cleaned) - len(prepared), "retention_of_original": len(prepared) / len(raw)},
        "bbox": bbox, "bbox_inclusive": True, "road_graph": {"path": str(graph_path.relative_to(ROOT)), **graph_stats},
        "features": {k: str(v) for k, v in features.dtypes.items()},
        "feature_definitions": {"haversine_distance_m": "Spherical great-circle distance, radius 6371009m; not routed distance",
                                "bearing_degrees": "Initial bearing clockwise from north [0,360); coincident points use 0"},
        "target": {"name": TARGET, "dtype": "float64", "unit": "seconds", "source_column": "trip_duration"},
        "audit_columns_not_features": ["id", "pickup_datetime"],
        "excluded_from_features": ["dropoff_datetime", "trip_duration", TARGET, "passenger_count", "vendor_id", "store_and_fwd_flag"],
        "split_method": "70/15/15 row quantiles by pickup_datetime; ties assigned together to later split; strict disjoint time ranges. No fitted preprocessing.",
        "splits": split_metadata, "temporal_counts": temporal_counts(prepared),
        "duration_seconds": distribution(prepared[TARGET]), "haversine_distance_m": distribution(prepared.haversine_distance_m),
        "trips_with_displacement_at_most_10m": int(prepared.haversine_distance_m.le(10).sum()),
        "graph_coverage": coverage, "regional_coverage": regions,
        "temporal_support_from_train": temporal_support,
        "readiness": {"phase3_sample_size_ready": ready, "criterion": "Train >=10000 and val/test each >=2000; feasibility only, not an accuracy guarantee"},
        "warnings": ["Only Jan-Jun 2016 taxi trips, not delivery vehicles or present traffic; temporal/domain shift expected.",
                     "Current OSM differs from 2016. Edge proximity does not prove legal curb access, correct carriageway, or routed connectivity of endpoints.",
                     "Bbox includes water. Sparse/unseen grid pair-hours are unsupported; no extrapolation guarantee for future shops or times.",
                     "Near-zero displacement may include GPS noise or waiting; retained under fixed rules.",
                     "Bearing is undefined for coincident points and encoded as zero; haversine ignores one-way routing.",
                     "Cleaning label/speed thresholds define the target population and can remove genuine unusual trips; not fitted to validation/test.",
                     "Validation/test statistics are descriptive only; Phase 3 must freeze test and fit/select using train/validation only."],
        "artifact_sha256": {**hashes, str(road_config.relative_to(ROOT)): sha256(road_config),
                            str(rules_path.relative_to(ROOT)): sha256(rules_path),
                            str(graph_path.relative_to(ROOT)): sha256(graph_path),
                            str(original_path.relative_to(ROOT)): sha256(original_path),
                            str(road_metadata_path.relative_to(ROOT)): sha256(road_metadata_path),
                            "ml/preprocess.py": sha256(Path(__file__)),
                            "requirements.lock.txt": sha256(ROOT / "requirements.lock.txt")},
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "osmnx": ox.__version__},
    }
    (TAXI / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "prepared", "rows": metadata["rows"],
                      "splits": {k: v["rows"] for k, v in split_metadata.items()},
                      "graph_coverage": coverage["all_endpoints"], "sample_size_ready": ready}))


if __name__ == "__main__":
    try:
        run()
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"BLOCKED: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
