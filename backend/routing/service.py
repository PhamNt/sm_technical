"""Python-first routing service; LightGBM snapshots, exact identities, bounded LRU."""

import hashlib
import json
import math
from collections import OrderedDict
from threading import RLock

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from backend.routing.fastest import WEIGHT, WeightedSnapshot
from backend.routing.graph import edge_geometry, validate_graph
from backend.routing.locations import LOCATION_PATH, validate_locations
from ml.edge_speed import EdgeSpeedPredictor, TIME_FEATURES, edge_seconds, local_departure
from ml.prepare_edge_speed import departure_features
from ml.preprocess import ROOT, sha256


class LocationNotFound(ValueError):
    pass


class SnapshotError(RuntimeError):
    pass


def normalized_departure(value):
    local = local_departure(value)  # Validates type, naive DST gaps and ambiguity.
    aware = pd.Timestamp(value)
    aware = aware.tz_localize("America/New_York", ambiguous="raise", nonexistent="raise") if aware.tzinfo is None else aware.tz_convert("America/New_York")
    return local, aware


class RoutingService:
    def __init__(self, graph, features, predictor, locations, graph_sha256, feature_sha256,
                 scenario_provenance=None, max_snapshots=8):
        validate_graph(graph)
        if not isinstance(max_snapshots, int) or max_snapshots < 1:
            raise ValueError("Snapshot cache size must be a positive integer")
        required = {"u", "v", "key", "edge_id", "length_m"}
        if not required.issubset(features.columns):
            raise ValueError("Edge features require explicit u/v/key/edge_id/length_m")
        if any(not pd.api.types.is_integer_dtype(features[c]) for c in ("u", "v", "key")):
            raise ValueError("u, v, key must use integer columns")
        if features.duplicated(["u", "v", "key"]).any() or features.edge_id.duplicated().any():
            raise ValueError("Duplicate directed edge identity in features")
        identities = {(int(r.u), int(r.v), int(r.key)) for r in features.itertuples()}
        if identities != set(graph.edges(keys=True)):
            raise ValueError("Feature identities do not exactly cover graph edges")
        for row in features.itertuples():
            edge = (int(row.u), int(row.v), int(row.key))
            if row.edge_id != f"{edge[0]}:{edge[1]}:{edge[2]}":
                raise ValueError("edge_id disagrees with u/v/key")
            if not math.isclose(float(row.length_m), float(graph.edges[edge]["length"]), rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError(f"Feature length mismatch on directed edge {edge}")
        static = [c for c in predictor.names if c not in TIME_FEATURES]
        if not set(static).issubset(features.columns):
            raise ValueError("Missing predictor static features")
        self._features = features[list(dict.fromkeys(["u", "v", "key", "edge_id", *static]))].copy(deep=True)
        self._graph = graph.copy()
        self.predictor = predictor
        self.graph_sha256, self.feature_sha256 = graph_sha256, feature_sha256
        self.model_sha256 = predictor.metadata["model_sha256"]
        validate_locations(locations, self._graph)
        self._locations = {r["id"]: dict(r) for r in locations}
        self.scenario_provenance = dict(scenario_provenance or {})
        self._cache, self._lock, self._max_snapshots = OrderedDict(), RLock(), max_snapshots

    @classmethod
    def from_artifacts(cls):
        graph_path = ROOT / "data/road/manhattan_working.graphml"
        feature_path = ROOT / "data/uber_movement/phase3d/edge_features.parquet"
        predictor = EdgeSpeedPredictor()
        graph_sha, feature_sha = sha256(graph_path), sha256(feature_path)
        expected = {k.replace("\\", "/"): v for k, v in predictor.metadata["input_sha256"].items()}
        for path, digest in ((graph_path, graph_sha), (feature_path, feature_sha)):
            if expected.get(path.relative_to(ROOT).as_posix()) != digest:
                raise ValueError(f"Locked routing input hash mismatch: {path.name}")
        scenario = json.loads(LOCATION_PATH.read_text(encoding="utf-8"))
        provenance = {"graph_sha256": graph_sha, "model_sha256": predictor.metadata["model_sha256"], "feature_sha256": feature_sha}
        if scenario["provenance"] != provenance:
            raise ValueError("Scenario graph/model/feature provenance mismatch")
        records = scenario["locations"]
        if len(records) != 21 or sum(r["type"] == "depot" for r in records) != 1 or sum(r["type"] == "shop" for r in records) != 20:
            raise ValueError("Default scenario requires one depot and twenty shops")
        return cls(ox.load_graphml(graph_path), pd.read_parquet(feature_path), predictor, records, graph_sha, feature_sha, provenance)

    def list_locations(self):
        return [dict(r) for r in self._locations.values()]

    def location(self, location_id):
        if location_id not in self._locations:
            raise LocationNotFound(f"Unknown location ID: {location_id}")
        return dict(self._locations[location_id])

    @property
    def cached_snapshot_count(self):
        with self._lock:
            return len(self._cache)

    def snapshot(self, departure_datetime):
        local, aware = normalized_departure(departure_datetime)
        time_features = tuple(float(v) for v in departure_features([local]).iloc[0])
        low, high = self.predictor.metadata["temporal_training_calendar_range"]
        outside_calendar = not pd.Timestamp(low) <= local <= pd.Timestamp(high)
        # The model uses fractional hour (minutes) and weekday, not an hour-only
        # bucket. Calendar support flag is also part of equivalence.
        key = (self.graph_sha256, self.model_sha256, self.feature_sha256, time_features, outside_calendar)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            snapshot = self._build_snapshot(key, time_features, aware)
            self._cache[key] = snapshot
            if len(self._cache) > self._max_snapshots:
                self._cache.popitem(last=False)
            return snapshot

    def _build_snapshot(self, key, time_features, aware):
        try:
            predictions = self.predictor.predict_batch(self._features, aware)
            required = {"edge_id", "predicted_speed_mph", "predicted_travel_time_seconds", "ood_flags"}
            if not required.issubset(predictions.columns) or len(predictions) != len(self._features) or predictions.edge_id.duplicated().any() or set(predictions.edge_id) != set(self._features.edge_id):
                raise ValueError("Predictions must uniquely cover every directed edge ID")
            predictions = predictions.set_index("edge_id")
            weighted = nx.MultiDiGraph(crs=self._graph.graph["crs"])
            weighted.add_nodes_from((n, {"x": float(d["x"]), "y": float(d["y"])}) for n, d in self._graph.nodes(data=True))
            for u, v, k, data in self._graph.edges(keys=True, data=True):
                row = predictions.loc[f"{u}:{v}:{k}"]
                speed = float(row.predicted_speed_mph)
                seconds = float(edge_seconds([float(data["length"])], [speed])[0])
                reported = float(row.predicted_travel_time_seconds)
                if not math.isfinite(reported) or not math.isclose(seconds, reported, rel_tol=1e-10, abs_tol=1e-9):
                    raise ValueError("Predictor speed/time conversion mismatch")
                if not isinstance(row.ood_flags, (list, tuple)) or not all(isinstance(flag, str) for flag in row.ood_flags):
                    raise ValueError("Malformed predictor OOD flags")
                weighted.add_edge(u, v, key=k, length=float(data["length"]), oneway=data["oneway"],
                                  geometry=edge_geometry(self._graph, u, v, k), predicted_speed_mph=speed,
                                  predicted_edge_time_seconds=seconds, ood_flags=tuple(row.ood_flags))
            identity = hashlib.sha256(json.dumps(key).encode()).hexdigest()
            return WeightedSnapshot(weighted, identity, self.graph_sha256, self.model_sha256, self.feature_sha256, aware.isoformat(), time_features)
        except Exception as error:
            raise SnapshotError(f"Cannot build predicted snapshot; no substitute weights used: {error}") from error

    def route(self, origin_location_id, destination_location_id, departure_datetime):
        origin, destination = self.location(origin_location_id), self.location(destination_location_id)
        _, aware = normalized_departure(departure_datetime)
        snapshot = self.snapshot(aware)
        path = snapshot.route(origin["road_node_id"], destination["road_node_id"])
        selected = [{"u": u, "v": v, "key": k, "road_distance_m": snapshot.edge(u, v, k)["length"],
                     WEIGHT: snapshot.edge(u, v, k)[WEIGHT], "predicted_speed_mph": snapshot.edge(u, v, k)["predicted_speed_mph"],
                     "ood_flags": list(snapshot.edge(u, v, k)["ood_flags"])} for u, v, k in path.edges]
        return {"origin": origin, "destination": destination, "road_nodes": path.nodes,
                "directed_edge_keys": path.edges, "selected_edges": selected, "geometry": path.geometry,
                "road_distance_m": path.road_distance_m, "predicted_travel_time_seconds": path.predicted_travel_time_seconds,
                "departure_datetime": aware.isoformat(), "snapshot_id": snapshot.snapshot_id,
                "snapshot_reference_departure_datetime": snapshot.reference_departure_datetime,
                "model_sha256": snapshot.model_sha256, "graph_sha256": snapshot.graph_sha256,
                "model_version": snapshot.model_sha256, "support_warning_summary": snapshot.warning_summary(path.edges),
                "cost_basis": "Frozen departure-feature snapshot; A* h=0; not time-dependent edge-entry routing",
                "limitations": ["Optimal only for predicted snapshot costs, not guaranteed fastest in reality", "Uber 2019 does not establish current traffic accuracy"]}

    def pairwise(self, location_ids, departure_datetime):
        locations = [self.location(i) for i in location_ids]
        snapshot = self.snapshot(departure_datetime)
        times, distances = [], []
        for origin in locations:
            row_t, row_d = [], []
            for destination in locations:
                path = snapshot.route(origin["road_node_id"], destination["road_node_id"])
                row_t.append(path.predicted_travel_time_seconds)
                row_d.append(path.road_distance_m)
            times.append(row_t)
            distances.append(row_d)
        return {"location_ids": list(location_ids), "snapshot_id": snapshot.snapshot_id,
                "predicted_travel_time_seconds": times, "road_distance_m": distances}
