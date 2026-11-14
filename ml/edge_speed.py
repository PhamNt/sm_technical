"""Single shared edge-speed model: reusable features, OOD diagnostics and inference."""

import json
import warnings
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.eta import TIMEZONE_POLICY, local_departure
from ml.prepare_edge_speed import departure_features
from ml.preprocess import ROOT, sha256

ARTIFACTS = ROOT / "ml/artifacts"
MPH_TO_MPS = 0.44704
TIME_FEATURES = list(departure_features([pd.Timestamp("2019-03-04")]).columns)


def feature_frame(edges, local_times, names):
    """Shared by training/inference; all audit columns and labels are excluded."""
    static = [name for name in names if name not in TIME_FEATURES]
    missing = set(static) - set(edges.columns)
    if missing:
        raise ValueError(f"Missing edge features: {sorted(missing)}")
    if len(edges) != len(local_times):
        raise ValueError("One departure datetime per edge is required")
    frame = pd.concat([edges[static].reset_index(drop=True).astype("float64"), departure_features(local_times)], axis=1)[names]
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Edge features must be finite; NaN/Infinity are rejected")
    if not frame.length_m.gt(0).all():
        raise ValueError("Edge length must be positive")
    for name in ("start_latitude", "end_latitude"):
        if not frame[name].between(-90, 90).all():
            raise ValueError("Invalid WGS84 latitude")
    for name in ("start_longitude", "end_longitude"):
        if not frame[name].between(-180, 180).all():
            raise ValueError("Invalid WGS84 longitude")
    classes = [c for c in names if c.startswith("road_class_")]
    if not frame[classes].isin([0., 1.]).all().all() or not frame[classes].sum(axis=1).ge(1).all():
        raise ValueError("Road classes must use the fixed nonempty multi-hot schema")
    extra = [c for c in edges if c.startswith("road_class_") and c not in classes]
    if extra and edges[extra].fillna(0).ne(0).any().any():
        raise ValueError("Unknown road class outside the fixed feature schema")
    return frame


def constrained_speed(values, floor_mph):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Model returned nonfinite or malformed speed predictions")
    if not np.isfinite(floor_mph) or floor_mph <= 0:
        raise ValueError("Positive speed floor must be finite and >0")
    return np.maximum(values, floor_mph), int(np.sum(values < floor_mph))


def edge_seconds(lengths, speeds_mph):
    lengths, speeds_mph = np.asarray(lengths, dtype=float), np.asarray(speeds_mph, dtype=float)
    if lengths.shape != speeds_mph.shape or not np.isfinite(lengths).all() or not np.isfinite(speeds_mph).all() or np.any(lengths <= 0) or np.any(speeds_mph <= 0):
        raise ValueError("Conversion needs equally shaped finite positive lengths and speeds")
    seconds = lengths / (speeds_mph * MPH_TO_MPS)
    if not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("Nonfinite/nonpositive edge seconds")
    return seconds


def support_profile(train_edges, static_names, config, bbox):
    classes = [c for c in static_names if c.startswith("road_class_")]
    bounds = {c: [float(train_edges[c].min()), float(train_edges[c].max())] for c in static_names}
    class_support = {}
    for c in classes:
        selected = train_edges.loc[train_edges[c].eq(1)]
        class_support[c] = {"edges": len(selected), "groups": selected.physical_group.nunique(),
                            "seen": bool(len(selected)),
                            "sufficient": len(selected) >= config["support_min_edges_per_class_or_cell"] and selected.physical_group.nunique() >= config["support_min_groups_per_class_or_cell"]}
    cells = {}
    for cell in range(16):
        selected = train_edges.loc[spatial_cells(train_edges, bbox).eq(cell)]
        cells[str(cell)] = {"edges": len(selected), "groups": selected.physical_group.nunique(),
                           "sufficient": len(selected) >= config["support_min_edges_per_class_or_cell"] and selected.physical_group.nunique() >= config["support_min_groups_per_class_or_cell"]}
    return {"bounds": bounds, "classes": class_support, "cells": cells, "training_edges": len(train_edges),
            "definition": "TRAIN static-feature marginal min/max ranges plus class/cell availability; diagnostics are not calibrated uncertainty or proof of joint support."}


def spatial_cells(edges, bbox):
    lon = (edges.start_longitude + edges.end_longitude) / 2
    lat = (edges.start_latitude + edges.end_latitude) / 2
    x = np.floor((lon - bbox["west"]) / (bbox["east"] - bbox["west"]) * 4).clip(0, 3).astype(int)
    y = np.floor((lat - bbox["south"]) / (bbox["north"] - bbox["south"]) * 4).clip(0, 3).astype(int)
    return y * 4 + x


def support_flags(edges, profile, bbox):
    frame = edges.reset_index(drop=True)
    flags = [[] for _ in range(len(frame))]
    def mark(mask, name):
        for i in np.flatnonzero(np.asarray(mask)):
            flags[int(i)].append(name)
    outside = np.zeros(len(frame), dtype=bool)
    for name, (low, high) in profile["bounds"].items():
        outside |= ~frame[name].between(low, high).to_numpy()
    mark(outside, "outside_train_feature_range")
    unseen, sparse = np.zeros(len(frame), dtype=bool), np.zeros(len(frame), dtype=bool)
    for name, support in profile["classes"].items():
        if not support["seen"]:
            unseen |= frame[name].eq(1).to_numpy()
        if not support["sufficient"]:
            sparse |= frame[name].eq(1).to_numpy()
    mark(unseen, "unseen_train_road_class")
    mark(sparse, "insufficient_train_road_class_support")
    cells = spatial_cells(frame, bbox)
    mark(cells.map(lambda c: not profile["cells"][str(c)]["sufficient"]), "insufficient_train_location_support")
    mark(~frame.start_latitude.between(bbox["south"], bbox["north"]) | ~frame.end_latitude.between(bbox["south"], bbox["north"]) |
         ~frame.start_longitude.between(bbox["west"], bbox["east"]) | ~frame.end_longitude.between(bbox["west"], bbox["east"]), "outside_study_bbox")
    return flags


class EdgeSpeedPredictor:
    def __init__(self, artifacts: Path = ARTIFACTS):
        artifacts = Path(artifacts)
        self.metadata = json.loads((artifacts / "edge_speed_metadata.json").read_text(encoding="utf-8"))
        model_path = artifacts / "edge_speed_lightgbm.txt"
        if sha256(model_path) != self.metadata["model_sha256"]:
            raise ValueError("Edge-speed model SHA256 mismatch")
        self.model = lgb.Booster(model_file=str(model_path))
        self.names = self.metadata["feature_names"]
        if self.model.feature_name() != self.names:
            raise ValueError("Model feature order differs from metadata")
        self.floor = self.metadata["protocols"]["temporal"]["floor_mph"]
        self.profile = self.metadata["protocols"]["temporal"]["train_support"]
        self.bbox = self.metadata["bbox"]
        self.threads = self.metadata["inference_threads"]

    def predict_batch_timed(self, edges, departure_datetime):
        start = perf_counter()
        edges = pd.DataFrame(edges).reset_index(drop=True)
        if edges.empty:
            return pd.DataFrame(columns=["predicted_speed_mph", "predicted_travel_time_seconds", "ood_flags"]), {"feature_seconds": 0., "prediction_seconds": 0., "conversion_seconds": 0., "total_seconds": perf_counter() - start, "floor_applied_count": 0}
        if isinstance(departure_datetime, (list, tuple, pd.Series, pd.DatetimeIndex, np.ndarray)):
            times = [local_departure(t) for t in departure_datetime]
        else:
            times = [local_departure(departure_datetime)] * len(edges)
        features = feature_frame(edges, times, self.names)
        flags = support_flags(features, self.profile, self.bbox)
        low, high = self.metadata["temporal_training_calendar_range"]
        for i, time in enumerate(times):
            if not pd.Timestamp(low) <= time <= pd.Timestamp(high):
                flags[i].append("outside_training_calendar_range")
        prepared = perf_counter()
        raw = self.model.predict(features, num_threads=self.threads, validate_features=True)
        predicted_at = perf_counter()
        speeds, changed = constrained_speed(raw, self.floor)
        if len(speeds) != len(edges):
            raise ValueError("Model output length mismatch")
        seconds = edge_seconds(features.length_m.to_numpy(), speeds)
        result = pd.DataFrame({"predicted_speed_mph": speeds, "predicted_travel_time_seconds": seconds, "ood_flags": flags})
        if "edge_id" in edges:
            result.insert(0, "edge_id", edges.edge_id.to_numpy())
        if changed:
            warnings.warn(f"Global TRAIN speed floor {self.floor:.6g} mph applied to {changed} model predictions; no road-class fallback", UserWarning, stacklevel=2)
        end = perf_counter()
        return result, {"feature_seconds": prepared - start, "prediction_seconds": predicted_at - prepared,
                        "conversion_seconds": end - predicted_at, "total_seconds": end - start, "floor_applied_count": changed}

    def predict_batch(self, edges, departure_datetime):
        return self.predict_batch_timed(edges, departure_datetime)[0]

    def predict(self, edge_features, departure_datetime):
        return self.predict_batch([edge_features], departure_datetime).iloc[0].to_dict()
