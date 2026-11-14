"""Reusable whole-trip ETA predictor. No parquet, target, or routing API needed."""

import json
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.preprocess import COORDS, FEATURES, ROOT, make_features, sha256

ARTIFACTS = ROOT / "ml/artifacts"
TIMEZONE_POLICY = (
    "Features use America/New_York local wall time. Aware datetimes convert to New York; "
    "naive datetimes are interpreted in New York. Reject ambiguous/nonexistent naive DST times; "
    "use an aware datetime with explicit offset to disambiguate a repeated hour. "
    "Dates beyond the training year/months are allowed with a distribution-shift warning."
)


def local_departure(value):
    if not isinstance(value, (str, datetime, pd.Timestamp)) or (isinstance(value, str) and ":" not in value):
        raise ValueError("Departure must be a datetime or datetime string including time")
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError("Missing departure datetime")
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("America/New_York", ambiguous="raise", nonexistent="raise")
        return timestamp.tz_convert("America/New_York").tz_localize(None)
    except Exception as error:
        raise ValueError("Invalid departure or ambiguous/nonexistent New York DST time; supply an explicit timezone/offset") from error


def prepare_inputs(records, bbox):
    """Accept records with four coordinate fields and departure_datetime only."""
    rows = []
    for index, record in enumerate(records):
        try:
            coordinates = {c: float(record[c]) for c in COORDS}
            departure = local_departure(record["departure_datetime"])
        except (TypeError, KeyError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid input at batch index {index}: {error}") from error
        if not np.isfinite(list(coordinates.values())).all():
            raise ValueError(f"Non-finite coordinates at batch index {index}")
        for endpoint in ("pickup", "dropoff"):
            lat, lon = coordinates[f"{endpoint}_latitude"], coordinates[f"{endpoint}_longitude"]
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"Invalid WGS84 coordinates at batch index {index}")
            if not (bbox["west"] <= lon <= bbox["east"] and bbox["south"] <= lat <= bbox["north"]):
                raise ValueError(f"{endpoint} outside trained bbox at batch index {index}; extrapolation is rejected")
        rows.append({**coordinates, "pickup_datetime": departure})
    if not rows:
        return pd.DataFrame(columns=[*COORDS, "pickup_datetime"])
    return pd.DataFrame(rows)


def positive_predictions(values, floor_seconds):
    """Reject nonfinite outputs; explicitly floor finite predictions and count changes."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Model returned non-finite or malformed ETA predictions")
    if not np.isfinite(floor_seconds) or floor_seconds <= 0:
        raise ValueError("Prediction floor must be finite and positive")
    return np.maximum(values, floor_seconds), int(np.sum(values < floor_seconds))


class ETAPredictor:
    def __init__(self, artifacts: Path = ARTIFACTS):
        artifacts = Path(artifacts)
        self.metadata = json.loads((artifacts / "eta_metadata.json").read_text(encoding="utf-8"))
        model_path = artifacts / "eta_lightgbm.txt"
        if sha256(model_path) != self.metadata["model_sha256"]:
            raise ValueError("Model SHA256 mismatch")
        if self.metadata["feature_names"] != FEATURES:
            raise ValueError("Artifact feature schema differs from Phase 2 builder")
        self.model = lgb.Booster(model_file=str(model_path))
        if self.model.feature_name() != FEATURES:
            raise ValueError("Model feature ordering mismatch")
        self.bbox = self.metadata["bbox"]
        self.floor = self.metadata["prediction_policy"]["floor_seconds"]
        self.threads = self.metadata["inference_threads"]

    def predict_batch(self, records) -> list[float]:
        inputs = prepare_inputs(records, self.bbox)
        if inputs.empty:
            return []
        features = make_features(inputs)
        if {k: str(v) for k, v in features.dtypes.items()} != self.metadata["feature_types"]:
            raise ValueError("Inference feature dtype mismatch")
        time = inputs["pickup_datetime"]
        if (~time.dt.year.isin(self.metadata["training_years"])).any() or (~features.pickup_month.isin(self.metadata["training_months"])).any():
            warnings.warn("Departure year/month outside temporal training coverage; ETA may suffer distribution shift", UserWarning, stacklevel=2)
        raw = self.model.predict(features, num_threads=self.threads, validate_features=True)
        predictions, changed = positive_predictions(raw, self.floor)
        if changed:
            warnings.warn(f"ETA output floor {self.floor}s applied to {changed} finite model predictions", UserWarning, stacklevel=2)
        return predictions.tolist()

    def predict(self, pickup_latitude, pickup_longitude, dropoff_latitude, dropoff_longitude,
                departure_datetime) -> float:
        return self.predict_batch([dict(zip(COORDS, [pickup_latitude, pickup_longitude, dropoff_latitude, dropoff_longitude]),
                                       departure_datetime=departure_datetime)])[0]
