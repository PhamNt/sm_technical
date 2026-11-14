"""Read-only, original-commit probability. Never reads actual pickup/outcome fields."""
import json
import math
import numbers
import threading

import joblib
import pandas as pd

from ml.preprocess import ROOT, sha256

FEATURES = ("predicted_slack_seconds", "stop_position", "trip_stop_count",
            "trip_predicted_travel_seconds", "trip_predicted_waiting_seconds", "task_quantity", "trip_total_parcels")
MODEL_DIRECTORY = ROOT / "data/late_risk/dashboard_model"
WARNINGS = ["Synthetic Traffic V2; not observed real-world traffic",
            "Historical development validation only; no fresh-seed confirmation",
            "Original at-commit forecast, not updated at playhead; no optimizer effect",
            "TRAIN marginal ranges are support checks, not proof of calibrated joint support"]


def aware(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("Explicit timezone required")
    return stamp.tz_convert("UTC").to_pydatetime()


class LateRiskScorer:
    """Fixed internal artifact only; once loaded, no request-controlled pickle path."""
    def __init__(self):
        directory = MODEL_DIRECTORY
        verification = json.loads((directory / "verification.json").read_text(encoding="utf-8"))
        if verification["status"] != "PASS":
            raise ValueError("Unverified risk model")
        for name in ("model_bundle.joblib", "feature_schema.json"):
            if sha256(directory/name) != verification["output_sha256"][name]:
                raise ValueError("Risk artifact hash mismatch")
        schema = json.loads((directory/"feature_schema.json").read_text(encoding="utf-8"))
        if schema["feature_order"] != list(FEATURES):
            raise ValueError("Risk feature schema mismatch")
        bundle = joblib.load(directory/"model_bundle.joblib")
        if bundle["feature_order"] != list(FEATURES) or bundle["selected_model"] != "catboost":
            raise ValueError("Unsupported selected risk model")
        self.model = bundle["models"]["catboost"]["estimator"]
        if list(self.model.feature_names_) != list(FEATURES) or bundle["train_feature_ranges"] != schema["train_ranges"]:
            raise ValueError("Model/schema feature order or ranges mismatch")
        self.ranges = schema["train_ranges"]
        self.version = "catboost:" + verification["output_sha256"]["model_bundle.joblib"]
        self.provenance = {"model_sha256": verification["output_sha256"]["model_bundle.joblib"],
                           "feature_schema_sha256": verification["output_sha256"]["feature_schema.json"],
                           "scope": "selected_committed_trip_early_warning_at_submission",
                           "feature_time_basis": "original decision snapshot; seconds and parcel counts"}

    def score(self, features):
        if set(features) != set(FEATURES):
            return None, "missing_or_extra_features"
        if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)) for v in features.values()):
            return None, "features_must_be_finite_numeric_values"
        counts = ("stop_position", "trip_stop_count", "task_quantity", "trip_total_parcels")
        if any(features[k] < 1 or int(features[k]) != features[k] for k in counts):
            return None, "invalid_integer_counts"
        if features["stop_position"] > features["trip_stop_count"] or features["trip_stop_count"] > features["trip_total_parcels"] or features["task_quantity"] > features["trip_total_parcels"]:
            return None, "inconsistent_counts"
        if features["trip_predicted_travel_seconds"] < 0 or features["trip_predicted_waiting_seconds"] < 0:
            return None, "negative_forecast_duration"
        outside = [k for k, (low, high) in self.ranges.items() if not low <= features[k] <= high]
        if outside:
            return None, "outside_train_range:" + ",".join(outside)
        x = pd.DataFrame([[features[k] for k in FEATURES]], columns=list(FEATURES))
        probability = float(self.model.predict_proba(x, thread_count=1)[0, 1])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            return None, "invalid_model_probability"
        return probability, None


class LazyRiskScorer:
    """Loaded once per DashboardService; failures affect only the risk endpoint."""
    def __init__(self):
        self._scorer = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if self._scorer is None:
                self._scorer = LateRiskScorer()
            return self._scorer


def committed_rows(scenario, run, scorer):
    """Scenario definitions + original decisions + departure evidence only.

    Future scenario definitions never appear in output or in any model input.
    No simulation state, actual arrival/pickup, outcome, traffic or routing calls.
    """
    tasks = {t["task_id"]: t for t in scenario["tasks"]}
    capacities = {s["shipper_id"]: s["capacity"] for s in scenario["shippers"]}
    # First departure proves a submitted trip actually starts at its commit.
    departures = {}
    for event in run.get("simulation", {}).get("events", []):
        if event["event"] == "SHIPPER_DEPARTED":
            departures.setdefault(event["trip_id"], (event["time"], event["shipper_id"]))
    rows, seen = [], set()
    for decision in run["decisions"]:
        try:
            now = aware(decision["now"])
        except (KeyError, ValueError, TypeError):
            raise ValueError("Invalid risk decision cutoff") from None
        flat = [tid for stop in decision.get("stops", []) for tid in stop.get("task_ids", [])]
        valid_shape = len(flat) == len(set(flat)) and set(flat) == set(decision["task_ids"])
        quantities = [tasks[t].get("quantity") for t in flat if t in tasks]
        valid_quantities = len(quantities) == len(flat) and all(isinstance(q, int) and not isinstance(q, bool) and q > 0 for q in quantities)
        total = sum(quantities) if valid_quantities else None
        start = departures.get(decision.get("trip_id"))
        due_now = start is not None and aware(start[0]) == now and start[1] == decision.get("shipper_id")
        for tid in decision["task_ids"]:
            if tid in seen:
                raise ValueError("Duplicate risk task assignment")
            seen.add(tid)
            task = tasks.get(tid)
            if task is None or aware(task["release_time"]) > now:
                raise ValueError("Risk assignment references unknown/unreleased task")
            try:
                deadline = aware(task["deadline"])
            except (KeyError, TypeError, ValueError):
                deadline = None
            row = {"task_id": tid, "trip_id": decision.get("trip_id"), "shipper_id": decision.get("shipper_id"),
                   "scored_at": now, "predicted_pickup_completion": None, "deadline": deadline,
                   "slack_seconds": None, "late_probability": None, "status": "unsupported", "reason": None,
                   "model_version": scorer.version, "source": "verified_original_committed_decision"}
            try:
                predicted = aware(decision["predicted_pickup_completions"][tid])
                row.update(predicted_pickup_completion=predicted,
                           slack_seconds=(deadline-predicted).total_seconds() if deadline is not None else None)
            except (KeyError, TypeError, ValueError):
                row["reason"] = "missing_original_predicted_pickup"
            if deadline is None:
                row["reason"] = "missing_original_deadline"
            elif now >= deadline:
                row.update(status="overdue_at_commit", reason="deadline_reached_at_original_commit; no_ml_probability")
            elif row["reason"]:
                pass
            elif not due_now or run.get("objective_contract") != "released-fleet-v1":
                row["reason"] = "unsupported_future_trip_or_unverified_commit_contract"
            elif not valid_shape or not valid_quantities or total != decision.get("quantity") or total > capacities.get(decision.get("shipper_id"), 0):
                row["reason"] = "inconsistent_committed_trip"
            elif any(tasks[t]["shop_id"] != stop["location_id"] for stop in decision["stops"] for t in stop["task_ids"]):
                row["reason"] = "task_stop_mismatch"
            elif predicted <= now or predicted > aware(scenario["horizon"]):
                row["reason"] = "invalid_original_forecast_time"
            else:
                try:
                    features = committed_features(decision, task, total, row["slack_seconds"])
                    probability, reason = scorer.score(features)
                    row.update(late_probability=probability, reason=reason, status="scored" if probability is not None else "unsupported")
                except (KeyError, TypeError, ValueError):
                    row["reason"] = "missing_or_invalid_original_features"
            rows.append(row)
    return rows


def committed_features(decision, task, total, slack):
    tid = task["task_id"]
    position = next(i for i, stop in enumerate(decision["stops"], 1) if tid in stop["task_ids"])
    return {"predicted_slack_seconds": slack, "stop_position": position, "trip_stop_count": len(decision["stops"]),
            "trip_predicted_travel_seconds": decision["predicted_travel_seconds"],
            "trip_predicted_waiting_seconds": decision["predicted_waiting_seconds"],
            "task_quantity": task["quantity"], "trip_total_parcels": total}
