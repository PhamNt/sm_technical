"""Fixed small validation search, followed by one final test evaluation."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn

from ml.eta import ARTIFACTS, ETAPredictor, TIMEZONE_POLICY, positive_predictions
from ml.preprocess import COORDS, FEATURES, ROOT, TARGET, TAXI, make_features, sha256


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if not len(actual):
        return {"count": 0}
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all() or np.any(actual <= 0) or np.any(predicted <= 0):
        raise ValueError("Metrics require equally shaped finite positive labels and predictions")
    error = predicted - actual
    absolute = np.abs(error)
    return {"count": len(actual), "mae_s": float(absolute.mean()), "rmse_s": float(np.sqrt(np.mean(error**2))),
            "wape_percent": float(100 * absolute.sum() / actual.sum()),
            "median_ae_s": float(np.median(absolute)), "p90_ae_s": float(np.quantile(absolute, .9)),
            "bias_s": float(error.mean())}


def fit_baseline(train, config):
    distance, target = train.haversine_distance_m.to_numpy(), train[TARGET].to_numpy()
    speed = np.divide(distance, target, out=np.zeros_like(distance), where=target > 0)
    valid = (distance > config["baseline_min_distance_m_exclusive"]) & np.isfinite(speed) & (speed > 0) & (speed * 3.6 <= config["baseline_max_speed_kmh"])
    if not valid.any():
        raise ValueError("No valid TRAIN speeds for baseline")
    return {"speed_m_per_s": float(np.median(speed[valid])), "fit_rows": int(valid.sum()),
            "definition": "Median TRAIN haversine_distance_m / trip_duration_seconds, distance >10m, 0<speed<=150km/h; ETA=max(1s,distance/speed). Whole-trip straight-line baseline, not road-network time.",
            "floor_seconds": config["prediction_floor_seconds"]}


def baseline_predict(frame, baseline):
    return positive_predictions(frame.haversine_distance_m.to_numpy() / baseline["speed_m_per_s"], baseline["floor_seconds"])


def select_model(train, val, config):
    """This function has no test argument or dataset/file access."""
    if not 1 <= len(config["candidates"]) <= 5:
        raise ValueError("Expected 1 to 5 predefined configurations")
    best, best_mae, trials = None, float("inf"), []
    for index, candidate in enumerate(config["candidates"]):
        params = {**config["base_parameters"], **candidate, "random_state": config["seed"], "n_jobs": config["n_jobs"]}
        model = lgb.LGBMRegressor(**params)
        model.fit(train[FEATURES], train[TARGET], eval_set=[(val[FEATURES], val[TARGET])], eval_metric="mae",
                  callbacks=[lgb.early_stopping(config["early_stopping_rounds"], first_metric_only=True, verbose=False)])
        raw = model.predict(val[FEATURES], num_iteration=model.best_iteration_)
        predicted, changed = positive_predictions(raw, config["prediction_floor_seconds"])
        score = metrics(val[TARGET], predicted)
        trials.append({"candidate_index": index, "parameters": params, "best_iteration": model.best_iteration_,
                       "validation": score, "floor_applied_count": changed})
        if score["mae_s"] < best_mae:
            best, best_mae = model, score["mae_s"]
    return best, trials


def validate_frame(frame, name, source_meta, audit_only=False):
    expected = source_meta["splits"][name]
    if len(frame) != expected["rows"] or frame.id.isna().any() or not frame.id.is_unique:
        raise ValueError(f"Invalid rows/IDs in {name}")
    times = frame.pickup_datetime
    if times.isna().any() or not times.is_monotonic_increasing or str(times.min()) != expected["pickup_min"] or str(times.max()) != expected["pickup_max"]:
        raise ValueError(f"Invalid chronological boundaries in {name}")
    if audit_only:
        return
    if frame.columns.tolist() != ["id", "pickup_datetime", *FEATURES, TARGET]:
        raise ValueError(f"Unexpected column order/schema in {name}")
    if {k: str(frame[k].dtype) for k in FEATURES} != source_meta["features"]:
        raise ValueError(f"Feature types mismatch in {name}")
    if not np.isfinite(frame[[*FEATURES, TARGET]].to_numpy()).all() or not frame[TARGET].gt(0).all():
        raise ValueError(f"Invalid feature/target values in {name}")
    pd.testing.assert_frame_equal(frame[FEATURES], make_features(frame))


def audit_sources():
    source_path = TAXI / "metadata.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if list(source["features"]) != FEATURES or source["target"]["name"] != TARGET:
        raise ValueError("Phase 2 feature/target schema mismatch")
    hashes = {"data/taxi/metadata.json": sha256(source_path)}
    for path, expected in source["artifact_sha256"].items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Phase 2 artifact hash mismatch: {path}")
        hashes[path] = expected
    raw_source = source["source"]
    if sha256(ROOT / raw_source["local_path"]) != raw_source["sha256"]:
        raise ValueError("Raw CSV hash differs from Phase 2")
    hashes[raw_source["local_path"]] = raw_source["sha256"]
    frames = {name: pd.read_parquet(TAXI / f"{name}.parquet") for name in ("train", "val")}
    for name, frame in frames.items():
        validate_frame(frame, name, source)
    # TEST audit before selection reads only IDs/time and Arrow schema, never labels/features.
    test_path = TAXI / "test.parquet"
    schema = pq.read_schema(test_path)
    train_schema = pq.read_schema(TAXI / "train.parquet")
    if not schema.equals(train_schema, check_metadata=False):
        raise ValueError("TEST Arrow schema differs from TRAIN")
    test_audit = pd.read_parquet(test_path, columns=["id", "pickup_datetime"])
    validate_frame(test_audit, "test", source, audit_only=True)
    all_ids = pd.concat([frames["train"].id, frames["val"].id, test_audit.id])
    if not all_ids.is_unique:
        raise ValueError("Split IDs overlap")
    if not (frames["train"].pickup_datetime.max() < frames["val"].pickup_datetime.min() and frames["val"].pickup_datetime.max() < test_audit.pickup_datetime.min()):
        raise ValueError("Split timestamps overlap")
    return frames["train"], frames["val"], source, hashes


def grouped_errors(test, predictions, config):
    distance = test.haversine_distance_m.to_numpy()
    peak = test.pickup_day_of_week.isin(config["peak_weekdays_monday_0"]) & test.pickup_hour.isin(config["peak_hours"])
    masks = {"distance_le_10m": distance <= 10, "distance_gt10_le500m": (distance > 10) & (distance <= 500),
             "distance_gt500_le1500m": (distance > 500) & (distance <= 1500), "distance_gt1500m": distance > 1500,
             "peak": peak.to_numpy(), "non_peak": (~peak).to_numpy(),
             **{f"hour_{hour:02}": test.pickup_hour.to_numpy() == hour for hour in range(24)}}
    return {group: {name: metrics(test[TARGET].to_numpy()[mask], predicted[mask]) for name, predicted in predictions.items()}
            for group, mask in masks.items()}


def benchmark(predictor, train):
    """End-to-end validation, timezone, features and prediction; model already loaded."""
    inputs = train.rename(columns={"pickup_datetime": "departure_datetime"})[[*COORDS, "departure_datetime"]]
    results = {}
    for size in (100, 1000, 10000):
        records = inputs.iloc[:size].to_dict(orient="records")
        predictor.predict_batch(records)  # untimed warmup, no test labels or metrics
        elapsed = []
        for _ in range(3):
            start = perf_counter()
            output = predictor.predict_batch(records)
            elapsed.append(perf_counter() - start)
            if len(output) != size:
                raise ValueError("Benchmark size mismatch")
        results[str(size)] = {"seconds_each_run": elapsed, "median_seconds": float(np.median(elapsed)),
                              "rows": size, "repeats": 3, "warmup_runs": 1}
    return results


def run():
    if (ARTIFACTS / "eta_metrics.json").exists():
        raise ValueError("Final TEST metrics already exist. Refusing automatic retraining/test reevaluation; preserve the frozen evaluation.")
    config_path = ROOT / "config/eta.json"
    config = json.loads(config_path.read_text())
    train, val, source, hashes = audit_sources()
    print("Verified Phase 2 hashes, schemas, IDs and chronological boundaries. Selecting on TRAIN/VAL only.", flush=True)
    baseline = fit_baseline(train, config)
    model, trials = select_model(train, val, config)
    chosen = min(trials, key=lambda trial: trial["validation"]["mae_s"])
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS / "eta_lightgbm.txt"
    model.booster_.save_model(str(model_path), num_iteration=model.best_iteration_)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "training_source_sha256": hashes,
        "feature_names": FEATURES, "feature_types": source["features"], "target": source["target"],
        "bbox": source["bbox"], "temporal_splits": {name: {k: v[k] for k in ("rows", "pickup_min", "pickup_max")} for name, v in source["splits"].items()},
        "training_years": sorted(int(v) for v in train.pickup_datetime.dt.year.unique()),
        "training_months": sorted(int(v) for v in train.pickup_month.unique()),
        "selection": {"criterion": "VALIDATION MAE in seconds; first candidate wins ties", "test_used": False,
                      "configuration": config, "trials": trials, "chosen": chosen, "refit_on_train_plus_val": False},
        "best_iteration": model.best_iteration_, "model_sha256": sha256(model_path), "baseline": baseline,
        "prediction_policy": {"floor_seconds": config["prediction_floor_seconds"], "nonfinite": "raise ValueError; no fallback",
                              "finite_below_floor": "Explicit floor applied during all evaluations and inference; changed counts reported"},
        "inference_timezone_policy": TIMEZONE_POLICY, "out_of_bbox_policy": "Reject either endpoint outside fixed bbox with ValueError",
        "inference_threads": config["n_jobs"],
        "versions": {"python": sys.version.split()[0], "lightgbm": lgb.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "code_sha256": {name: sha256(ROOT / name) for name in ("ml/train_eta.py", "ml/eta.py", "config/eta.json", "requirements-eta.txt")},
        "limitations": ["Predicts observed taxi whole-trip seconds, not per-OSM-edge times or simulator actual travel time.",
                        "Taxi 2016 differs from collection vehicles and current conditions. All TEST trips are June; TRAIN ends in May.",
                        "Very short/stationary trips may reflect waiting or GPS noise. No test group removed.",
                        "Sparse grid pair-hours and future dates are out of temporal/domain support; positive output is not an accuracy guarantee.",
                        "Phase 5 must define simulation actual travel time independently; this TEST cannot become a second independent simulator benchmark."],
        "status": "selection_frozen_before_test",
    }
    metadata_path = ARTIFACTS / "eta_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Selection frozen: candidate {chosen['candidate_index']}, iteration {model.best_iteration_}. Evaluating final TEST once per method.", flush=True)
    test = pd.read_parquet(TAXI / "test.parquet")
    validate_frame(test, "test", source)
    all_metrics = {"definition": "WAPE=100*sum(abs(pred-actual))/sum(actual); bias=mean(pred-actual)",
                   "peak_definition": {"weekdays_monday_0": config["peak_weekdays_monday_0"], "hours": config["peak_hours"]},
                   "test_evaluation_passes_per_method": {"lightgbm": 1, "baseline": 1}, "splits": {}, "floor_applied_counts": {}}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        raw = model.predict(frame[FEATURES], num_iteration=model.best_iteration_)
        predicted, count = positive_predictions(raw, config["prediction_floor_seconds"])
        base_predicted, base_count = baseline_predict(frame, baseline)
        all_metrics["splits"][name] = {"lightgbm": metrics(frame[TARGET], predicted), "baseline": metrics(frame[TARGET], base_predicted)}
        all_metrics["floor_applied_counts"][name] = {"lightgbm": count, "baseline": base_count}
        if name == "test":
            all_metrics["test_groups"] = grouped_errors(test, {"lightgbm": predicted, "baseline": base_predicted}, config)
    metrics_path = ARTIFACTS / "eta_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2, allow_nan=False), encoding="utf-8")
    metadata.update(status="final_test_evaluated", metrics=all_metrics["splits"], metrics_sha256=sha256(metrics_path))
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    predictor = ETAPredictor()
    metadata["batch_inference_benchmark"] = benchmark(predictor, train)
    first = train.iloc[0]
    record = {c: float(first[c]) for c in COORDS}
    record["departure_datetime"] = str(first.pickup_datetime)
    metadata["inference_example"] = {"input": record, "predicted_eta_seconds": predictor.predict_batch([record])[0]}
    # Recheck every source, including raw and both road artifacts; never modify them.
    if any(sha256(ROOT / path) != expected for path, expected in hashes.items()):
        raise ValueError("Source changed during training")
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "candidate": chosen["candidate_index"],
                      "best_iteration": model.best_iteration_, "metrics": all_metrics["splits"],
                      "benchmark": metadata["batch_inference_benchmark"]}))


if __name__ == "__main__":
    try:
        run()
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"BLOCKED: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
