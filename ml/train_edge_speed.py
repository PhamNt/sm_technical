"""Freeze both validation selections before evaluating either final TEST once."""

import hashlib
import json
import platform
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.edge_speed import (ARTIFACTS, MPH_TO_MPS, TIME_FEATURES, TIMEZONE_POLICY, EdgeSpeedPredictor,
                           constrained_speed, edge_seconds, feature_frame, support_flags, support_profile)
from ml.prepare_edge_speed import OUT
from ml.preprocess import ROOT, sha256


def verify_inputs():
    meta_path = OUT / "metadata.json"
    meta = json.loads(meta_path.read_text())
    hashes = {str(meta_path.relative_to(ROOT)): sha256(meta_path)}
    for path, digest in {**meta["immutable_input_hashes"], **meta["source_sha256"]}.items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Input SHA256 mismatch: {path}")
        hashes[path] = digest
    for name, digest in meta["output_sha256"].items():
        path = OUT / name
        if sha256(path) != digest:
            raise ValueError(f"Phase 3D output SHA256 mismatch: {name}")
        hashes[str(path.relative_to(ROOT))] = digest
    history_path = OUT / "history/manifest.json"
    if sha256(history_path) != meta["history_manifest_sha256"]:
        raise ValueError("Historical evidence manifest mismatch")
    hashes[str(history_path.relative_to(ROOT))] = meta["history_manifest_sha256"]
    for name, digest in json.loads(history_path.read_text())["files_sha256"].items():
        if sha256(history_path.parent / name) != digest:
            raise ValueError(f"Historical evidence changed: {name}")
    edges = pd.read_parquet(OUT / "edge_features.parquet")
    mapping = pd.read_parquet(OUT / "mapping.parquet")
    obs = pd.read_parquet(OUT / "observations.parquet")
    names = list(meta["features"])
    if len(names) != 33 or len(edges) != meta["directed_edges"] or len(obs) != meta["observations"]:
        raise ValueError("Input counts/schema do not match metadata")
    approved = mapping.loc[mapping.approved]
    if not approved.edge_id.is_unique or not approved.uber_row.is_unique:
        raise ValueError("Ambiguous approved mapping")
    check = obs.merge(approved[["edge_id", "uber_row"]], on=["edge_id", "uber_row"], how="left", indicator=True)
    if not check["_merge"].eq("both").all() or obs.duplicated(["uber_row", "column"]).any():
        raise ValueError("Observations without unique approved mappings")
    if not obs.label_source.eq("observed_uber_hourly_mean").all() or not obs.observed_speed_mps.gt(0).all() or not np.isfinite(obs.observed_speed_mps).all():
        raise ValueError("Only genuine finite positive observed speeds can be labels")
    if obs.groupby("physical_group").edge_holdout_split.nunique().max() != 1:
        raise ValueError("Physical group leakage in edge-holdout")
    if obs.groupby("uber_row").edge_holdout_split.nunique().max() != 1:
        raise ValueError("Uber segment leakage")
    for column in ("temporal_split", "edge_holdout_split"):
        if set(obs[column]) != {"train", "val", "test"}:
            raise ValueError("Expected three nonempty partitions")
        for split in ("train", "val", "test"):
            if int(obs[column].eq(split).sum()) != meta["splits"][column][split]["observations"]:
                raise ValueError("Split count mismatch")
    parts = {s: obs.loc[obs.temporal_split == s] for s in ("train", "val", "test")}
    if not (parts["train"].departure_local.max() < parts["val"].departure_local.min() and parts["val"].departure_local.max() < parts["test"].departure_local.min()):
        raise ValueError("Chronological split leakage")
    full = obs.merge(edges[["edge_id", *[c for c in names if c not in TIME_FEATURES]]], on="edge_id", validate="many_to_one", how="left")
    x = feature_frame(full, full.departure_local, names)
    if {k: str(v) for k, v in x.dtypes.items()} != meta["features"]:
        raise ValueError("Feature dtype mismatch")
    full["observed_speed_mph"] = full.observed_speed_mps / MPH_TO_MPS
    return edges, full, x, meta, hashes


def select_speed_model(x_train, y_train, x_val, y_val, config):
    """Pure TRAIN/VAL selection; no file access or TEST parameter."""
    if not 1 <= len(config["candidates"]) <= 5:
        raise ValueError("Use at most five predefined configurations")
    floor = float(np.min(y_train))
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("TRAIN speeds must be finite and positive")
    def valid_mae(actual, raw):
        pred, _ = constrained_speed(raw, floor)
        return "mae_speed_mph", float(np.mean(np.abs(pred - actual))), False
    best, best_index, score, trials = None, None, float("inf"), []
    for index, candidate in enumerate(config["candidates"]):
        parameters = {**config["base_parameters"], **candidate, "random_state": config["seed"], "n_jobs": config["n_jobs"]}
        model = lgb.LGBMRegressor(**parameters)
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric=valid_mae,
                  callbacks=[lgb.early_stopping(config["early_stopping_rounds"], first_metric_only=True, verbose=False)])
        pred, changed = constrained_speed(model.predict(x_val, num_iteration=model.best_iteration_), floor)
        mae = float(np.mean(np.abs(pred - y_val)))
        trials.append({"candidate": index, "parameters": parameters, "best_iteration": model.best_iteration_,
                       "validation_mae_speed_mph": mae, "validation_floor_applied_count": changed})
        if mae < score:
            best, best_index, score = model, index, mae
    return best, {"chosen": trials[best_index], "trials": trials, "floor_mph": floor,
                  "baseline_mph": float(np.median(y_train)), "test_used_for_selection": False}


def regression_metrics(actual, pred):
    error = np.asarray(pred) - np.asarray(actual)
    ae = np.abs(error)
    return {"mae": float(ae.mean()), "rmse": float(np.sqrt(np.mean(error**2))), "bias": float(error.mean()),
            "median_ae": float(np.median(ae)), "p90_ae": float(np.quantile(ae, .9))}


def evaluate_values(frame, speeds):
    if not len(frame):
        return {"count": 0, "edges": 0, "physical_groups": 0, "speed_mph": None, "derived_time_seconds": None}
    observed = frame.observed_speed_mph.to_numpy()
    lengths = frame.length_m.to_numpy()
    metrics = {"count": len(frame), "edges": frame.edge_id.nunique(), "physical_groups": frame.physical_group.nunique(),
               "speed_mph": regression_metrics(observed, speeds),
               "derived_time_seconds": regression_metrics(edge_seconds(lengths, observed), edge_seconds(lengths, speeds))}
    errors = pd.DataFrame({"edge": frame.edge_id.to_numpy(), "group": frame.physical_group.to_numpy(), "ae": np.abs(observed - speeds)})
    metrics["macro_edge_mae_mph"] = float(errors.groupby("edge").ae.mean().mean())
    metrics["macro_physical_group_mae_mph"] = float(errors.groupby("group").ae.mean().mean())
    return metrics


def error_groups(frame, predictions, train_groups, names, config):
    time = frame.departure_local.dt
    length = frame.length_m
    peak = time.day_of_week.isin(config["peak_weekdays_monday_0"]) & time.hour.isin(config["peak_hours"])
    masks = {"length_le50m": length <= 50, "length_gt50_le150m": (length > 50) & (length <= 150),
             "length_gt150_le300m": (length > 150) & (length <= 300), "length_gt300m": length > 300,
             "peak": peak, "non_peak": ~peak, "seen_physical_group": frame.physical_group.isin(train_groups),
             "unseen_physical_group": ~frame.physical_group.isin(train_groups),
             **{f"hour_{h:02}": time.hour == h for h in range(24)},
             **{c: frame[c] == 1 for c in names if c.startswith("road_class_")}}
    return {group: {method: evaluate_values(frame.loc[np.asarray(mask)].reset_index(drop=True), pred[np.asarray(mask)])
                    for method, pred in predictions.items()} for group, mask in masks.items()}


def ood_diagnostics(edges, train_edges, static_names, config, bbox):
    profile = support_profile(train_edges, static_names, config, bbox)
    flags = support_flags(edges, profile, bbox)
    counts = {flag: sum(flag in row for row in flags) for flag in ("outside_train_feature_range", "unseen_train_road_class", "insufficient_train_road_class_support", "insufficient_train_location_support", "outside_study_bbox")}
    distributions = {}
    for name in static_names:
        distributions[name] = {population: {"edges": len(frame), "min": float(frame[name].min()), "median": float(frame[name].median()),
                                            "mean": float(frame[name].mean()), "p95": float(frame[name].quantile(.95)), "max": float(frame[name].max())}
                               for population, frame in (("train", train_edges), ("all_graph", edges))}
    return profile, {"flag_counts": counts, "any_support_flag_edges": sum(bool(f) for f in flags),
                     "edge_flags": dict(zip(edges.edge_id, flags)), "feature_distributions": distributions,
                     "accuracy_on_unlabeled_or_unseen_classes_established": False}


def benchmark(predictor, edges, config):
    results = {}
    for size, hour in ((100, 8), (1068, 8), (1068, 12), (1068, 17)):
        sample = edges.iloc[:size]
        departure = f"{config['benchmark_date']} {hour:02}:00:00"
        predictor.predict_batch(sample, departure)
        runs, output = [], None
        for _ in range(3):
            output, timings = predictor.predict_batch_timed(sample, departure)
            runs.append(timings)
        results[f"{size}_edges_{hour:02}h"] = {"repeats": 3, "warmup_runs": 1, "runs": runs,
            "median_seconds": {k: float(np.median([r[k] for r in runs])) for k in ("feature_seconds", "prediction_seconds", "conversion_seconds", "total_seconds")},
            "speed_mph_min_max": [float(output.predicted_speed_mph.min()), float(output.predicted_speed_mph.max())],
            "travel_time_seconds_min_max": [float(output.predicted_travel_time_seconds.min()), float(output.predicted_travel_time_seconds.max())],
            "output_rows": len(output), "support_flagged_edges": int(output.ood_flags.map(bool).sum())}
    return results


def run():
    metrics_path = ARTIFACTS / "edge_speed_metrics.json"
    metadata_path = ARTIFACTS / "edge_speed_metadata.json"
    if metrics_path.exists():
        raise ValueError("Final edge-speed TEST metrics already exist; refusing retraining/reevaluation")
    config_path = ROOT / "config/edge_training.json"
    config = json.loads(config_path.read_text())
    edges, full, features, source, hashes = verify_inputs()
    print(f"Verified {len(edges)} edges, {len(full)} observations and {len(features.columns)} features.", flush=True)
    names = list(source["features"])
    static_names = [n for n in names if n not in TIME_FEATURES]
    bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
    models, protocols, all_ood = {}, {}, {}
    # Both selections complete and artifacts freeze BEFORE either TEST evaluation.
    for protocol, split_column in (("temporal", "temporal_split"), ("edge_holdout", "edge_holdout_split")):
        train_mask, val_mask = full[split_column].eq("train"), full[split_column].eq("val")
        model, selection = select_speed_model(features.loc[train_mask], full.loc[train_mask, "observed_speed_mph"].to_numpy(),
                                               features.loc[val_mask], full.loc[val_mask, "observed_speed_mph"].to_numpy(), config)
        train_edges = edges.loc[edges.edge_id.isin(full.loc[train_mask, "edge_id"])].copy()
        profile, diagnostics = ood_diagnostics(edges, train_edges, static_names, config, bbox)
        selection.update(train_support=profile, split_column=split_column, train_observations=int(train_mask.sum()),
                         validation_observations=int(val_mask.sum()), training_edges=len(train_edges),
                         training_groups=train_edges.physical_group.nunique())
        models[protocol], protocols[protocol], all_ood[protocol] = model, selection, diagnostics
        print(f"{protocol} selected candidate {selection['chosen']['candidate']}, iteration {model.best_iteration_}; TEST not evaluated.", flush=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS / "edge_speed_lightgbm.txt"
    holdout_path = ARTIFACTS / "edge_speed_holdout_lightgbm.txt"
    for protocol, path in (("temporal", model_path), ("edge_holdout", holdout_path)):
        models[protocol].booster_.save_model(str(path), num_iteration=models[protocol].best_iteration_)
    metadata = {"status": "both_selections_frozen_before_test", "feature_names": names, "feature_types": source["features"],
        "target": {"name": "observed_speed_mph", "unit": "mph", "conversion_from_phase3d": "observed_speed_mps / 0.44704"},
        "mph_to_mps": MPH_TO_MPS, "derived_edge_seconds": "length_m/(predicted_speed_mph*0.44704)",
        "product_protocol": "temporal", "edge_holdout_model_is_evaluation_only": True, "one_shared_model_for_all_edges": True,
        "routing_fallback": False, "protocols": protocols, "ood": all_ood, "bbox": bbox,
        "temporal_training_calendar_range": [str(full.loc[full.temporal_split.eq("train"), "departure_local"].min()), str(full.loc[full.temporal_split.eq("train"), "departure_local"].max())],
        "timezone_policy": TIMEZONE_POLICY, "positive_prediction_policy": config["positive_policy"],
        "input_sha256": hashes, "model_sha256": sha256(model_path), "edge_holdout_model_sha256": sha256(holdout_path),
        "split_summary": source["splits"], "inference_threads": config["n_jobs"], "configuration": config,
        "split_identity_sha256": {protocol: {split: hashlib.sha256(full.loc[full[selection["split_column"]].eq(split), ["edge_id", "uber_row", "column"]].sort_values(["edge_id", "uber_row", "column"]).to_csv(index=False, lineterminator="\n").encode()).hexdigest()
                                            for split in ("train", "val", "test")} for protocol, selection in protocols.items()},
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_platform": {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor()},
        "code_sha256": {name: sha256(ROOT / name) for name in ("ml/train_edge_speed.py", "ml/edge_speed.py", "config/edge_training.json", "requirements-eta.txt")},
        "limitations": ["Observed mean-speed-derived times are not directly measured traversal times or simulator actual times.",
                        "Temporal and edge-holdout experiments reuse observations; they are different protocols, not independent datasets.",
                        "Correlated observations within segments: report observation, edge, group counts and macro errors; no IID confidence claims.",
                        "No ground truth for unlabeled classes or edges: producing speeds on every edge does not establish their accuracy.",
                        "Uber March 2019 does not establish current traffic, seasonality, holidays or delivery-vehicle accuracy. No Taxi 2016 labels pooled.",
                        "Unseen-class one-hot features are not learned; marginal range flags do not establish joint support.",
                        "No A* modification, fastest-path guarantee or per-class routing fallback in Phase 3E."]}
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    report = {"protocols": {}, "test_prediction_passes": {}, "peak_definition": {k: config[k] for k in ("peak_weekdays_monday_0", "peak_hours")},
              "speed_unit": "mph", "time_unit": "seconds, derived from observed/predicted mean speed with identical length",
              "no_statistical_independence_claim": True}
    for protocol, model in models.items():
        selection = protocols[protocol]
        column, floor = selection["split_column"], selection["floor_mph"]
        train_groups = set(full.loc[full[column].eq("train"), "physical_group"])
        result = {"splits": {}, "floor_applied_counts": {}}
        for split in ("train", "val", "test"):
            mask = full[column].eq(split)
            frame = full.loc[mask].reset_index(drop=True)
            raw = model.predict(features.loc[mask], num_iteration=model.best_iteration_)
            speeds, changed = constrained_speed(raw, floor)
            baseline = np.full(len(frame), selection["baseline_mph"])
            result["splits"][split] = {"lightgbm": evaluate_values(frame, speeds), "baseline_global_train_median": evaluate_values(frame, baseline)}
            result["floor_applied_counts"][split] = changed
            if split == "test":
                report["test_prediction_passes"][protocol] = {"lightgbm": 1, "baseline_global_train_median": 1}
                result["test_groups"] = error_groups(frame, {"lightgbm": speeds, "baseline_global_train_median": baseline}, train_groups, names, config)
        report["protocols"][protocol] = result
    metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    metadata.update(status="final_tests_evaluated", metrics_sha256=sha256(metrics_path),
                    protocol_metrics={name: data["splits"] for name, data in report["protocols"].items()})
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    predictor = EdgeSpeedPredictor()
    metadata["batch_benchmarks"] = benchmark(predictor, edges, config)
    if any(sha256(ROOT / path) != digest for path, digest in hashes.items()):
        raise ValueError("An immutable source changed during training")
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "metrics": {p: report["protocols"][p]["splits"]["test"] for p in protocols},
                      "ood_counts": {p: d["flag_counts"] for p, d in all_ood.items()}, "benchmarks": metadata["batch_benchmarks"]}))


if __name__ == "__main__":
    try:
        run()
    except (ValueError, OSError, KeyError, ImportError) as error:
        raise SystemExit(f"BLOCKED: {type(error).__name__}: {error}")
