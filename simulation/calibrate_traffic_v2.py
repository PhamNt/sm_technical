"""TRAIN-only empirical traffic calibration; no prediction, KPI or model fitting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.preprocess import ROOT, sha256

FOLDER = ROOT / "data/simulation/traffic_v2"
CALIBRATION_PATH = FOLDER / "calibration.json"
CONFIG_PATH = ROOT / "config/traffic_v2.json"
DATA = ROOT / "data/uber_movement/phase3d"


def load_train():
    metadata = json.loads((DATA / "metadata.json").read_text())
    for name in ("observations.parquet", "edge_features.parquet", "mapping.parquet"):
        if sha256(DATA / name) != metadata["output_sha256"][name]:
            raise ValueError(f"Frozen dataset hash mismatch: {name}")
    # Logical predicate pushdown: no validation/test rows passed to calibration.
    observations = pd.read_parquet(DATA / "observations.parquet", filters=[("temporal_split", "=", "train")])
    edges = pd.read_parquet(DATA / "edge_features.parquet")
    mapping = pd.read_parquet(DATA / "mapping.parquet")
    return observations, edges, mapping


def prepare_train(observations, edges, mapping):
    train = observations.loc[observations.temporal_split.eq("train")].copy()
    if train.empty or not np.isfinite(train.observed_speed_mps).all() or not train.observed_speed_mps.gt(0).all():
        raise ValueError("Need real positive finite temporal TRAIN speeds")
    if not train.label_source.eq("observed_uber_hourly_mean").all():
        raise ValueError("Only observed Uber labels are allowed")
    approved = mapping.loc[mapping.approved & mapping.reason.eq("verified_historical_geometry_and_direction"), ["edge_id", "uber_row"]]
    if len(train.merge(approved, on=["edge_id", "uber_row"], how="inner", validate="many_to_one")) != len(train):
        raise ValueError("TRAIN contains unverified mapping")
    classes = [c for c in edges if c.startswith("road_class_")]
    selected = edges[["edge_id", *classes]]
    train = train.merge(selected, on="edge_id", validate="many_to_one")
    if not train[classes].sum(axis=1).eq(1).all():
        raise ValueError("Calibration labels require an unambiguous single road class")
    train["road_class"] = train[classes].idxmax(axis=1).str.removeprefix("road_class_")
    train["day_type"] = np.where(train.departure_local.dt.day_of_week < 5, "weekday", "weekend")
    train["hour"] = train.departure_local.dt.hour
    return train, [c.removeprefix("road_class_") for c in classes]


def correlation_moments(frame, medians, config):
    residual = np.log(frame.observed_speed_mps.to_numpy() / np.asarray(medians))
    data = frame[["edge_id", "physical_group", "departure_local"]].copy()
    data["residual"] = residual
    groups = data.groupby("edge_id").residual.agg(["mean", "var", "count"])
    groups["var"] = groups["var"].fillna(0)
    within = float(((groups["count"] - 1) * groups["var"]).sum() / max(1, (groups["count"] - 1).sum()))
    between = max(0., float(groups["mean"].var(ddof=1) if len(groups) > 1 else 0.) - float((groups["var"] / groups["count"]).mean()))
    raw_alpha = between / (between + within) if between + within > 0 else 0.
    data["innovation"] = data.residual - data.edge_id.map(groups["mean"])
    data = data.sort_values(["edge_id", "departure_local"])
    by = data.groupby("edge_id")
    previous = by.innovation.shift()
    adjacent = (data.departure_local - by.departure_local.shift()).dt.total_seconds().eq(3600)
    rho = float(data.loc[adjacent, "innovation"].corr(previous[adjacent]))
    if not np.isfinite(rho): rho = 0.
    return {"observations": len(frame), "edges": frame.edge_id.nunique(), "physical_groups": frame.physical_group.nunique(),
            "adjacent_hour_pairs": int(adjacent.sum()), "persistent_fraction_raw": raw_alpha,
            "persistent_fraction": float(np.clip(raw_alpha, *config["persistent_fraction_bounds"])),
            "hourly_residual_rho_raw": rho, "hourly_residual_rho": float(np.clip(rho, *config["hourly_residual_rho_bounds"])),
            "log_between_variance": between, "log_within_variance": within}


def fit_calibration(observations, edges, mapping, config, prior_reference_kmh):
    train, classes = prepare_train(observations, edges, mapping)
    probabilities = config["quantile_probabilities"]
    median_index = probabilities.index(.5)
    def quantiles(frame): return np.quantile(frame.observed_speed_mps, probabilities).tolist()
    def enough(frame):
        return len(frame) >= config["min_profile_observations"] and frame.edge_id.nunique() >= config["min_profile_edges"]
    global_quantiles = quantiles(train)
    global_reference = global_quantiles[median_index]
    profiles, references = {}, {}
    for road_class in classes:
        class_data = train.loc[train.road_class.eq(road_class)]
        observed = not class_data.empty
        reference = float(class_data.observed_speed_mps.median()) if observed else float(prior_reference_kmh[road_class]) / 3.6
        references[road_class] = {"reference_speed_mps": reference, "reference_speed_mph": reference / .44704,
            "source": "TRAIN_class_median" if observed else "ASSUMPTION_V1_reference_kmh",
            "observations": len(class_data), "edges": class_data.edge_id.nunique(), "physical_groups": class_data.physical_group.nunique(),
            "limited_class_evidence": class_data.edge_id.nunique() < config["min_profile_edges"]}
        profiles[road_class] = {}
        for day_type in ("weekday", "weekend"):
            for hour in range(24):
                if observed:
                    exact = class_data.loc[class_data.day_type.eq(day_type) & class_data.hour.eq(hour)]
                    hourly = class_data.loc[class_data.hour.eq(hour)]
                    frame, source = (exact, "TRAIN_class_daytype_hour") if enough(exact) else (hourly, "TRAIN_class_hour_all_days") if enough(hourly) else (class_data, "TRAIN_class_pooled_sparse_profile")
                    values = quantiles(frame)
                else:
                    exact = train.loc[train.day_type.eq(day_type) & train.hour.eq(hour)]
                    frame, source = (exact, "ASSUMPTION_prior_scaled_global_TRAIN_daytype_hour") if enough(exact) else (train, "ASSUMPTION_prior_scaled_global_TRAIN")
                    values = (np.asarray(quantiles(frame)) * reference / global_reference).tolist()
                profiles[road_class][f"{day_type}:{hour}"] = {"quantiles_mps": values, "median_speed_mps": values[median_index],
                    "time_profile_multiplier": values[median_index] / reference,
                    "source": source, "source_observations": len(frame), "source_edges": frame.edge_id.nunique(),
                    "empirical_for_this_class": observed}
    medians = np.array([profiles[r.road_class][f"{r.day_type}:{r.hour}"]["median_speed_mps"] for r in train.itertuples()])
    global_correlation = correlation_moments(train, medians, config)
    correlations = {}
    for road_class in classes:
        mask = train.road_class.eq(road_class).to_numpy()
        subset = train.loc[mask]
        if len(subset) >= config["min_correlation_observations"] and subset.edge_id.nunique() >= config["min_correlation_edges"]:
            moments = correlation_moments(subset, medians[mask], config)
            if moments["adjacent_hour_pairs"] >= config["min_adjacent_hour_pairs"]:
                correlations[road_class] = {**moments, "source": "TRAIN_class_log_residual_moments"}
                continue
        correlations[road_class] = {**global_correlation, "source": "BORROWED_global_TRAIN_moments_not_class_validated"}
    return {"version": config["version"], "configuration": config, "probabilities": probabilities,
            "reference_speeds": references, "profiles": profiles, "correlations": correlations,
            "global_correlation": global_correlation,
            "calibration_sample": {"observations": len(train), "edges": train.edge_id.nunique(), "physical_groups": train.physical_group.nunique(),
                                   "first_departure": str(train.departure_local.min()), "last_departure": str(train.departure_local.max())},
            "assumed_classes": [c for c in classes if references[c]["observations"] == 0],
            "limitations": ["Data-informed synthetic field, not independently observed traffic or a validation of the LightGBM model.",
                            "Conditional quantiles and log-residual covariance moments are estimated on the same temporal TRAIN week; distribution checks are in-sample calibration diagnostics.",
                            "Moment estimates approximate Gaussian copula parameters. Hour-center linear interpolation is a modeling convention, not fitted sub-hour shocks.",
                            "No fitted spatial shock correlation or queue/spillback/vehicle interaction. Extreme tails beyond p0.1/p99.9 are saturated.",
                            "Seven TRAIN days do not identify seasonality, holidays, current traffic or missing road classes."]}


def main():
    config = json.loads(CONFIG_PATH.read_text())
    prior_path = ROOT / "config/simulation.json"
    prior = json.loads(prior_path.read_text())["traffic"]["reference_speed_kmh"]
    observations, edges, mapping = load_train()
    calibration = fit_calibration(observations, edges, mapping, config, prior)
    sources = [DATA / "observations.parquet", DATA / "edge_features.parquet", DATA / "mapping.parquet", DATA / "metadata.json",
               ROOT / "data/road/manhattan_working.graphml", CONFIG_PATH, prior_path, Path(__file__)]
    calibration["source_sha256"] = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}
    calibration["label_filter"] = "temporal_split == train; approved historical mapping; genuine positive Uber observations only. No LightGBM predictions, VAL/TEST or strategy KPIs."
    FOLDER.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"sample": calibration["calibration_sample"], "assumed_classes": calibration["assumed_classes"],
                      "global_correlation": calibration["global_correlation"], "sha256": sha256(CALIBRATION_PATH)}))


if __name__ == "__main__":
    main()
