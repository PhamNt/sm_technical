"""Selected committed-trip Dashboard probability study, entirely outside dispatch.

Run: .venv/Scripts/python.exe -B -m research.late_risk_dashboard_model
Uses the existing historical group split; six small ML fits, two frozen baselines.
No simulator, route, ALNS, API or frontend imports/execution.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from research import late_risk_step1 as s1

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/late_risk/dashboard_model"
STEP1 = ROOT / "data/late_risk/phase10_step1"
FEATURES = ["predicted_slack_seconds", "stop_position", "trip_stop_count",
            "trip_predicted_travel_seconds", "trip_predicted_waiting_seconds", "task_quantity", "trip_total_parcels"]
CONTINUOUS = ["predicted_slack_seconds", "trip_predicted_travel_seconds", "trip_predicted_waiting_seconds"]
DISCRETE = [c for c in FEATURES if c not in CONTINUOUS]
SEED = 91011
CONFIGS = {
    "logistic_regression": [{"C": .1}, {"C": 1.}],
    "spline_logistic": [{"C": .1, "n_knots": 4}, {"C": 1., "n_knots": 4}],
    "catboost": [{"depth": 4, "iterations": 300, "learning_rate": .05, "l2_leaf_reg": 5.},
                 {"depth": 5, "iterations": 500, "learning_rate": .04, "l2_leaf_reg": 5.}],
}
SELECTION_RULE = {
    "configuration_selection": "Lowest overall VAL early-warning Brier, tie by declared config order; no TEST access",
    "reference": "group_residual, also compare slack_calibrated",
    "minimum_val_brier_improvement": .001,
    "maximum_algorithm_val_brier_regression": .002,
    "maximum_near_deadline_val_brier_regression": .005,
    "maximum_val_ece10_regression": .01,
    "maximum_single_row_p95_ms": 20.,
    "near_best_brier_tolerance": .0005,
    "near_best_preference": ["slack_calibrated", "group_residual", "logistic_regression", "spline_logistic", "catboost"],
    "fallback": "Keep group residual if no model passes meaningful-improvement/calibration/robustness/cost gates",
    "validation_calibration_policy": "No additional VAL-fitted calibrator: VAL is reserved for model/iteration selection. Frozen slack isotonic is TRAIN fitted; LR/GAM/CatBoost raw probabilities are evaluated for calibration.",
}


def numeric_inputs(frame):
    s1.check(set(frame.columns) == set(FEATURES) and len(frame.columns) == len(FEATURES), "Exactly the seven observable model inputs are required; outcomes/IDs are forbidden")
    x = frame.loc[:, FEATURES].astype(float)
    s1.check(np.isfinite(x.to_numpy()).all(), "Missing or nonfinite risk inputs")
    s1.check(x[DISCRETE].ge(1).all().all() and np.equal(x[DISCRETE].to_numpy(), np.floor(x[DISCRETE].to_numpy())).all(), "Counts must be positive integers")
    s1.check(x.stop_position.le(x.trip_stop_count).all(), "Stop position exceeds stop count")
    s1.check(x.task_quantity.le(x.trip_total_parcels).all() and x.trip_stop_count.le(x.trip_total_parcels).all(), "Inconsistent parcel/stop counts")
    s1.check(x[["trip_predicted_travel_seconds", "trip_predicted_waiting_seconds"]].ge(0).all().all(), "Negative forecast duration")
    return x


def get_inputs(raw):
    # Explicit allowlist: changing any outcome/ID/seed column cannot affect X.
    return numeric_inputs(raw.loc[:, FEATURES])


def group_keys(x):
    return [(s1.group_band(int(p)), s1.group_band(int(n)), s1.travel_band(t))
            for p, n, t in x[["stop_position", "trip_stop_count", "trip_predicted_travel_seconds"]].itertuples(index=False, name=None)]


def frozen_baselines(train, stored):
    fingerprint = hashlib.sha256(train[["case_id", "algorithm", "task_id"]].to_csv(index=False).encode()).hexdigest()
    s1.check(fingerprint == stored["fit_row_keys_sha256"], "TRAIN identity differs from frozen baseline")
    groups = {key: np.sort(g.forecast_error_seconds.to_numpy()) for key, g in train.groupby(s1.GROUP_KEYS) if len(g) >= 200}
    return {
        "slack_calibrated": {"kind": "slack_knots", "knots": stored["isotonic_calibration_knots"], "fit_scope": "Step 1 TRAIN"},
        "group_residual": {"kind": "group_residual", "global_residuals": np.sort(train.forecast_error_seconds.to_numpy()),
                           "groups": groups, "minimum_group_rows": 200, "fit_scope": "Step 1 TRAIN, global fallback for sparse/unseen groups"},
    }


def predict_model(model, x):
    kind = model["kind"]
    if kind == "slack_knots":
        knots = model["knots"]
        p = np.interp(x.predicted_slack_seconds, knots["slack_seconds"], knots["probability"])
    elif kind == "group_residual":
        keys = group_keys(x)
        p = np.empty(len(x))
        # Residual arrays were sorted once from TRAIN, not from future outcomes.
        for i, (key, slack) in enumerate(zip(keys, x.predicted_slack_seconds)):
            r = model["groups"].get(key, model["global_residuals"])
            p[i] = (len(r)-np.searchsorted(r, slack, side="right"))/len(r)
    else:
        p = np.asarray(model["estimator"].predict_proba(x))[:, 1]
    s1.check(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid model probability")
    return np.asarray(p, dtype=float)


def predict_bundle(bundle, inputs, family=None):
    return predict_model(bundle["models"][family or bundle["selected_model"]], numeric_inputs(inputs))


def load_bundle(folder=OUTPUT):
    folder = Path(folder)
    verification = s1.read(folder/"verification.json")
    s1.check(s1.sha(folder/"model_bundle.joblib") == verification["output_sha256"]["model_bundle.joblib"], "Model bundle hash mismatch")
    return joblib.load(folder/"model_bundle.joblib")


def make_estimator(family, config):
    if family == "logistic_regression":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("classifier", LogisticRegression(C=config["C"], solver="lbfgs", max_iter=2000, tol=1e-7, random_state=SEED))])
    if family == "spline_logistic":
        continuous = Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("spline", SplineTransformer(n_knots=config["n_knots"], degree=3, knots="uniform", include_bias=False, extrapolation="linear")),
                               ("scaler", StandardScaler())])
        discrete = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                             ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        return Pipeline([("preprocess", ColumnTransformer([("continuous", continuous, CONTINUOUS), ("discrete", discrete, DISCRETE)], remainder="drop")),
                         ("classifier", LogisticRegression(C=config["C"], solver="lbfgs", max_iter=2000, tol=1e-7, random_state=SEED))])
    if family == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**config, loss_function="Logloss", eval_metric="Logloss", random_seed=SEED,
                                  thread_count=4, task_type="CPU", allow_writing_files=False, verbose=False)
    raise ValueError(family)


def probability_metrics(y, p):
    y = np.asarray(y)
    n, positive = len(y), int(y.sum())
    result = {"n": n, "late": positive, "late_prevalence": float(np.mean(y)) if n else None}
    if n < 50 or min(positive, n-positive) < 5:
        return {**result, "status": "N/A", "reason": "Fewer than 50 rows or fewer than five of either class",
                "roc_auc": None, "average_precision": None, "brier_score": None, "calibration": None}
    return {**result, "status": "OK", **s1.ranking_metrics(y, p), "brier_score": float(np.mean((p-y)**2)),
            "calibration": s1.reliability(y, p)}


def evaluate(frame, model):
    x, y = get_inputs(frame), frame.late_label.to_numpy()
    p = predict_model(model, x)
    masks = {"early_warning": np.ones(len(frame), dtype=bool),
             "predicted_on_time": frame.predicted_slack_seconds.ge(0).to_numpy(),
             "slack_0_300": (frame.predicted_slack_seconds.ge(0) & frame.predicted_slack_seconds.lt(300)).to_numpy()}
    result = {}
    for population, mask in masks.items():
        result[population] = {"pooled": probability_metrics(y[mask], p[mask])}
        for algorithm in s1.ALGORITHMS:
            selected = mask & frame.algorithm.eq(algorithm).to_numpy()
            result[population][algorithm] = probability_metrics(y[selected], p[selected])
    result["by_workload_deadline"] = []
    for (n, d), positions in frame.reset_index(drop=True).groupby(["workload_n", "deadline_design_minutes"]).indices.items():
        result["by_workload_deadline"].append({"workload_n": int(n), "deadline_minutes": int(d), **probability_metrics(y[positions], p[positions])})
    return result


def latency(model, x):
    sample = x.iloc[np.linspace(0, len(x)-1, 30, dtype=int)]
    for i in range(3):
        predict_model(model, sample.iloc[[i]])
    single = []
    for i in range(len(sample)):
        tick = time.perf_counter(); predict_model(model, sample.iloc[[i]]); single.append((time.perf_counter()-tick)*1000)
    batch = x.iloc[:min(256, len(x))]
    times = []
    for _ in range(5):
        tick = time.perf_counter(); predict_model(model, batch); times.append((time.perf_counter()-tick)*1000)
    return {"single_row_ms": {"p50": float(np.quantile(single, .5)), "p95": float(np.quantile(single, .95)), "max": float(max(single))},
            "batch_rows": len(batch), "batch_ms_p50": float(np.median(times)),
            "serialized_family_bytes": len(pickle.dumps(model, protocol=5)),
            "scope": "Warm in-process model only; includes DataFrame/model prediction, excludes joblib load and API overhead; descriptive single host"}


def select_model(val_metrics, costs):
    reference = val_metrics["group_residual"]
    reference_brier = reference["early_warning"]["pooled"]["brier_score"]
    decisions = {}
    for name, metrics in val_metrics.items():
        primary = metrics["early_warning"]["pooled"]
        reasons = []
        if primary["brier_score"] > reference_brier-SELECTION_RULE["minimum_val_brier_improvement"]:
            reasons.append("insufficient_brier_improvement")
        if primary["calibration"]["ece_10"] > reference["early_warning"]["pooled"]["calibration"]["ece_10"]+.01:
            reasons.append("calibration_regression")
        for algorithm in s1.ALGORITHMS:
            if metrics["early_warning"][algorithm]["brier_score"] > reference["early_warning"][algorithm]["brier_score"]+.002:
                reasons.append(f"algorithm_regression:{algorithm}")
        near = metrics["slack_0_300"]["pooled"]
        if near["brier_score"] is None or near["brier_score"] > reference["slack_0_300"]["pooled"]["brier_score"]+.005:
            reasons.append("near_deadline_regression_or_unavailable")
        if costs[name]["single_row_ms"]["p95"] > SELECTION_RULE["maximum_single_row_p95_ms"]:
            reasons.append("latency_over_20ms")
        decisions[name] = {"eligible_over_group_baseline": not reasons, "rejection_reasons": reasons,
                           "val_brier": primary["brier_score"], "val_ece10": primary["calibration"]["ece_10"]}
    eligible = [name for name, d in decisions.items() if d["eligible_over_group_baseline"]]
    if not eligible:
        selected = "group_residual"
    else:
        best = min(decisions[name]["val_brier"] for name in eligible)
        near_best = [name for name in eligible if decisions[name]["val_brier"] <= best+.0005]
        selected = min(near_best, key=SELECTION_RULE["near_best_preference"].index)
    return {"selected_model": selected, "selection_split": "VAL only", "rule": SELECTION_RULE, "family_decisions": decisions,
            "test_used_for_selection": False, "intended_use": "Committed selected-trip early-warning Dashboard only; not ALNS/candidate ranking"}


def preprocessing_details(models):
    result = {}
    for name, model in models.items():
        entry = {"kind": model["kind"], "fit_split": "TRAIN only", "feature_order": FEATURES}
        if name == "logistic_regression":
            estimator = model["estimator"]
            entry.update({"median_imputer": estimator.named_steps["imputer"].statistics_.tolist(),
                          "scaler_mean": estimator.named_steps["scaler"].mean_.tolist(), "scaler_scale": estimator.named_steps["scaler"].scale_.tolist()})
        elif name == "spline_logistic":
            transformer = model["estimator"].named_steps["preprocess"]
            entry.update({"continuous": CONTINUOUS, "discrete": DISCRETE, "basis": "Additive cubic splines, four uniform knots per continuous feature, linear extrapolation; discrete count one-hot; no interactions",
                          "output_features": transformer.get_feature_names_out().tolist()})
        elif name == "catboost":
            entry.update({"numeric_features_only": True, "no_categorical_ID_encoding": True,
                          "best_iteration": model["estimator"].get_best_iteration(), "tree_count": model["estimator"].tree_count_})
        else:
            entry["definition"] = "Frozen Step 1 TRAIN monotone slack knots" if name == "slack_calibrated" else "Frozen TRAIN group residual ECDF, minimum 200 rows; sparse/unseen group global fallback"
        result[name] = entry
    return result


def main():
    s1.check(not OUTPUT.exists(), "Refuse to overwrite Dashboard model study")
    from catboost import __version__ as catboost_version
    protected = s1.read(ROOT/"data/late_risk/phase10_step4/verification.json")["protected_input_sha256"]
    for folder in ["phase10_step1", "phase10_step2", "phase10_step3", "phase10_step4"]:
        protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in (ROOT/"data/late_risk"/folder).iterdir() if p.is_file()})
    protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in (ROOT/"research").glob("*.py") if "dashboard_model" not in p.name})
    s1.check(all(s1.sha(ROOT/name) == value for name, value in protected.items()), "Historical/production input changed")
    schema = s1.read(STEP1/"schema.json")
    s1.check(set(FEATURES) <= set(schema["input_allowlist"]), "Unverified feature requested")
    forbidden = ["actual", "outcome", "forecast_error", "seed", "case_id", "algorithm", "workload_n", "shop_id", "shipper_id", "trip_id", "task_id"]
    s1.check(not any(token in feature for feature in FEATURES for token in forbidden), "Forbidden input")
    data = pd.read_parquet(STEP1/"dataset.parquet")
    s1.check(len(data) == 71722 and not data.duplicated(["case_id", "algorithm", "task_id"]).any(), "Dataset mismatch")
    s1.check(np.array_equal(data.late_label, data.actual_pickup_completion.gt(data.deadline).astype(int)), "Label mismatch")
    early = data.loc[~data.already_overdue_at_decision]
    train, val = (early.loc[early.split.eq(name)].copy() for name in ["train", "val"])
    included = early.loc[early.split.isin(["train", "val", "test"])]
    for key in ["demand_seed", "traffic_seed", "task_lineage_id", "case_id"]:
        s1.check(included.groupby(key).split.nunique().le(1).all(), f"Split overlap: {key}")
    OUTPUT.mkdir(parents=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "catboost": catboost_version, "joblib": joblib.__version__}
    code_hash = s1.sha(Path(__file__))
    protocol = {"purpose": "Dashboard probability for selected committed trips, decision strictly before deadline; not optimizer research continuation",
                "features": FEATURES, "configurations": CONFIGS, "selection_rule": SELECTION_RULE, "random_seed": SEED,
                "versions": versions, "code_sha256": code_hash,
                "split_counts_early_warning": {name: int(early.split.eq(name).sum()) for name in ["train", "val", "test", "excluded_cross_block"]},
                "fit_policy": "Preprocessing/estimators TRAIN only. CatBoost early stopping on VAL Logloss (patience 40). Family/config and final choice VAL only. No additional VAL-fitted calibrator.",
                "test_policy": "Historical development TEST evaluated once after selection is serialized; not independent final holdout",
                "new_confirmation": {"status": "NOT_RUN", "reason": "Existing 300-case runner locks original grid; isolated fresh-seed runs need a separate bounded plan and compute budget. No new simulation in this step.",
                    "proposed_scope": {"demand_seeds": [21001, 21002], "traffic_seeds": [8301, 8302], "workloads": [60, 100], "deadline_minutes": [30], "algorithms": ["greedy", "alns"], "paired_cases": 8, "runs": 16, "workers": 1},
                    "safe_reuse": "Use fresh Scenario/Tasks, RoutingService and existing pure run_greedy_fleet/run_alns functions, separate outputs, preserve world pairing and invariants. Do not invoke the locked final_validation writer.",
                    "before_execution": "Confirm seed registry/no reserved final-seed collision, freeze chosen model/thresholds, preserve source hashes, separate confirmation from development. This plan has not been executed."}}
    s1.write(OUTPUT/"training_protocol.json", protocol)
    protocol_hash = s1.sha(OUTPUT/"training_protocol.json")
    started = time.perf_counter()
    x_train, x_val = get_inputs(train), get_inputs(val)
    models = frozen_baselines(train, s1.read(STEP1/"baseline_results.json"))
    trials, family_winners = [], {}
    with threadpool_limits(limits=4):
        for family, configs in CONFIGS.items():
            choices = []
            for index, config in enumerate(configs):
                tick = time.perf_counter(); estimator = make_estimator(family, config)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    if family == "catboost":
                        estimator.fit(x_train, train.late_label, eval_set=(x_val, val.late_label), early_stopping_rounds=40, use_best_model=True)
                    else:
                        estimator.fit(x_train, train.late_label)
                s1.check(not any(issubclass(w.category, ConvergenceWarning) for w in caught), f"Nonconverged {family}")
                model = {"kind": "catboost" if family == "catboost" else "sklearn_pipeline", "estimator": estimator,
                         "config": config, "fit_split": "TRAIN", "validation_use": "early stopping only" if family == "catboost" else "none in fit"}
                m = probability_metrics(val.late_label.to_numpy(), predict_model(model, x_val))
                trials.append({"family": family, "configuration_index": index, "config": config, "val_metrics": m,
                               "fit_seconds": time.perf_counter()-tick, "warnings": [str(w.message) for w in caught]})
                choices.append((m["brier_score"], index, model))
                print(json.dumps({"fit": family, "configuration": index, "val_brier": m["brier_score"]}), flush=True)
            _, winner, model = min(choices, key=lambda x: (x[0], x[1]))
            models[family] = model; family_winners[family] = winner
        val_metrics = {name: evaluate(val, model) for name, model in models.items()}
        costs = {name: latency(model, x_val) for name, model in models.items()}
    selection = select_model(val_metrics, costs)
    selection["family_configuration_winners"] = family_winners
    selection["latency_and_size"] = costs
    selection["training_protocol_sha256"] = protocol_hash
    s1.write(OUTPUT/"selection.json", selection)
    selection_hash = s1.sha(OUTPUT/"selection.json")
    # From this point onward TEST is report-only; the chosen model is immutable.
    test = early.loc[early.split.eq("test")].copy()
    test_metrics = {name: evaluate(test, model) for name, model in models.items()}
    old = s1.read(STEP1/"baseline_results.json")
    for split, measured in [("val", val_metrics), ("test", test_metrics)]:
        for name, previous in [("slack_calibrated", "slack_only_isotonic"), ("group_residual", "group_residual_exceedance")]:
            for population in ["early_warning", "predicted_on_time"]:
                old_population = "predicted_on_time_early_warning" if population == "predicted_on_time" else population
                reference = old["evaluations"][split][old_population]["pooled"]["baselines"][previous]
                for key in ["roc_auc", "average_precision", "brier_score"]:
                    s1.check(abs(measured[name][population]["pooled"][key]-reference[key]) < 1e-12, "Frozen baseline metric changed")
    bundle = {"version": "dashboard_late_risk_v1", "selected_model": selection["selected_model"], "feature_order": FEATURES,
              "models": models, "versions": versions, "fit_scope": "TRAIN early-warning; config/iteration selection VAL",
              "scope": "Original at-submission committed-trip risk only; no overdue/candidate/future-trip or current-time re-interpretation",
              "train_feature_ranges": {c: [float(x_train[c].min()), float(x_train[c].max())] for c in FEATURES}}
    joblib.dump(bundle, OUTPUT/"model_bundle.joblib", compress=3)
    reloaded = joblib.load(OUTPUT/"model_bundle.joblib")
    for name in models:
        before = predict_bundle(bundle, get_inputs(test), name)
        after = predict_bundle(reloaded, get_inputs(test), name)
        s1.check(np.array_equal(before, after), f"Serialization prediction mismatch: {name}")
        s1.check(np.array_equal(after, predict_bundle(reloaded, get_inputs(test), name)), "Nondeterministic probability")
    definitions = {c: schema["columns"][c] for c in FEATURES}
    feature_schema = {"feature_order": FEATURES, "definitions": definitions, "required_numeric_inputs": FEATURES,
        "strict_input_validation": "Exactly these seven fields, finite values; positive integer counts, stop_position<=trip_stop_count<=trip_total_parcels and task_quantity<=trip_total_parcels; nonnegative travel/waiting",
        "scope_metadata_for_future_API_not_model_inputs": ["task_id", "committed_trip_id", "shipper_id", "decision_time", "deadline", "predicted_pickup_completion"],
        "required_scope_checks_before_dashboard_scoring": ["Task belongs to a committed trip at original decision", "decision_time < deadline",
            "slack = deadline - original predicted pickup completion, not elapsed/current-clock slack", "No recomputation using future observed execution"],
        "out_of_support": "Report TRAIN range/group fallback flags; no claim of calibrated probability outside selected-trip development distribution",
        "train_ranges": bundle["train_feature_ranges"], "forbidden_features": forbidden,
        "no_API_integration": True}
    s1.write(OUTPUT/"feature_schema.json", feature_schema)
    s1.write(OUTPUT/"preprocessing.json", preprocessing_details(models))
    s1.write(OUTPUT/"metrics.json", {"selected_model_frozen_before_test": selection["selected_model"], "selection_sha256": selection_hash,
        "trials_val_only": trials, "val": val_metrics, "test_development_only": test_metrics,
        "costs": costs, "training_and_analysis_seconds": time.perf_counter()-started,
        "metric_definitions": {"roc_auc": "ranking discrimination", "average_precision": "Average Precision, distinct from trapezoidal PR-AUC also stored",
                               "brier_score": "Mean squared probability error, lower better", "calibration": "Ten fixed equal-width reliability bins and descriptive ECE",
                               "N/A": "Below 50 rows or fewer than five in either class"},
        "scientific_limits": ["Only selected completed trips; unpicked unassigned excluded", "Already-overdue tasks excluded",
            "Correlated tasks/stops/trips/demand prefixes/traffic worlds", "VAL and TEST each have one seed pair; no independent-row significance/CI",
            "Historical TEST has been inspected in previous phases; not an independent final holdout", "No fresh-seed confirmation run",
            "Dashboard prediction quality is not ALNS/candidate-ranking or dispatch improvement", "No actual-world traffic validation"]})
    provenance = {"versions": versions, "research_code_sha256": code_hash, "training_protocol_sha256": protocol_hash,
        "selection_sha256": selection_hash, "source_dataset_sha256": s1.sha(STEP1/"dataset.parquet"),
        "source_schema_sha256": s1.sha(STEP1/"schema.json"), "source_splits_sha256": s1.sha(STEP1/"split_manifest.json"),
        "training_row_keys_sha256": hashlib.sha256(train[["case_id", "algorithm", "task_id"]].to_csv(index=False).encode()).hexdigest(),
        "protected_input_sha256": protected}
    s1.write(OUTPUT/"provenance.json", provenance)
    s1.check(s1.sha(OUTPUT/"selection.json") == selection_hash, "Selection changed after TEST")
    s1.check(all(s1.sha(ROOT/name) == value for name, value in protected.items()), "Production/history modified")
    s1.write(OUTPUT/"verification.json", {"status": "PASS", "selected_model": selection["selected_model"],
        "rows": {"original_dataset": len(data), "early_warning": len(early), "train": len(train), "val": len(val), "test": len(test)},
        "checks": {"observable_allowlist_only": True, "early_warning_label_verified": True, "group_split_axes_disjoint": True,
                   "preprocessing_and_estimators_train_only": True, "calibration_no_test_fit": True,
                   "selection_frozen_before_test": True, "frozen_baseline_metrics_reproduced": True,
                   "all_five_families_serialization_exact": True, "all_five_families_predictions_deterministic": True,
                   "production_and_prior_artifacts_unchanged": True, "no_simulation_or_API_or_web_change": True},
        "fresh_seed_confirmation": "NOT_RUN; concrete bounded plan in training_protocol.json",
        "output_sha256": {p.name: s1.sha(p) for p in OUTPUT.iterdir() if p.is_file()}, "step2_started": False})
    print(json.dumps({"status": "PASS", "selected_model": selection["selected_model"], "output": OUTPUT.relative_to(ROOT).as_posix()}), flush=True)


if __name__ == "__main__":
    main()
