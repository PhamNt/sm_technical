"""Historical stability and candidate applicability audit; no simulation/model integration.

Run: .venv/Scripts/python.exe -B -m research.late_risk_step2
Only writes four artifacts under data/late_risk/phase10_step2.
All folds, grouping rules, minimum sample counts and threshold selection rules
below are fixed before evaluation. Existing Step 1 artifacts remain immutable.
"""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from research import late_risk_step1 as s1

ROOT = Path(__file__).resolve().parents[1]
STEP1 = ROOT / "data/late_risk/phase10_step1"
OUTPUT = ROOT / "data/late_risk/phase10_step2"
MIN_ROWS, MIN_CLASS = 100, 5
MIN_GROUP = 200
PRIMARY = ["slack", "residual_global", "slack_isotonic", "group_original", "fixed_buffer", "group_buffer"]
GROUPS = {
    "residual_global": [],
    "group_original": s1.GROUP_KEYS,
    "position_only": ["stop_position_band"],
    "stop_count_only": ["trip_stop_count_band"],
    "travel_only": ["trip_predicted_travel_band"],
    "waiting_only": ["waiting_band"],
    "released_workload_only": ["released_workload_band"],
    "original_without_position": ["trip_stop_count_band", "trip_predicted_travel_band"],
    "original_without_stop_count": ["stop_position_band", "trip_predicted_travel_band"],
    "original_without_travel": ["stop_position_band", "trip_stop_count_band"],
    "original_plus_waiting": [*s1.GROUP_KEYS, "waiting_band"],
    "original_plus_released_workload": [*s1.GROUP_KEYS, "released_workload_band"],
}
PROTECTED_SOURCES = ["docs/technical_research_review_vi.md", "simulation/solution.py", "simulation/alns.py",
                     "simulation/greedy_fleet.py", "simulation/engine.py", "backend/routing/service.py",
                     "ml/edge_speed.py", "research/late_risk_step1.py", "research/test_late_risk_step1.py"]


def folds():
    result = []
    for kind in ["demand", "traffic", "joint"]:
        pairs = [(i, j) for i in range(5) for j in range(5)] if kind == "joint" else [(i, i) for i in range(5)]
        for i, j in pairs:
            # Previous index is VAL; when TEST=(11005,7305), this reproduces Step 1.
            g_test, t_test = 11001+i, 7301+j
            g_val, t_val = 11001+(i-1) % 5, 7301+(j-1) % 5
            g_all, t_all = list(range(11001, 11006)), list(range(7301, 7306))
            groups = {}
            for name in ["train", "val", "test"]:
                gs = [g_test] if name == "test" else [g_val] if name == "val" else [g for g in g_all if g not in (g_test, g_val)]
                ts = [t_test] if name == "test" else [t_val] if name == "val" else [t for t in t_all if t not in (t_test, t_val)]
                groups[name] = {"demand": gs if kind != "traffic" else g_all,
                                "traffic": ts if kind != "demand" else t_all}
            result.append({"id": f"{kind}_g{g_test}_t{t_test}", "kind": kind, "groups": groups,
                           "claim": "held-out demand and traffic" if kind == "joint" else f"held-out {kind} only; other axis deliberately shared"})
    return result


def masks_for(df, fold):
    masks = {name: (df.demand_seed.isin(group["demand"]) & df.traffic_seed.isin(group["traffic"])).to_numpy()
             for name, group in fold["groups"].items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        s1.check(not (masks[a] & masks[b]).any(), "Overlapping fold rows")
        for axis in ["demand", "traffic"]:
            if fold["kind"] == axis or fold["kind"] == "joint":
                s1.check(not set(fold["groups"][a][axis]) & set(fold["groups"][b][axis]), "Claimed holdout axis overlaps")
    return masks


def add_bands(df):
    result = df.copy()
    # Same bands in every fold, no outcome-derived cut points.
    result["waiting_band"] = pd.cut(result.trip_predicted_waiting_seconds, [-np.inf, .0000001, 300, np.inf],
                                    labels=["none", "positive_<300", ">=300"], right=False).astype(str)
    result["released_workload_band"] = pd.cut(result.visible_pending_task_count, [0, 10, 30, np.inf],
                                              labels=["1..9", "10..29", ">=30"], right=False).astype(str)
    result["decision_slack_band"] = pd.cut(result.predicted_slack_seconds, [-np.inf, 0, 300, 600, 900, 1800, np.inf],
        labels=["negative", "[0,300)", "[300,600)", "[600,900)", "[900,1800)", ">=1800"], right=False).astype(str)
    return result


def fit_residual(train, keys):
    global_residual = np.sort(train.forecast_error_seconds.to_numpy())
    s1.check(len(global_residual) > MIN_GROUP, "Insufficient fit rows")
    groups = {}
    if keys:
        for key, frame in train.groupby(keys, observed=True, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            if len(frame) >= MIN_GROUP:
                groups[key] = np.sort(frame.forecast_error_seconds.to_numpy())
    return {"keys": keys, "global": global_residual, "groups": groups,
            "buffer": max(0., float(np.quantile(global_residual, .90)))}


def predict_residual(model, target):
    slack = target.predicted_slack_seconds.to_numpy()
    residual = model["global"]
    probability = s1.residual_probability(residual, slack)
    buffer = np.full(len(target), model["buffer"])
    fallback = np.ones(len(target), dtype=bool) if model["keys"] else np.zeros(len(target), dtype=bool)
    if model["keys"]:
        for key, positions in target[model["keys"]].reset_index(drop=True).groupby(model["keys"], observed=True).indices.items():
            key = key if isinstance(key, tuple) else (key,)
            if key in model["groups"]:
                r = model["groups"][key]
                probability[positions] = s1.residual_probability(r, slack[positions])
                buffer[positions] = max(0., float(np.quantile(r, .90)))
                fallback[positions] = False
    return probability, buffer, fallback


def select_threshold(y, p):
    """Fixed probability grid, maximize VAL F1; ties choose higher threshold."""
    grid = np.arange(1, 20, dtype=float)/20
    candidates = []
    for threshold in grid:
        pred = p >= threshold
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        score = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.
        candidates.append((score, float(threshold)))
    return max(candidates)[1]


def measurements(y, score, kind, threshold=None):
    y, score = np.asarray(y), np.asarray(score)
    n, positive = len(y), int(np.sum(y))
    output = {"n": n, "positive": positive, "negative": n-positive, "late_rate": float(np.mean(y)) if n else None}
    reason = "fewer_than_100_rows" if n < MIN_ROWS else "fewer_than_5_in_one_class" if min(positive, n-positive) < MIN_CLASS else None
    if reason:
        output.update({"status": "N/A", "reason": reason, "roc_auc": None, "pr_auc_trapezoid": None,
                       "average_precision": None, "brier_score": None, "calibration": None, "alert": None})
        return output
    output["status"] = "OK"
    if kind == "binary":
        output.update({"roc_auc": None, "pr_auc_trapezoid": None, "average_precision": None,
                       "brier_score": None, "calibration": None, "alert": s1.binary_metrics(y, score)})
    else:
        output.update(s1.ranking_metrics(y, score))
        output["alert"] = s1.binary_metrics(y, score >= threshold) if kind == "probability" else s1.binary_metrics(y, score > 0)
        output["brier_score"] = float(np.mean((score-y)**2)) if kind == "probability" else None
        output["calibration"] = s1.reliability(y, score) if kind == "probability" else None
    return output


def slices(target):
    yield "early_warning", "pooled", np.ones(len(target), dtype=bool)
    yield "predicted_on_time", "pooled", target.predicted_on_time.to_numpy()
    for column in ["algorithm", "workload_n", "deadline_design_minutes", "decision_slack_band"]:
        for value in sorted(target[column].unique(), key=str):
            yield column, str(value), target[column].eq(value).to_numpy()
    for algorithm in s1.ALGORITHMS:
        for band in sorted(target.decision_slack_band.unique()):
            yield "algorithm_slack", f"{algorithm}:{band}", (target.algorithm.eq(algorithm) & target.decision_slack_band.eq(band)).to_numpy()


def run_fold(df, fold, include_cross_policy=False):
    masks = masks_for(df, fold)
    train, val, target = (df.loc[masks[name] & ~df.already_overdue_at_decision].reset_index(drop=True) for name in ["train", "val", "test"])
    y_val, y = val.late_label.to_numpy(), target.late_label.to_numpy()
    predictions, thresholds, support, fit_specs = {}, {}, {}, {}
    global_model = fit_residual(train, [])
    for name, keys in GROUPS.items():
        model = fit_residual(train, keys) if keys else global_model
        val_p, _, _ = predict_residual(model, val)
        p, buffers, fallback = predict_residual(model, target)
        predictions[name] = p
        thresholds[name] = select_threshold(y_val, val_p)
        support[name] = {"trained_groups": len(model["groups"]), "test_global_fallback_rows": int(fallback.sum()),
                         "test_rows": len(target), "fallback_rate": float(fallback.mean())}
        fit_specs[name] = {"keys": keys, "train_rows": len(train), "minimum_group_rows": MIN_GROUP,
                           "global_q90_buffer_seconds": model["buffer"]}
        if name == "group_original":
            predictions["group_buffer"] = (target.predicted_slack_seconds.to_numpy() < buffers).astype(int)
    isotonic = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(train.predicted_slack_seconds, train.late_label)
    predictions["slack_isotonic"] = isotonic.predict(target.predicted_slack_seconds)
    thresholds["slack_isotonic"] = select_threshold(y_val, isotonic.predict(val.predicted_slack_seconds))
    predictions["slack"] = -target.predicted_slack_seconds.to_numpy()
    predictions["fixed_buffer"] = (target.predicted_slack_seconds.to_numpy() < global_model["buffer"]).astype(int)
    primary_records = []
    for axis, group, mask in slices(target):
        metrics = {}
        for name in PRIMARY:
            kind = "ranking" if name == "slack" else "binary" if name.endswith("buffer") else "probability"
            metrics[name] = measurements(y[mask], predictions[name][mask], kind, thresholds.get(name))
        primary_records.append({"axis": axis, "group": group, "models": metrics})
    # Ablations use identical train/val/test rows and minimum support, no model selection.
    feature_records = []
    for axis, group, mask in slices(target):
        if axis not in ["early_warning", "predicted_on_time", "algorithm", "decision_slack_band"]:
            continue
        feature_records.append({"axis": axis, "group": group, "models": {
            name: measurements(y[mask], p[mask], "probability", thresholds[name])
            for name, p in predictions.items() if name in GROUPS}})
    meta = {**fold,
            "counts_all_completed": {name: int(mask.sum()) for name, mask in masks.items()},
            "counts_early_warning": {"train": len(train), "val": len(val), "test": len(target)},
            "excluded_cross_block_rows": int((~np.logical_or.reduce(list(masks.values()))).sum()),
            "case_ids": {name: sorted(df.loc[mask, "case_id"].unique()) for name, mask in masks.items()},
            "thresholds": thresholds, "fit_specifications": fit_specs, "test_support": support}
    cross_policy = []
    if include_cross_policy:
        for source_algorithm in s1.ALGORITHMS:
            source_train = train.loc[train.algorithm.eq(source_algorithm)]
            source_val = val.loc[val.algorithm.eq(source_algorithm)]
            for name, keys in [("residual_global", []), ("group_original", s1.GROUP_KEYS)]:
                model = fit_residual(source_train, keys)
                p_val, _, _ = predict_residual(model, source_val)
                threshold = select_threshold(source_val.late_label.to_numpy(), p_val)
                p, _, _ = predict_residual(model, target)
                for target_algorithm in s1.ALGORITHMS:
                    for population, population_mask in [("early_warning", np.ones(len(target), bool)), ("predicted_on_time", target.predicted_on_time.to_numpy())]:
                        mask = population_mask & target.algorithm.eq(target_algorithm).to_numpy()
                        cross_policy.append({"source_algorithm": source_algorithm, "target_algorithm": target_algorithm,
                                             "population": population, "model": name, "validation_threshold": threshold,
                                             "metrics": measurements(y[mask], p[mask], "probability", threshold)})
    return {"metadata": meta, "evaluations": primary_records}, {"fold_id": fold["id"], "kind": fold["kind"], "evaluations": feature_records,
            "test_support": support, "cross_policy": cross_policy}


def summarize(primary, features):
    # Unweighted fold summaries; never pool repeated fold rows as independent data.
    summary = []
    for kind in ["demand", "traffic", "joint"]:
        for axis in ["early_warning", "predicted_on_time", "algorithm", "workload_n", "deadline_design_minutes", "decision_slack_band"]:
            groups = sorted({r["group"] for f in primary if f["metadata"]["kind"] == kind for r in f["evaluations"] if r["axis"] == axis})
            for group in groups:
                selected = [next(r for r in f["evaluations"] if r["axis"] == axis and r["group"] == group)
                            for f in primary if f["metadata"]["kind"] == kind and any(r["axis"] == axis and r["group"] == group for r in f["evaluations"])]
                for name in PRIMARY:
                    entry = {"kind": kind, "axis": axis, "group": group, "model": name, "folds": len(selected), "metrics": {}}
                    for metric in ["roc_auc", "average_precision", "pr_auc_trapezoid", "brier_score"]:
                        values = [r["models"][name][metric] for r in selected if r["models"][name][metric] is not None]
                        entry["metrics"][metric] = s1.distribution(values)
                    summary.append(entry)
    contrasts = []
    for f in features:
        for r in f["evaluations"]:
            models = r["models"]
            for name in GROUPS:
                if name == "residual_global":
                    continue
                # Addition-only models versus global isolate each feature; full-group
                # removals/additions versus original expose redundancy/sparsity effects.
                reference = "group_original" if name.startswith("original_") else "residual_global"
                a, b = models[name], models[reference]
                if a["brier_score"] is not None and b["brier_score"] is not None:
                    contrasts.append({"fold_id": f["fold_id"], "kind": f["kind"], "axis": r["axis"], "group": r["group"],
                                      "model": name, "reference": reference, "n": a["n"],
                                      "delta_brier": a["brier_score"]-b["brier_score"],
                                      "delta_roc_auc": a["roc_auc"]-b["roc_auc"],
                                      "delta_average_precision": a["average_precision"]-b["average_precision"]})
    feature_summary = []
    for (kind, axis, group, model, reference), frame in pd.DataFrame(contrasts).groupby(["kind", "axis", "group", "model", "reference"], sort=True):
        feature_summary.append({"kind": kind, "axis": axis, "group": group, "model": model, "reference": reference,
                                "folds": len(frame), "brier_better_folds": int((frame.delta_brier < -1e-12).sum()),
                                "brier_worse_folds": int((frame.delta_brier > 1e-12).sum()),
                                "delta_brier": s1.distribution(frame.delta_brier),
                                "delta_roc_auc": s1.distribution(frame.delta_roc_auc),
                                "delta_average_precision": s1.distribution(frame.delta_average_precision)})
    return summary, contrasts, feature_summary


def verify_step1(df):
    verification, schema, results = (s1.read(STEP1/name) for name in ["verification.json", "schema.json", "baseline_results.json"])
    for name, digest in verification["output_sha256"].items():
        s1.check(s1.sha(STEP1/name) == digest, f"Step 1 output changed: {name}")
    s1.check(s1.sha(ROOT/"research/late_risk_step1.py") == schema["provenance"]["research_code_sha256"], "Step 1 extraction code changed")
    s1.check(len(df) == 71722 and not df.duplicated(["case_id", "algorithm", "task_id"]).any(), "Dataset primary key/count mismatch")
    s1.check(not df.isna().any().any(), "Missing dataset values")
    s1.check(df.release_time.le(df.decision_time).all(), "Future task input")
    s1.check(df.actual_pickup_completion.gt(df.decision_time).all(), "Outcome predates decision")
    s1.check(np.array_equal(df.late_label, df.actual_pickup_completion.gt(df.deadline).astype(int)), "Label mismatch")
    s1.check(np.array_equal(df.predicted_on_time, df.predicted_slack_seconds.ge(0)), "Predicted on-time mismatch")
    s1.check(np.array_equal(df.already_overdue_at_decision, df.decision_time.ge(df.deadline)), "Overdue flag mismatch")
    reconstructed, _, exclusions = s1.extract(s1.read(ROOT/"data/simulation/final_validation/summary.json"))
    pd.testing.assert_frame_equal(reconstructed, df)
    s1.check(len(exclusions) == 278, "Unpicked exclusion count changed")
    # Refit frozen simple baselines for exact numeric verification, not retuning.
    reproduced = s1.baseline_results(df)
    s1.check(reproduced == results, "Step 1 baseline reproduction differs; do not overwrite prior results")
    regenerated_split = s1.split_manifest(df, s1.read(ROOT/"data/simulation/final_validation/summary.json"))
    s1.check(regenerated_split == s1.read(STEP1/"split_manifest.json"), "Step 1 split mismatch")
    early = df.loc[~df.already_overdue_at_decision]
    on_time = early.loc[early.predicted_on_time]
    negative = early.loc[~early.predicted_on_time]
    s1.check((len(early), len(on_time), len(negative), int(on_time.late_label.sum())) == (55620, 45624, 9996, 5226), "Reconciliation mismatch")
    s1.check(df.loc[df.predicted_on_time, "already_overdue_at_decision"].eq(False).all(), "Unexpected population overlap")
    return {
        "status": "PASS", "step1_dataset_reextracted_exactly": True, "step1_metrics_exactly_reproduced": True, "step1_splits_exactly_reproduced": True,
        "dataset_rows": len(df),
        "A_not_overdue_at_decision": {"definition": "decision < deadline", "n": len(early), "late": int(early.late_label.sum())},
        "A_negative_predicted_slack": {"definition": "A and forecast pickup > deadline", "n": len(negative), "late": int(negative.late_label.sum())},
        "B_predicted_on_time": {"definition": "forecast pickup <= deadline; in this dataset all are also A", "n": len(on_time), "late": int(on_time.late_label.sum())},
        "C_predicted_on_time_actual_late": {"definition": "B and actual pickup > deadline", "n": int(on_time.late_label.sum())},
        "chat_omission_reconciliation": "55620 = 9996 negative-slack early-warning + 45624 nonnegative-slack. Prior chat table only listed nonnegative bins; Step 1 dataset/diagnostics/metrics included all 55620.",
        "metric_impact": "None: exact reproduction matches every stored Step 1 baseline result. No prior artifact modified.",
        "schema_semantic_note": "Step 1 available_at_decision flag is implemented as input-allowlist membership; known task/shipper IDs are false there because not used as inputs, not because temporally unknowable.",
        "feature_timing_note": "Whole selected-trip plan, return duration and waiting are forecasts known before submission, not policy-dependent realized futures. Training selection remains policy-biased.",
        "no_production_input_ids": "case/algorithm/demand seed/traffic seed/daily workload are never predictors in Step 2.",
    }


def candidate_audit():
    # Source-derived design only; this is not a scorer implementation or a claim
    # of successful candidate calibration.
    return {
        "status": "AUDITED_NOT_INTEGRATED", "sources": {name: s1.sha(ROOT/name) for name in PROTECTED_SOURCES},
        "features_available_for_every_valid_candidate": [
            {"feature": "predicted_slack_seconds", "from": "SolutionScore.schedules.pickups + ctx.tasks.deadline", "recompute": "Every affected task after evaluation"},
            {"feature": "stop_position/trip_stop_count", "from": "ScheduledTrip.plan.stops", "recompute": "After insertion/removal/reordering"},
            {"feature": "trip_predicted_travel_seconds", "from": "ScheduledTrip.travel = sum(legs), including depot return", "recompute": "After schedule changes; current ctx.now route snapshot"},
            {"feature": "trip_predicted_waiting_seconds", "from": "ScheduledTrip.waiting", "recompute": "After changed ready groups, ordering or start"},
            {"feature": "visible_pending_task_count/parcels", "from": "ctx.tasks filtered PENDING and unassigned", "recompute": "Freeze per observation, do not count unreleased scenario tasks or subtract speculative reservations"},
            {"feature": "quantity/capacity/service/ready/deadline", "from": "ctx.tasks + ctx.shippers + known service rules", "recompute": "For candidate assignment and stop grouping"},
        ],
        "only_after_selection_or_execution": [
            "Engine trip_id/assigned_trip as committed identifiers; use temporary candidate identity only for cache/audit",
            "actual pickup/arrival/service completion, realized future travel and final U/L/T: labels only, forbidden features",
        ],
        "needs_new_instrumentation_not_new_future_information": [
            "Full observation cutoff/event-order ID and evaluator commitment identity",
            "Complete candidate plans plus per-task feature values and valid schedule identity",
            "Route edge/OOD aggregates: obtainable through predicted RoutingService but SolutionEvaluator.route_seconds caches only total seconds; add a future adapter/cache if approved",
            "Logging candidate support/fallback flags and inference cost; no runtime integration in Step 2",
        ],
        "route_uncertainty_proxies": {"step1_available": False,
            "reason": "Step 1 stores no edge-level OOD/route aggregates; no safe estimate of incremental value can be computed from this dataset alone.",
            "possible_future_source": "PlanningAPI.estimate_route returns predicted selected_edges/support_warning_summary; aggregate at ctx.now without V2 queries",
            "limitations": "OOD flags are support diagnostics, not calibrated ETA variance or probability"},
        "changes_requiring_full_re_evaluation": [
            "Changing stop order changes cumulative ETA, service and waiting for downstream tasks",
            "Changing a task's shipper changes capacity/start/preceding committed-trip availability",
            "Moving/adding tentative trips changes same-shipper sequential starts and subsequent schedules",
            "Recompute from a fresh shared evaluator result; never reuse selected-plan outcome or cached features under stale plan identity",
        ],
        "scope_mismatch": {
            "training": "Idle empty depot shipper, first trip starts now, immutable after submission",
            "alns_candidates": "May include later tentative trips, busy-shipper forecasts, unserved pool and changing assignment/order",
            "restriction_recommended": "Initially score only valid due-now trips for idle empty depot shippers; future tentative trips return unsupported_scope, not a fabricated calibrated probability",
            "selected_vs_candidate": "Availability of features does not establish conditional-probability transport to candidates. No counterfactual labels are present.",
        },
        "minimal_proposed_interface": {
            "name": "score_risk(observable_context, validated_solution, risk_version) -> task_scores",
            "input_context": ["observation_cutoff", "released task attributes", "shipper states/capacities", "known immutable commitments"],
            "input_candidate": ["canonical plan identity", "ScheduledTrip start/plan/legs/pickups/waiting/quantity/unloaded", "graph/model/snapshot identities for reproducibility"],
            "output_per_task": ["task_id", "candidate_id", "probability or null", "support/fallback flags", "unsupported_scope reason", "risk_version"],
            "rules": ["Read-only pure scoring; no Engine/Traffic object", "Reject stale/invalid/unreleased inputs",
                      "No changes to commitments, evaluator objective U/L/T or feasibility",
                      "Risk predicts per-task deadline exceedance, not expected lateness seconds or whole-plan failure probability",
                      "Cache by observable context + entire canonical plan/start/snapshot + risk version, not just task/shipper",
                      "Hash model/feature schema, deterministic grouping, count inference calls and latency separately"],
            "implementation_status": "Proposal only; no production interface created",
        },
        "next_evidence_needed": [
            "Small prespecified sample of immediate valid alternative trips, including rejected candidates, with feature support audit",
            "If candidate outcome calibration is claimed, bounded counterfactual branches from the exact same predecision state under the same traffic world",
            "Choose candidates without future traffic, never attach the selected plan's label to an alternative",
            "Keep branches with their source scenario/seed/state group and distinguish pairwise candidate ranking from deployment benefit",
            "Do not mass-generate branches or optimize dispatch in this step",
        ],
        "scientific_decision": "CONDITIONAL GO for bounded candidate applicability/label study; no evidence yet mandates complex Late Risk ML or production scoring",
    }


def import_guard():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(n.name for n in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    s1.check(not any(x.startswith(("simulation", "backend", "ml", "lightgbm", "xgboost")) for x in imports), "Forbidden production/model import")
    return imports


def main():
    s1.check(not OUTPUT.exists(), "Refuse to overwrite Step 2 artifacts")
    imports = import_guard()
    schema = s1.read(STEP1/"schema.json")
    protected = dict(schema["provenance"]["protected_input_sha256"])
    protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in STEP1.iterdir() if p.is_file()})
    protected.update({name: s1.sha(ROOT/name) for name in PROTECTED_SOURCES})
    s1.check(all(s1.sha(ROOT/name) == digest for name, digest in protected.items()), "Protected inputs differ before analysis")
    df = pd.read_parquet(STEP1/"dataset.parquet")
    reconciliation = verify_step1(df)
    df = add_bands(df)
    primary, features = [], []
    for i, fold in enumerate(folds(), 1):
        diagonal_joint = fold["kind"] == "joint" and (fold["groups"]["test"]["demand"][0]-11001 == fold["groups"]["test"]["traffic"][0]-7301)
        a, b = run_fold(df, fold, include_cross_policy=diagonal_joint)
        primary.append(a); features.append(b)
        print(f"Fold {i}/35 complete: {fold['id']}", flush=True)
    fold_summary, contrasts, feature_summary = summarize(primary, features)
    protocol = {"scope": "Historical development; folds overlap in TRAIN and are not independent replications or unseen final tests",
                "fit_population": "Selected completed tasks with decision < deadline only",
                "folds": "5 held-out demand, 5 held-out traffic, 25 jointly held-out demand/traffic blocks",
                "joint_cross_cells": "Only TRAIN 3x3, VAL 1x1 and TEST 1x1 retained; all other seed crosses excluded per fold",
                "validation": "Previous seed index (cyclic); no TEST tuning, no refit using VAL",
                "alert_threshold": "For probability models select max VAL F1 over 0.05..0.95 in steps of .05; tie -> higher threshold. Fixed on all TEST subgroups.",
                "binary_thresholds": "slack < 0; fixed/group safety buffer = TRAIN q90 floored at zero",
                "minimum_metric_support": {"rows": MIN_ROWS, "each_class": MIN_CLASS, "otherwise": "N/A; retain counts, do not invent metrics"},
                "minimum_residual_group_rows": MIN_GROUP,
                "waiting_bins_seconds": "none (<1e-7), positive <300, >=300", "released_pending_count_bins": "1..9, 10..29, >=30",
                "slack_bins_seconds": "negative, [0,300), [300,600), [600,900), [900,1800), >=1800",
                "metrics": "ROC-AUC, trapezoidal PR-AUC, Average Precision, Brier, 10-bin reliability/ECE, alert precision/recall/confusion",
                "fold_summary": "Unweighted mean/std/quantiles across folds; descriptive variation, no independent-task CI",
                "safety": "No simulator, routing, traffic queries, counterfactual generation, complex classifier or production integration"}
    code_hash = s1.sha(Path(__file__))
    provenance = {"research_code_sha256": code_hash, "step1_artifact_sha256": {p.name: s1.sha(p) for p in STEP1.iterdir() if p.is_file()}}
    stability = {"status": "PASS", "provenance": provenance, "step1_reconciliation": reconciliation,
                 "protocol": protocol, "folds": primary, "fold_summaries": fold_summary}
    diagnostic = {"status": "PASS", "provenance": provenance, "protocol": protocol, "group_models": GROUPS,
                  "folds": features, "paired_feature_contrasts": contrasts, "contrast_summaries": feature_summary,
                  "interpretation": ["Position/count/travel overlap structurally; individual additions and removals do not establish causation",
                                     "All groups use minimum 200 TRAIN rows and global fallback; added dimensions can worsen support",
                                     "Waiting is a known whole-trip forecast, not actual future waiting; later-stop waiting may follow target pickup and is a plan descriptor, not causal past exposure",
                                     "Workload input is visible pending count at dispatch, not final n",
                                     "Cross-policy audit uses disjoint joint seed blocks but does not remove policy selection bias",
                                     "No route uncertainty feature is present in Step 1; unavailable contribution is not reported as zero"]}
    candidate = candidate_audit()
    candidate["provenance"] = provenance
    s1.check(all(s1.sha(ROOT/name) == digest for name, digest in protected.items()), "Protected input modified")
    OUTPUT.mkdir(parents=True)
    for name, value in [("stability_results.json", stability), ("feature_diagnostics.json", diagnostic), ("candidate_applicability.json", candidate)]:
        s1.write(OUTPUT/name, value)
    s1.write(OUTPUT/"verification.json", {
        "status": "PASS", "provenance": provenance, "fold_counts": dict(Counter(x["metadata"]["kind"] for x in primary)),
        "protected_input_sha256": protected, "checks": {
            "step1_output_hashes_unchanged": True, "step1_metrics_reproduced_exactly": True, "step1_split_reproduced_exactly": True,
            "missing_9996_reconciled_no_metric_change": True, "claimed_holdout_axes_disjoint": True,
            "same_case_policies_together": True, "residuals_and_isotonic_fit_train_only": True,
            "probability_alert_thresholds_selected_val_only": True, "no_test_feature_or_parameter_selection": True,
            "no_forbidden_predictor_identity_seeds_daily_workload": True, "low_support_metrics_null": True,
            "production_step1_and_history_unchanged": True, "no_candidate_outcomes_created": True,
        }, "import_audit": imports, "output_sha256": {p.name: s1.sha(p) for p in OUTPUT.iterdir() if p.is_file()},
        "scope": "Research audit complete, no claim of candidate calibration or dispatch improvement; Step 3 not started"})
    print(json.dumps({"status": "PASS", "folds": len(primary), "output": OUTPUT.relative_to(ROOT).as_posix()}), flush=True)


if __name__ == "__main__":
    main()
