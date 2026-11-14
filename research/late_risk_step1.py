"""Extract selected-trip data and simple diagnostics without running simulation.

Run: .venv/Scripts/python.exe -B -m research.late_risk_step1
Output is restricted to data/late_risk/phase10_step1 (six artifacts).
No Engine, routing, traffic or production ML modules are imported or executed.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    auc,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/simulation/final_validation"
OUTPUT = ROOT / "data/late_risk/phase10_step1"
ALGORITHMS = ("greedy", "alns")
EXPECTED = {
    "greedy": {"completed": 35751, "late": 16603, "false_on_time": 2691, "unpicked": 249},
    "alns": {"completed": 35971, "late": 14432, "false_on_time": 2535, "unpicked": 29},
}
# Declared before fitting/evaluation; no outcome-based seed or threshold selection.
BLOCKS = {
    "train": {"demand": [11001, 11002, 11003], "traffic": [7301, 7302, 7303]},
    "val": {"demand": [11004], "traffic": [7304]},
    "test": {"demand": [11005], "traffic": [7305]},
}
BUFFER_QUANTILE = 0.90
MIN_GROUP_ROWS = 200
GROUP_KEYS = ["stop_position_band", "trip_stop_count_band", "trip_predicted_travel_band"]
TIME_COLUMNS = ["decision_time", "release_time", "ready_time", "deadline", "horizon",
                "predicted_pickup_completion", "actual_pickup_completion"]
QUANTILES = [0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]

# Every dataset column has an explicit role. Only observable_feature may be input.
# Metadata n/deadline design/seeds/IDs remain audit or stratification fields.
FIELDS = {
    "case_id": ("metadata", "Historical paired case ID; not a predictive input.", "summary.case_id"),
    "algorithm": ("stratification", "Logging policy: greedy or alns; not used by fitted baselines.", "run key"),
    "task_id": ("identifier", "Task ID scoped to a case and algorithm.", "decision.task_ids"),
    "trip_id": ("identifier", "Committed trip ID scoped to a run.", "decision.trip_id"),
    "shipper_id": ("identifier", "Assigned shipper ID; retained for audit, not fitted.", "decision.shipper_id"),
    "decision_time": ("observable_feature", "UTC instant at submission; before execution.", "decision.now"),
    "release_time": ("observable_feature", "Known release instant, UTC.", "scenario task.release_time"),
    "deadline": ("observable_feature", "Known pickup-completion deadline, UTC.", "scenario task.deadline"),
    "ready_time": ("observable_feature", "Known ready instant, UTC, per current planner contract.", "scenario task.ready_time"),
    "horizon": ("metadata", "Fixed observation end, UTC; not used by baselines.", "scenario.horizon"),
    "predicted_pickup_completion": ("observable_feature", "Original forecast at submission, UTC; never refreshed using outcomes.", "decision.predicted_pickup_completions[task_id]"),
    "actual_pickup_completion": ("outcome_only", "Observed completion instant, UTC; never an input.", "simulation.state.tasks.pickup_completed_at; verified against trip stop and event"),
    "predicted_slack_seconds": ("observable_feature", "deadline minus predicted pickup completion, seconds; zero means predicted on time.", "deadline - predicted_pickup_completion"),
    "forecast_error_seconds": ("outcome_only", "Actual minus forecast completion, seconds, signed; never an input.", "actual_pickup_completion - predicted_pickup_completion"),
    "late_label": ("label", "1 iff observed pickup completion > deadline; equality is on time.", "actual_pickup_completion > deadline"),
    "already_overdue_at_decision": ("observable_feature", "decision_time >= deadline; separated from early warning.", "decision_time >= deadline"),
    "predicted_on_time": ("observable_feature", "Forecast completion <= deadline.", "predicted_slack_seconds >= 0"),
    "shop_id": ("observable_feature", "Selected task shop; categorical, not used by fitted baselines.", "scenario task.shop_id"),
    "task_quantity": ("observable_feature", "Number of parcels in this indivisible task.", "scenario task.quantity"),
    "stop_position": ("observable_feature", "One-based position in committed pickup stops; depot excluded.", "decision.stops ordering"),
    "trip_total_parcels": ("observable_feature", "Sum of parcels over the entire committed trip.", "decision.quantity; verified by task sums"),
    "trip_stop_count": ("observable_feature", "Number of committed pickup stops, not distinct shops.", "len(decision.stops)"),
    "trip_predicted_travel_seconds": ("observable_feature", "Original whole-trip travel forecast including return; not actual travel or distance.", "decision.predicted_travel_seconds"),
    "trip_predicted_waiting_seconds": ("observable_feature", "Original whole-trip forecast waiting time, seconds.", "decision.predicted_waiting_seconds"),
    "shipper_capacity": ("observable_feature", "Known capacity in parcels.", "scenario.shippers.capacity"),
    "trip_remaining_capacity": ("observable_feature", "Capacity minus whole committed trip quantity, parcels.", "shipper_capacity - trip_total_parcels"),
    "stop_task_count": ("observable_feature", "Tasks grouped at the same committed stop.", "len(stop.task_ids)"),
    "stop_total_parcels": ("observable_feature", "Total parcels at this stop.", "sum selected stop task quantities"),
    "stop_service_seconds": ("observable_feature", "Deterministic pickup duration at this stop.", "scenario.service pickup_base + pickup_per_parcel * stop_total_parcels"),
    "prefix_service_seconds": ("observable_feature", "Sum of pickup service durations through this stop, including current stop.", "committed stop prefix and known service constants"),
    "stop_ready_seconds_from_decision": ("observable_feature", "Latest known ready time in stop minus decision time, signed seconds.", "max ready_time over selected stop tasks - decision_time"),
    "predicted_pickup_seconds_from_decision": ("observable_feature", "Forecast pickup completion minus decision time, seconds.", "predicted_pickup_completion - decision_time"),
    "deadline_seconds_from_decision": ("observable_feature", "Deadline minus decision time, signed seconds.", "deadline - decision_time"),
    "ready_seconds_from_decision": ("observable_feature", "Task ready time minus decision time, signed seconds.", "ready_time - decision_time"),
    "decision_hour_local": ("observable_feature", "Integer New York hour of decision.", "decision_time converted to America/New_York"),
    "visible_pending_task_count": ("observable_feature", "Pending IDs in the dispatch snapshot before batch submissions; not refreshed between same-dispatch shippers and not total daily demand.", "decision.visible_pending_task_ids"),
    "visible_pending_parcels": ("observable_feature", "Parcels of visible pending tasks; each source release is checked.", "sum quantities restricted to decision.visible_pending_task_ids"),
    "workload_n": ("stratification", "Ex-post scenario total n; forbidden as predictive input.", "summary.tasks"),
    "deadline_design_minutes": ("stratification", "Exogenous deadline design cell; not used as predictive input.", "summary.deadline_minutes"),
    "demand_seed": ("split_metadata", "Demand family grouping; forbidden as predictive input.", "summary.demand_seed"),
    "traffic_seed": ("split_metadata", "Shared synthetic world grouping; forbidden as predictive input.", "summary.traffic_seed"),
    "paired_group_id": ("dependence_metadata", "Same case across logging policies.", "case_id"),
    "task_lineage_id": ("dependence_metadata", "Shared demand seed/task ID across workload prefixes, deadlines, traffic, policies.", "demand_seed + task_id"),
    "stop_group_id": ("dependence_metadata", "Shared completion event within case/policy/trip/stop.", "case_id + algorithm + trip_id + stop_position"),
    "split": ("split_metadata", "train/val/test/excluded_cross_block per prespecified blocks.", "demand_seed and traffic_seed"),
    "slack_bin": ("observable_feature", "Fixed second boundaries; analysis and reliability, not outcome-selected.", "predicted_slack_seconds"),
    "stop_position_band": ("observable_feature", "Position 1, 2 or 3+; conditional baseline group.", "stop_position"),
    "trip_stop_count_band": ("observable_feature", "Stop count 1, 2 or 3+; conditional baseline group.", "trip_stop_count"),
    "trip_predicted_travel_band": ("observable_feature", "Whole-trip forecast travel: <600, 600..<1200, >=1200 seconds.", "trip_predicted_travel_seconds"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    # Strict JSON: undefined metrics are null, never NaN/Infinity.
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def instant(value):
    result = datetime.fromisoformat(value)
    check(result.tzinfo is not None, "Naive historical datetime")
    return result


def split_for(demand, traffic):
    for name, block in BLOCKS.items():
        if demand in block["demand"] and traffic in block["traffic"]:
            return name
    return "excluded_cross_block"


def group_band(value):
    return str(value) if value < 3 else "3+"


def extract(summary):
    records, counts, source_hashes, exclusions = [], {a: Counter() for a in ALGORITHMS}, {}, []
    for row in sorted(summary["pairs"], key=lambda x: x["case_id"]):
        path = ROOT / row["path"]
        digest = sha(path)
        check(digest == row["artifact_sha256"], f"Historical artifact changed: {path}")
        source_hashes[row["path"]] = digest
        document = read(path)
        scenario = document["scenario"]
        definitions = {x["task_id"]: x for x in scenario["tasks"]}
        capacities = {s["shipper_id"]: s["capacity"] for s in scenario["shippers"]}
        horizon = instant(scenario["horizon"])
        service = scenario["service"]
        for algorithm in ALGORITHMS:
            run = document[algorithm]
            tasks = {x["task_id"]: x for x in run["simulation"]["state"]["tasks"]}
            trips = {x["trip_id"]: x for x in run["simulation"]["trips"]}
            events = {}
            for event in run["simulation"]["events"]:
                if event["event"] == "PICKUP_COMPLETED":
                    for tid in event["task_ids"]:
                        check(tid not in events, "Duplicate observed pickup event")
                        events[tid] = (event["trip_id"], event["shipper_id"], instant(event["time"]))
            seen = set()
            for decision in run["decisions"]:
                now = instant(decision["now"])
                trip = trips[decision["trip_id"]]
                check(trip["shipper_id"] == decision["shipper_id"], "Shipper mismatch")
                check(instant(trip["started_at"]) == now, "Committed trip does not start at decision")
                check(len(trip["stops"]) == len(decision["stops"]), "Committed stop count changed")
                flat = [tid for stop in decision["stops"] for tid in stop["task_ids"]]
                check(len(flat) == len(set(flat)) and set(flat) == set(decision["task_ids"]), "Decision task mismatch")
                check(set(flat) == set(decision["predicted_pickup_completions"]), "Forecast join mismatch")
                q = sum(definitions[tid]["quantity"] for tid in flat)
                capacity = capacities[decision["shipper_id"]]
                check(q == decision["quantity"] and q <= capacity, "Capacity or quantity mismatch")
                visible = decision["visible_pending_task_ids"]
                check(set(flat) <= set(visible), "Assigned task not in visible pending set")
                check(len(visible) == len(set(visible)), "Duplicate visible pending ID")
                for tid in visible:
                    check(instant(definitions[tid]["release_time"]) <= now, "Unreleased visible task")
                visible_q = sum(definitions[tid]["quantity"] for tid in visible)
                prefix_service = 0
                for position, (stop, observed_stop) in enumerate(zip(decision["stops"], trip["stops"]), 1):
                    check(stop["location_id"] == observed_stop["location_id"] and stop["task_ids"] == observed_stop["task_ids"], "Committed stops changed")
                    stop_q = sum(definitions[tid]["quantity"] for tid in stop["task_ids"])
                    stop_service = service["pickup_base_seconds"] + service["pickup_per_parcel_seconds"] * stop_q
                    prefix_service += stop_service
                    stop_ready = max(instant(definitions[tid]["ready_time"]) for tid in stop["task_ids"])
                    for tid in stop["task_ids"]:
                        check(tid not in seen, "Duplicate case/algorithm/task assignment")
                        seen.add(tid)
                        task, original = tasks[tid], definitions[tid]
                        for key in ["quantity", "shop_id", "release_time", "ready_time", "deadline"]:
                            check(task[key] == original[key], f"Task definition changed: {key}")
                        check(task["assigned_trip"] == decision["trip_id"], "Final task/trip join mismatch")
                        check(original["shop_id"] == stop["location_id"], "Task/shop mismatch")
                        check(task["pickup_completed_at"] is not None, "Selected task lacks observed completion; source findings changed, stop")
                        actual = instant(task["pickup_completed_at"])
                        predicted = instant(decision["predicted_pickup_completions"][tid])
                        deadline, ready, release = (instant(original[k]) for k in ["deadline", "ready_time", "release_time"])
                        check(release <= now < actual <= horizon and actual >= ready, "Invalid decision/outcome timeline")
                        check(predicted > now and predicted <= horizon, "Invalid original pickup forecast")
                        check(instant(observed_stop["service_end_time"]) == actual, "Trip stop/actual completion mismatch")
                        check(events[tid] == (decision["trip_id"], decision["shipper_id"], actual), "Event/outcome join mismatch")
                        late = int(actual > deadline)
                        slack = (deadline - predicted).total_seconds()
                        counter = counts[algorithm]
                        counter["completed"] += 1
                        counter["late"] += late
                        counter["false_on_time"] += int(slack >= 0 and late)
                        records.append({
                            "case_id": row["case_id"], "algorithm": algorithm, "task_id": tid,
                            "trip_id": decision["trip_id"], "shipper_id": decision["shipper_id"],
                            "decision_time": now, "release_time": release, "deadline": deadline,
                            "ready_time": ready, "horizon": horizon,
                            "predicted_pickup_completion": predicted, "actual_pickup_completion": actual,
                            "predicted_slack_seconds": slack, "forecast_error_seconds": (actual-predicted).total_seconds(),
                            "late_label": late, "already_overdue_at_decision": now >= deadline,
                            "predicted_on_time": slack >= 0, "shop_id": original["shop_id"],
                            "task_quantity": original["quantity"], "stop_position": position,
                            "trip_total_parcels": q, "trip_stop_count": len(decision["stops"]),
                            "trip_predicted_travel_seconds": decision["predicted_travel_seconds"],
                            "trip_predicted_waiting_seconds": decision["predicted_waiting_seconds"],
                            "shipper_capacity": capacity, "trip_remaining_capacity": capacity-q,
                            "stop_task_count": len(stop["task_ids"]), "stop_total_parcels": stop_q,
                            "stop_service_seconds": stop_service, "prefix_service_seconds": prefix_service,
                            "stop_ready_seconds_from_decision": (stop_ready-now).total_seconds(),
                            "predicted_pickup_seconds_from_decision": (predicted-now).total_seconds(),
                            "deadline_seconds_from_decision": (deadline-now).total_seconds(),
                            "ready_seconds_from_decision": (ready-now).total_seconds(),
                            "decision_hour_local": now.hour,
                            "visible_pending_task_count": len(visible), "visible_pending_parcels": visible_q,
                            "workload_n": row["tasks"], "deadline_design_minutes": row["deadline_minutes"],
                            "demand_seed": row["demand_seed"], "traffic_seed": row["traffic_seed"],
                            "paired_group_id": row["case_id"], "task_lineage_id": f"g{row['demand_seed']}:{tid}",
                            "stop_group_id": f"{row['case_id']}:{algorithm}:{decision['trip_id']}:{position}",
                            "split": split_for(row["demand_seed"], row["traffic_seed"]),
                            "stop_position_band": group_band(position),
                            "trip_stop_count_band": group_band(len(decision["stops"])),
                            "trip_predicted_travel_band": travel_band(decision["predicted_travel_seconds"]),
                        })
            for tid, task in tasks.items():
                if task["pickup_completed_at"] is None:
                    check(tid not in seen and task["assigned_trip"] is None, "Unpicked selected task: findings changed")
                    counts[algorithm]["unpicked"] += 1
                    exclusions.append({"case_id": row["case_id"], "algorithm": algorithm, "task_id": tid,
                                       "reason": "unpicked_unassigned_no_executed_candidate_label"})
                else:
                    check(tid in seen, "Completed task without committed decision")
            check(set(events) == seen, "Pickup event/assignment universe mismatch")
    check({a: dict(c) for a, c in counts.items()} == EXPECTED, "Phase 9 source counts mismatch: stop")
    df = pd.DataFrame.from_records(records)
    for name in TIME_COLUMNS:
        df[name] = pd.to_datetime(df[name], utc=True)
    df["slack_bin"] = pd.cut(df.predicted_slack_seconds,
        [-np.inf, -1800, -600, 0, 300, 600, 900, 1800, np.inf],
        labels=["<-1800", "[-1800,-600)", "[-600,0)", "[0,300)", "[300,600)", "[600,900)", "[900,1800)", ">=1800"],
        right=False).astype(str)
    df = df.sort_values(["case_id", "algorithm", "trip_id", "stop_position", "task_id"]).reset_index(drop=True)
    check(set(df.columns) == set(FIELDS), "Undocumented dataset column")
    check(not df.duplicated(["case_id", "algorithm", "task_id"]).any(), "Duplicate dataset primary key")
    check(not df.isna().any().any(), "Missing selected-trip values")
    check(df.loc[df.already_overdue_at_decision, "late_label"].eq(1).all(), "Overdue flag not deterministic in selected-trip data")
    check(np.array_equal(df.late_label, (df.forecast_error_seconds > df.predicted_slack_seconds).astype(int)), "Residual/slack label identity failed")
    return df, source_hashes, exclusions


def travel_band(seconds):
    return "<600" if seconds < 600 else "[600,1200)" if seconds < 1200 else ">=1200"


def distribution(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0, "mean": None, "std": None, "quantiles": None}
    return {"n": len(a), "mean": float(np.mean(a)), "std": float(np.std(a)),
            "quantiles": {f"p{q*100:g}": float(np.quantile(a, q)) for q in QUANTILES}}


def describe(frame):
    n = len(frame)
    return {"n": n, "late": int(frame.late_label.sum()),
            "late_prevalence": float(frame.late_label.mean()) if n else None,
            "already_overdue": int(frame.already_overdue_at_decision.sum()),
            "predicted_on_time": int(frame.predicted_on_time.sum()),
            "predicted_on_time_actual_late": int((frame.predicted_on_time & frame.late_label.eq(1)).sum()),
            "forecast_error_seconds": distribution(frame.forecast_error_seconds),
            "predicted_slack_seconds": distribution(frame.predicted_slack_seconds)}


def grouped_describe(df, keys):
    result = []
    for key, frame in df.groupby(keys, observed=True, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        result.append({"group": {k: v.item() if isinstance(v, np.generic) else v for k, v in zip(keys, key)}, **describe(frame)})
    return result


def diagnostics(df, exclusions):
    early = df.loc[~df.already_overdue_at_decision]
    outliers = {}
    for algorithm in ALGORITHMS:
        x = df.loc[df.algorithm.eq(algorithm), "forecast_error_seconds"]
        q1, q3 = x.quantile([.25, .75]); iqr = q3-q1
        outliers[algorithm] = {"iqr_lower_seconds": float(q1-1.5*iqr), "iqr_upper_seconds": float(q3+1.5*iqr),
                              "outside_iqr_fences": int(((x < q1-1.5*iqr) | (x > q3+1.5*iqr)).sum()),
                              "action": "Retained all finite verified observations; fences are descriptive, not a cleaning rule."}
    time_info = {}
    for name in ["decision_time", "actual_pickup_completion"]:
        local = df[name].dt.tz_convert("America/New_York")
        time_info[name] = {"min_local": local.min().isoformat(), "max_local": local.max().isoformat(),
                           "counts_by_local_hour_and_algorithm": [
                               {"algorithm": alg, "hour": int(hour), "n": int(count)}
                               for (alg, hour), count in df.groupby([df.algorithm, local.dt.hour]).size().items()]}
    return {
        "status": "PASS", "row_count": len(df), "unit": "Selected Task at committed-trip submission",
        "population_all_completed": describe(df), "population_early_warning": describe(early),
        "population_predicted_on_time_actual_late": describe(df.loc[df.predicted_on_time & df.late_label.eq(1)]),
        "by_algorithm": grouped_describe(df, ["algorithm"]),
        "early_warning_by_algorithm": grouped_describe(early, ["algorithm"]),
        "by_workload_deadline_algorithm": grouped_describe(df, ["workload_n", "deadline_design_minutes", "algorithm"]),
        "early_warning_by_workload_deadline_algorithm": grouped_describe(early, ["workload_n", "deadline_design_minutes", "algorithm"]),
        "by_slack_algorithm": grouped_describe(df, ["slack_bin", "algorithm"]),
        "early_warning_by_slack_algorithm": grouped_describe(early, ["slack_bin", "algorithm"]),
        "by_stop_and_trip_length_algorithm": grouped_describe(df, ["stop_position_band", "trip_predicted_travel_band", "algorithm"]),
        "by_split_algorithm": grouped_describe(df, ["split", "algorithm"]),
        "missing_values": {c: int(x) for c, x in df.isna().sum().items()},
        "nonfinite_numeric_values": {c: int((~np.isfinite(df[c].to_numpy(dtype=float))).sum()) for c in df.select_dtypes(include="number")},
        "outliers": outliers, "time_distributions": time_info,
        "excluded_unpicked": {"n": len(exclusions), "by_algorithm": dict(Counter(r["algorithm"] for r in exclusions)),
                              "reason": "All unpicked tasks are unassigned; no selected candidate outcome. Not labeled late.", "tasks": exclusions},
        "scope": "Descriptive correlated historical data; no independent-row confidence interval or optimization benefit claim.",
    }


def split_manifest(df, summary):
    cases = [{"case_id": r["case_id"], "demand_seed": r["demand_seed"], "traffic_seed": r["traffic_seed"],
              "workload_n": r["tasks"], "deadline_minutes": r["deadline_minutes"],
              "split": split_for(r["demand_seed"], r["traffic_seed"])} for r in summary["pairs"]]
    for key in ["demand", "traffic"]:
        check(not (set(BLOCKS["train"][key]) & set(BLOCKS["val"][key]) or
                   set(BLOCKS["train"][key]) & set(BLOCKS["test"][key]) or
                   set(BLOCKS["val"][key]) & set(BLOCKS["test"][key])), "Overlapping held-out seed axes")
    for key in ["case_id", "task_lineage_id"]:
        included = df.loc[df.split.ne("excluded_cross_block")]
        check(included.groupby(key).split.nunique().le(1).all(), f"Dependent {key} crosses split")
    return {"status": "PASS", "purpose": "Historical development only, not untouched final evaluation",
            "blocks_fixed_before_baseline_evaluation": BLOCKS,
            "cross_blocks": "Excluded from fitting, calibration and held-out metrics; retained in descriptive analysis only.",
            "case_counts": dict(Counter(r["split"] for r in cases)),
            "row_counts": {str(k): int(v) for k, v in df.groupby("split").size().items()},
            "early_warning_row_counts": {str(k): int(v) for k, v in df.loc[~df.already_overdue_at_decision].groupby("split").size().items()},
            "cases": cases,
            "dependence": ["Both algorithms of a case stay together", "All shared task prefixes and deadline variants stay with demand family",
                           "Traffic seed denotes a shared absolute-time world", "Tasks at the same stop share completion", "Rows are not IID"],
            "limitations": ["Only five demand seeds and five traffic seeds", "VAL and TEST each have one demand/traffic seed pair and 12 correlated design cells",
                            "No independent-case significance or confidence claims", "Previously inspected 300 cases cannot become an unseen final test",
                            "Future confirmation requires new locked demand and traffic families",
                            "Demand-only holdout would retain shared traffic; traffic-only holdout would retain shared demand. Neither is joint generalization."]}


def residual_probability(residuals, slack):
    # Strict > agrees with the label at equality; no made-up probabilities for flags.
    sorted_residuals = np.sort(np.asarray(residuals, dtype=float))
    return (len(sorted_residuals)-np.searchsorted(sorted_residuals, np.asarray(slack), side="right"))/len(sorted_residuals)


def binary_metrics(y, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    def divide(a, b):
        return float(a/b) if b else None
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": divide(tp, tp+fp), "recall": divide(tp, tp+fn),
            "specificity": divide(tn, tn+fp), "f1": divide(2*tp, 2*tp+fp+fn),
            "alert_rate": float(np.mean(prediction)) if len(y) else None}


def ranking_metrics(y, score):
    if len(np.unique(y)) < 2:
        return {"roc_auc": None, "pr_auc_trapezoid": None, "average_precision": None,
                "undefined_reason": "Subgroup lacks one class"}
    precision, recall, _ = precision_recall_curve(y, score)
    return {"roc_auc": float(roc_auc_score(y, score)), "pr_auc_trapezoid": float(auc(recall, precision)),
            "average_precision": float(average_precision_score(y, score))}


def reliability(y, probabilities):
    # Fixed equal-width bins. Probability 1 is included in the last bin.
    assignments = np.minimum((np.asarray(probabilities)*10).astype(int), 9)
    bins, ece = [], 0.
    for i in range(10):
        mask = assignments == i
        n = int(mask.sum())
        mean_p = float(np.mean(probabilities[mask])) if n else None
        rate = float(np.mean(y[mask])) if n else None
        if n:
            ece += n/len(y)*abs(mean_p-rate)
        bins.append({"lower": i/10, "upper": (i+1)/10, "upper_inclusive": i == 9,
                     "n": n, "mean_probability": mean_p, "late_rate": rate})
    return {"fixed_bins": bins, "ece_10": float(ece)}


def baseline_results(df):
    train = df.loc[df.split.eq("train") & ~df.already_overdue_at_decision]
    check(len(train) > MIN_GROUP_ROWS and train.late_label.nunique() == 2, "Insufficient TRAIN early-warning observations")
    residuals = train.forecast_error_seconds.to_numpy()
    buffer = max(0., float(np.quantile(residuals, BUFFER_QUANTILE)))
    grouped, group_parameters = {}, []
    for key, frame in train.groupby(GROUP_KEYS, sort=True):
        if len(frame) >= MIN_GROUP_ROWS:
            grouped[key] = frame.forecast_error_seconds.to_numpy()
        group_parameters.append({"group": dict(zip(GROUP_KEYS, key)), "train_n": len(frame),
                                 "uses_global_fallback": len(frame) < MIN_GROUP_ROWS,
                                 "buffer_seconds": max(0., float(np.quantile(grouped.get(key, residuals), BUFFER_QUANTILE)))})
    isotonic = IsotonicRegression(increasing=False, out_of_bounds="clip")
    isotonic.fit(train.predicted_slack_seconds.to_numpy(), train.late_label.to_numpy())
    # No VAL/TEST tuning. All alternatives and thresholds are prespecified.
    names = {
        "predicted_slack": {"type": "ranking", "features": ["predicted_slack_seconds"], "score": "-slack; binary alert at slack < 0"},
        "deterministic_overdue": {"type": "binary", "features": ["already_overdue_at_decision"], "rule": "decision >= deadline"},
        "fixed_safety_buffer": {"type": "binary", "features": ["predicted_slack_seconds"], "rule": "slack < TRAIN residual q90 floored at zero, OR already overdue"},
        "group_safety_buffer": {"type": "binary", "features": ["predicted_slack_seconds", *GROUP_KEYS], "rule": "Same alert rule with group TRAIN q90; global fallback"},
        "empirical_residual_exceedance": {"type": "probability", "features": ["predicted_slack_seconds"], "rule": "TRAIN P(error > slack); already overdue -> 1"},
        "group_residual_exceedance": {"type": "probability", "features": ["predicted_slack_seconds", *GROUP_KEYS], "rule": "Group TRAIN P(error > slack), global fallback; already overdue -> 1"},
        "slack_only_isotonic": {"type": "probability", "features": ["predicted_slack_seconds"], "rule": "TRAIN one-dimensional non-increasing calibration; already overdue -> 1"},
    }
    allowed = {c for c, spec in FIELDS.items() if spec[0] == "observable_feature"}
    check(all(set(spec["features"]) <= allowed for spec in names.values()), "Baseline uses forbidden input")
    evaluations, contrasts = {}, []
    for split in ["val", "test"]:
        target = df.loc[df.split.eq(split)]
        check(len(target) > 0, "Empty held-out block")
        slack = target.predicted_slack_seconds.to_numpy()
        overdue = target.already_overdue_at_decision.to_numpy()
        group_buffers = np.full(len(target), buffer)
        group_probability = residual_probability(residuals, slack)
        target_keys = target[GROUP_KEYS].reset_index(drop=True)
        for key, positions in target_keys.groupby(GROUP_KEYS, sort=True).indices.items():
            source = grouped.get(key, residuals)
            group_buffers[positions] = max(0., float(np.quantile(source, BUFFER_QUANTILE)))
            group_probability[positions] = residual_probability(source, slack[positions])
        predictions = {
            "predicted_slack": -slack,
            "deterministic_overdue": overdue.astype(int),
            "fixed_safety_buffer": ((slack < buffer) | overdue).astype(int),
            "group_safety_buffer": ((slack < group_buffers) | overdue).astype(int),
            "empirical_residual_exceedance": np.where(overdue, 1., residual_probability(residuals, slack)),
            "group_residual_exceedance": np.where(overdue, 1., group_probability),
            "slack_only_isotonic": np.where(overdue, 1., isotonic.predict(slack)),
        }
        split_results = {}
        for population, pop_mask in [
            ("all_completed", np.ones(len(target), dtype=bool)),
            ("early_warning", ~overdue),
            ("predicted_on_time_early_warning", (slack >= 0) & ~overdue),
        ]:
            population_results = {}
            for algorithm in ["pooled", *ALGORITHMS]:
                mask = pop_mask & (np.ones(len(target), dtype=bool) if algorithm == "pooled" else target.algorithm.eq(algorithm).to_numpy())
                y = target.late_label.to_numpy()[mask]
                result = {"n": len(y), "late": int(y.sum()), "late_prevalence": float(y.mean()) if len(y) else None, "baselines": {}}
                for name, values in predictions.items():
                    score = values[mask]
                    if not len(y):
                        result["baselines"][name] = {"undefined_reason": "Empty subgroup"}
                    elif names[name]["type"] == "binary":
                        result["baselines"][name] = binary_metrics(y, score)
                    else:
                        metrics = ranking_metrics(y, score)
                        if name == "predicted_slack":
                            metrics["binary_alert_at_negative_slack"] = binary_metrics(y, (score > 0).astype(int))
                        else:
                            check(np.isfinite(score).all() and ((0 <= score) & (score <= 1)).all(), "Invalid probability")
                            metrics.update({"brier_score": float(brier_score_loss(y, score)), "reliability": reliability(y, score),
                                            "binary_at_fixed_probability_0_5": binary_metrics(y, (score >= .5).astype(int))})
                        result["baselines"][name] = metrics
                population_results[algorithm] = result
                if len(y):
                    base = result["baselines"]["empirical_residual_exceedance"]
                    group = result["baselines"]["group_residual_exceedance"]
                    contrasts.append({"split": split, "population": population, "algorithm": algorithm,
                                      "group_minus_global_brier": group["brier_score"]-base["brier_score"],
                                      "group_minus_slack_roc_auc": None if group["roc_auc"] is None else group["roc_auc"]-result["baselines"]["predicted_slack"]["roc_auc"],
                                      "scope": "Descriptive; same held-out rows, correlated observations, no significance claim."})
            split_results[population] = population_results
        evaluations[split] = split_results
    return {
        "status": "PASS", "scope": "Historical development baseline prediction only; no simulation/optimization change or new final test",
        "primary_population": "early_warning: completed selected tasks with decision_time < deadline",
        "fit_rows": len(train), "fit_split": "train only; pooled policies; exclude already overdue",
        "fit_row_keys_sha256": hashlib.sha256(train[["case_id", "algorithm", "task_id"]].to_csv(index=False).encode()).hexdigest(),
        "prespecified_parameters": {"buffer_quantile": BUFFER_QUANTILE, "quantile_method": "numpy linear", "minimum_group_rows": MIN_GROUP_ROWS,
                                    "group_keys": GROUP_KEYS, "probability_threshold": .5, "no_heldout_parameter_selection": True,
                                    "isotonic": "one-dimensional slack-only probability calibration, not a complex classifier"},
        "global_buffer_seconds": buffer, "conditional_groups": group_parameters,
        "group_fallback": "Unseen/sparse group uses global TRAIN early-warning residuals",
        "isotonic_calibration_knots": {"slack_seconds": isotonic.X_thresholds_.tolist(), "probability": isotonic.y_thresholds_.tolist()},
        "baseline_definitions": names, "evaluations": evaluations, "incremental_information_diagnostics": contrasts,
        "metric_definitions": {"roc_auc": "ranking discrimination, null if one class", "pr_auc_trapezoid": "trapezoidal integral over sklearn precision_recall_curve",
                               "average_precision": "sklearn average_precision_score; distinct from trapezoidal PR-AUC",
                               "brier_score": "mean squared probability error", "ece_10": "row-weighted absolute calibration gap in ten fixed bins; descriptive",
                               "binary_baselines": "Confusion, precision, recall, specificity, F1 and alert rate only; no fabricated probabilities",
                               "uncertainty": "No IID row confidence intervals; VAL and TEST each have one held-out seed pair"},
        "scientific_limits": ["Policy-selected trips, no counterfactual labels", "All historical assigned tasks completed; unpicked tasks unassigned and excluded",
                              "Full-population results partly trivial due to already-overdue tasks; early-warning is primary",
                              "Forecast errors correlate within stops, trips, demand families and traffic worlds",
                              "Group features may encode policy selection; gains need independent family and policy checks",
                              "Prediction improvement does not prove dispatch improvement", "Selected-trip calibration does not validate unseen candidate plans",
                              "LightGBM Uber TEST MAE is not V2 execution forecast error", "Synthetic traffic results are not real-world validation"]}


def main():
    check(not OUTPUT.exists(), "Output directory already exists; refuse to overwrite research artifacts")
    summary, verification, manifest = (read(SOURCE/name) for name in ["summary.json", "verification.json", "manifest.json"])
    check(summary["status"] == verification["status"] == "PASS" and summary["completed_pairs"] == 300, "Final source not verified")
    # Freeze protected production/model/config/history inputs before reading outcomes.
    protected_paths = set(manifest["protected_sha256"])
    for folder in ["backend", "simulation", "config", "ml"]:
        protected_paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    protected_paths.update(r["path"] for r in summary["pairs"])
    protected_paths.update(p.relative_to(ROOT).as_posix() for p in SOURCE.glob("*") if p.is_file())
    protected_paths.add("docs/technical_research_review_vi.md")
    protected = {name: sha(ROOT/name) for name in sorted(protected_paths)}
    for name, expected in verification["output_sha256"].items():
        source_path = ROOT/name if (ROOT/name).is_file() else SOURCE/name
        check(sha(source_path) == expected, f"Verified source output mismatch: {name}")
    for name, expected in manifest["protected_sha256"].items():
        # Review document is intentionally not part of historical benchmark inputs.
        check(protected[name] == expected, f"Frozen historical dependency mismatch: {name}")
    print("Verified source hashes. Extracting selected trips only.", flush=True)
    df, pair_hashes, exclusions = extract(summary)
    split = split_manifest(df, summary)
    diag = diagnostics(df, exclusions)
    results = baseline_results(df)
    code_path = Path(__file__)
    schema = {
        "version": "phase10_step1_v1", "unit": "One selected Task in one committed Trip at submission time",
        "primary_key": ["case_id", "algorithm", "task_id"],
        "label": "Observed pickup completion > deadline; no unpicked-to-late conversion",
        "timing_policy": "Stored instants UTC; local hour America/New_York; seconds signed as documented",
        "columns": {c: {"dtype": str(df[c].dtype), "role": spec[0], "definition": spec[1], "source": spec[2],
                        "available_at_decision": spec[0] == "observable_feature"} for c, spec in FIELDS.items()},
        "input_allowlist": [c for c, spec in FIELDS.items() if spec[0] == "observable_feature"],
        "forbidden_inputs": [c for c, spec in FIELDS.items() if spec[0] != "observable_feature"],
        "provenance": {"summary_sha256": sha(SOURCE/"summary.json"), "verification_sha256": sha(SOURCE/"verification.json"),
                       "manifest_sha256": sha(SOURCE/"manifest.json"), "source_pair_sha256": pair_hashes,
                       "research_code_sha256": sha(code_path), "protected_input_sha256": protected},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "no_route_reconstruction": "Only original selected-trip forecasts used; no future V2 traffic, Engine execution or routing calls",
    }
    check(all(sha(ROOT/name) == expected for name, expected in protected.items()), "Protected inputs changed during analysis")
    OUTPUT.mkdir(parents=True)
    df.to_parquet(OUTPUT/"dataset.parquet", index=False)
    for name, value in [("schema.json", schema), ("split_manifest.json", split), ("diagnostics.json", diag), ("baseline_results.json", results)]:
        write(OUTPUT/name, value)
    restored = pd.read_parquet(OUTPUT/"dataset.parquet")
    pd.testing.assert_frame_equal(df, restored)
    checks = {
        "phase9_source_counts_match": True, "all_300_pair_hashes_match": True,
        "unique_selected_task_rows": True, "prediction_decision_trip_stop_event_outcome_joins": True,
        "all_selected_tasks_released_by_decision": True, "unpicked_excluded_not_labeled_late": True,
        "overdue_separated_from_early_warning": True, "no_future_traffic_or_production_execution": True,
        "baseline_inputs_observable_allowlist_only": True, "scenario_total_workload_not_a_feature": True,
        "all_fits_train_early_warning_only": True, "split_demand_traffic_axes_disjoint": True,
        "paired_policies_and_task_lineages_stay_together": True, "historical_development_not_unseen_final_test": True,
        "parquet_roundtrip_exact": True, "protected_inputs_unchanged": True,
    }
    write(OUTPUT/"verification.json", {"status": "PASS", "rows": len(df), "source_audit": EXPECTED,
          "checks": checks, "protected_files_checked": len(protected),
          "output_sha256": {p.name: sha(p) for p in sorted(OUTPUT.iterdir()) if p.is_file()},
          "research_code_sha256": sha(code_path),
          "scope": "Dataset integrity and baseline development diagnostics; no new benchmark, late-risk complex model or optimization integration"})
    print(json.dumps({"status": "PASS", "rows": len(df), "split_rows": split["row_counts"],
                      "output": OUTPUT.relative_to(ROOT).as_posix()}), flush=True)


if __name__ == "__main__":
    main()
