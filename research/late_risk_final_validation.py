"""Execute the already registered eight new-seed cases, without fitting models.

Run: .venv/Scripts/python.exe -B -m research.late_risk_final_validation
One worker, 16 primary policy runs; two additional decision-replay integrity
checks (not optimizer runs, never additional metric samples). All new files are
under data/late_risk/final_validation, existing sources/artifacts read-only.
"""
from __future__ import annotations

import copy
import itertools
import json
import time
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.late_risk import LateRiskScorer, committed_features
from backend.routing.service import RoutingService
from research import late_risk_step1 as s1
from research import late_risk_step3 as s3
from research import late_risk_dashboard_model as frozen
from simulation.checks import replay_digest
from simulation.engine import SimulationEngine
from simulation.run_greedy_fleet import run_greedy_fleet
from simulation.run_alns import run_alns
from simulation.scenarios import generate_scenario, serialize_scenario
from simulation.solution import SolutionEvaluator
from simulation.traffic_v2 import IndependentTrafficV2
from simulation.domain import utc_time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/late_risk/final_validation"
MODEL = ROOT / "data/late_risk/dashboard_model"
PREDICTORS = ["slack_calibrated", "group_residual", "catboost"]


def registered_plan():
    protocol = s1.read(MODEL/"training_protocol.json")
    plan = protocol["new_confirmation"]["proposed_scope"]
    expected = {"demand_seeds": [21001, 21002], "traffic_seeds": [8301, 8302], "workloads": [60, 100],
                "deadline_minutes": [30], "algorithms": ["greedy", "alns"], "paired_cases": 8, "runs": 16, "workers": 1}
    s1.check(plan == expected, "Registered plan differs; BLOCKED, do not replace seeds/design")
    return protocol, copy.deepcopy(plan)


def seed_audit(plan):
    """Inspect seed-valued fields, ignoring references inside the registered plan."""
    found = {"demand": set(), "traffic": set(), "scenario_generator": set(), "generic": set()}
    scanned, collisions = [], []
    target = set(plan["demand_seeds"]+plan["traffic_seeds"])
    def walk(value, path, trail=()):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("new_confirmation", "proposed_scope"):
                    continue
                role = "demand" if key in ("demand_seed", "demand_seeds", "task_generation_seeds") else \
                       "traffic" if key in ("traffic_seed", "traffic_seeds") else \
                       "scenario_generator" if key == "scenario_seed" else "generic" if key in ("seed", "search_seed", "sampling_seed") else None
                if role:
                    for number in item if isinstance(item, list) else [item]:
                        if type(number) is int:
                            found[role].add(number)
                            if number in target:
                                collisions.append({"path": path, "key": ".".join((*trail, key)), "seed": number})
                walk(item, path, (*trail, key))
        elif isinstance(value, list):
            for item in value:
                walk(item, path, trail)
    for folder in ["config", "data/scenarios", "data/simulation", "data/late_risk"]:
        for path in sorted((ROOT/folder).rglob("*.json")):
            if path.is_relative_to(OUTPUT):
                continue
            walk(s1.read(path), path.relative_to(ROOT).as_posix())
            scanned.append(path.relative_to(ROOT).as_posix())
    # Original generator seeds Python RNG with scenario_seed + task_count.
    original = s1.read(ROOT/"config/simulation.json")
    effective = [original["scenario_seed"]+n for n in original["task_counts"]]
    s1.check(not target & set(effective), "New seed collides with original effective generation seed")
    s1.check(not collisions, f"New seeds already used/reserved: {collisions}; BLOCKED")
    return {"status": "PASS", "scanned_json_files": len(scanned), "scanned_paths_sha256": replay_digest(scanned),
            "observed_seed_fields": {k: sorted(v) for k, v in found.items() if k != "generic"},
            "generic_seed_fields": {"unique_count": len(found["generic"]), "values_sha256": replay_digest(sorted(found["generic"]))},
            "original_effective_demand_rng_seeds": effective, "collisions": collisions,
            "scope": "Workspace persisted configuration/scenario/experiment/research artifacts. Registered future-plan references excluded; no claim about unrecorded external executions.",
            "seed_selection": "Exact pre-existing plan, not selected from observed new outcomes"}


def make_scenario(n, deadline_minutes, demand_seed, traffic_seed):
    config = s1.read(ROOT/"config/simulation.json")
    # Identical generation convention to the locked historical runner.
    config.update(scenario_seed=demand_seed-n, traffic_seed=traffic_seed)
    original = generate_scenario(n, config)
    tasks = tuple(replace(t, deadline=t.ready_time+timedelta(minutes=deadline_minutes)) for t in original.tasks)
    return replace(original, scenario_id=f"risk_confirm_n{n}_d{deadline_minutes}_g{demand_seed}_t{traffic_seed}", tasks=tasks)


def extract_run(document, algorithm):
    """Labels joined only after the frozen seven-feature vector is constructed."""
    scenario, run = document["scenario"], document[algorithm]
    tasks = {t["task_id"]: t for t in scenario["tasks"]}
    observed = {t["task_id"]: t for t in run["simulation"]["state"]["tasks"]}
    trips = {t["trip_id"]: t for t in run["simulation"]["trips"]}
    capacities = {s["shipper_id"]: s["capacity"] for s in scenario["shippers"]}
    events = {}
    for event in run["simulation"]["events"]:
        if event["event"] == "PICKUP_COMPLETED":
            for tid in event["task_ids"]:
                s1.check(tid not in events, "Duplicate pickup outcome")
                events[tid] = (event["trip_id"], event["shipper_id"], utc_time(event["time"]))
    records, excluded, seen = [], [], set()
    for decision in run["decisions"]:
        now = utc_time(decision["now"])
        trip = trips[decision["trip_id"]]
        s1.check(utc_time(trip["started_at"]) == now and trip["shipper_id"] == decision["shipper_id"], "Not a due-now committed trip")
        flat = [tid for stop in decision["stops"] for tid in stop["task_ids"]]
        s1.check(len(flat) == len(set(flat)) and set(flat) == set(decision["task_ids"]) == set(decision["predicted_pickup_completions"]), "Invalid forecast/task join")
        total = sum(tasks[tid]["quantity"] for tid in flat)
        s1.check(total == decision["quantity"] <= capacities[decision["shipper_id"]], "Capacity/quantity mismatch")
        s1.check(set(flat) <= set(decision["visible_pending_task_ids"]), "Unobserved task selected")
        for stop, actual_stop in zip(decision["stops"], trip["stops"], strict=True):
            s1.check(stop["task_ids"] == actual_stop["task_ids"] and stop["location_id"] == actual_stop["location_id"], "Immutable stops changed")
            for tid in stop["task_ids"]:
                s1.check(tid not in seen, "Duplicate selected task")
                seen.add(tid)
                task = tasks[tid]
                s1.check(task["shop_id"] == stop["location_id"] and utc_time(task["release_time"]) <= now, "Task not observable at commit")
                deadline, predicted = utc_time(task["deadline"]), utc_time(decision["predicted_pickup_completions"][tid])
                slack = (deadline-predicted).total_seconds()
                features = committed_features(decision, task, total, slack)
                frozen.numeric_inputs(pd.DataFrame([features], columns=frozen.FEATURES))
                if now >= deadline:
                    excluded.append({"task_id": tid, "reason": "already_overdue_at_commit"})
                    continue
                # Outcomes are never passed to the feature adapter or predictors.
                actual_value = observed[tid]["pickup_completed_at"]
                if actual_value is None:
                    excluded.append({"task_id": tid, "reason": "committed_unpicked_at_horizon_censored_completion"})
                    continue
                actual = utc_time(actual_value)
                s1.check(events[tid] == (decision["trip_id"], decision["shipper_id"], actual), "Outcome event join mismatch")
                s1.check(utc_time(actual_stop["service_end_time"]) == actual and observed[tid]["assigned_trip"] == decision["trip_id"], "Outcome trip join mismatch")
                s1.check(now < actual <= utc_time(scenario["horizon"]), "Invalid observation timeline")
                row = {"case_id": scenario["scenario_id"], "algorithm": algorithm, "task_id": tid,
                       "trip_id": decision["trip_id"], "shipper_id": decision["shipper_id"],
                       "decision_time": now, "deadline": deadline, "ready_time": utc_time(task["ready_time"]),
                       "predicted_pickup_completion": predicted, "actual_pickup_completion": actual,
                       "late_label": int(actual > deadline), "forecast_error_seconds": (actual-predicted).total_seconds(),
                       **features, "workload_n": len(tasks), "deadline_design_minutes": document["cell"]["deadline_minutes"],
                       "demand_seed": document["cell"]["demand_seed"], "traffic_seed": document["cell"]["traffic_seed"]}
                records.append(row)
    for tid, task in observed.items():
        if tid not in seen:
            s1.check(task["assigned_trip"] is None and task["pickup_completed_at"] is None, "Unassigned/completed mismatch")
            excluded.append({"task_id": tid, "reason": "unpicked_unassigned_no_committed_label"})
    return records, excluded


def report_metrics(frame, predictions, support):
    result = {}
    for coverage_name, support_mask in [("all_early_warning_offline", np.ones(len(frame), dtype=bool)), ("api_common_supported", support)]:
        populations = {}
        for pop, mask in [("early_warning", np.ones(len(frame), dtype=bool)),
                          ("predicted_on_time", frame.predicted_slack_seconds.ge(0).to_numpy()),
                          ("slack_0_300", frame.predicted_slack_seconds.ge(0).to_numpy() & frame.predicted_slack_seconds.lt(300).to_numpy())]:
            populations[pop] = {}
            for algorithm in ["pooled", "greedy", "alns"]:
                alg_mask = np.ones(len(frame), dtype=bool) if algorithm == "pooled" else frame.algorithm.eq(algorithm).to_numpy()
                selected = mask & alg_mask & support_mask
                populations[pop][algorithm] = {name: frozen.probability_metrics(frame.late_label.to_numpy()[selected], p[selected]) for name, p in predictions.items()}
        result[coverage_name] = populations
    return result


def deterministic_replay(document, algorithm):
    scenario = s3.scenario_from_document(document)
    routing = RoutingService.from_artifacts()
    engine = SimulationEngine(scenario, routing, IndependentTrafficV2(routing._graph, seed=scenario.traffic_seed))
    evaluator = SolutionEvaluator(engine.planner(), engine.depot.location_id, scenario.service)
    result = s3.continue_history(engine, evaluator, document[algorithm]["decisions"])
    s1.check(result == document[algorithm]["simulation"], "Deterministic Engine replay differs")
    return {"algorithm": algorithm, "all_result_fields_equal": True, "result_sha256": replay_digest(result),
            "scope": "Decision-log replay integrity only; not a new optimizer or metric sample"}


def main():
    s1.check(not OUTPUT.exists(), "Output already exists; refuse overwrite or outcome-driven rerun")
    protocol, plan = registered_plan()
    audit = seed_audit(plan)
    # Read-only hashes use current integration sources, not obsolete pre-API hashes.
    paths = set()
    for folder in ["backend", "simulation", "config", "ml", "research", "docs", "data"]:
        for p in (ROOT/folder).rglob("*"):
            if p.is_file() and not p.is_relative_to(OUTPUT) and "__pycache__" not in p.parts and p.suffix in (".py", ".json", ".parquet", ".txt", ".md", ".graphml", ".joblib", ".csv", ".npz"):
                paths.add(p.relative_to(ROOT).as_posix())
    protected = {name: s1.sha(ROOT/name) for name in sorted(paths)}
    bundle = frozen.load_bundle()
    scorer = LateRiskScorer()
    s1.check(bundle["selected_model"] == "catboost" and scorer.model.tree_count_ == 94, "Frozen chosen model differs")
    schema = s1.read(MODEL/"feature_schema.json")
    s1.check(schema["feature_order"] == frozen.FEATURES, "Frozen feature schema differs")
    cells = [{"tasks": n, "deadline_minutes": d, "demand_seed": g, "traffic_seed": t}
             for n, d, g, t in itertools.product(plan["workloads"], plan["deadline_minutes"], plan["demand_seeds"], plan["traffic_seeds"])]
    scenarios = [make_scenario(c["tasks"], c["deadline_minutes"], c["demand_seed"], c["traffic_seed"]) for c in cells]
    old_ids, old_task_signatures = set(), set()
    # Compare actual demand contents, not only human-readable case names.
    historical_rows = s1.read(ROOT/"data/simulation/final_validation/summary.json")["pairs"]
    for row in historical_rows:
        doc = s1.read(ROOT/row["path"])
        old_ids.add(doc["scenario"]["scenario_id"])
        old_task_signatures.add(replay_digest(doc["scenario"]["tasks"]))
    for scenario in scenarios:
        doc = serialize_scenario(scenario)
        s1.check(scenario.scenario_id not in old_ids and replay_digest(doc["tasks"]) not in old_task_signatures, "Scenario/content collides with history: BLOCKED")
    s1.check(len(set(s.scenario_id for s in scenarios)) == 8, "Duplicate confirmation case")
    OUTPUT.mkdir(parents=True)
    config = {"registered_plan": plan, "registered_protocol_sha256": s1.sha(MODEL/"training_protocol.json"),
              "seed_audit": audit, "cells": cells, "scenario_sha256": {s.scenario_id: replay_digest(serialize_scenario(s)) for s in scenarios},
              "frozen_model_version": scorer.version, "feature_order": frozen.FEATURES,
              "policy_configuration_sha256": s1.sha(ROOT/"config/alns.json"), "production_simulation_config_sha256": s1.sha(ROOT/"config/simulation.json"),
              "replay_checks": "Both algorithms on first registered cell, decision-log Engine replay, no optimizer refit/rerun; 16 primary policy runs plus 2 integrity replays",
              "metrics": "Frozen existing probability_metrics: ROC-AUC/AP/Brier/reliability/ECE10; n<50 or either class<5 -> N/A. Pooled and per scenario/policy; no IID row CI.",
              "support_policy": "Report all finite early-warning predictions offline and separate common-support metrics. API probability remains null outside frozen TRAIN ranges. No extrapolation described as supported.",
              "confirmation_thresholds": "No final-confirmation acceptance thresholds registered. Prior minimum_VAL improvements are model-selection rules only. Final conclusion must be descriptive MIXED, not post-hoc CONFIRMED/NOT CONFIRMED.",
              "no_new_threshold_or_fit": True, "workers": 1}
    s1.write(OUTPUT/"configuration.json", config)
    config_hash = s1.sha(OUTPUT/"configuration.json")
    started, summaries, records, exclusions, replay_checks = time.perf_counter(), [], [], [], []
    paths_written = {}
    for i, (cell, scenario) in enumerate(zip(cells, scenarios)):
        print(f"Pair {i+1}/8: {scenario.scenario_id}", flush=True)
        routing = RoutingService.from_artifacts()
        graph = routing._graph
        scenario_before = replay_digest(serialize_scenario(scenario))
        document = {"scenario": serialize_scenario(scenario), "cell": cell}
        for algorithm in plan["algorithms"]:
            print(f"  Run {algorithm}", flush=True)
            run = run_greedy_fleet(scenario, routing, graph) if algorithm == "greedy" else run_alns(scenario, routing, graph)
            document[algorithm] = run
            s1.check(replay_digest(serialize_scenario(scenario)) == scenario_before, "Scenario mutated by policy")
            s1.check(run["counts"]["invalid_plan_submissions"] == 0, "Invalid policy submission")
        s1.check(document["greedy"]["traffic"] == document["alns"]["traffic"], "Paired traffic fields differ")
        for algorithm in plan["algorithms"]:
            extracted, excluded = extract_run(document, algorithm)
            records.extend(extracted)
            exclusions.extend({"case_id": scenario.scenario_id, "algorithm": algorithm, **x} for x in excluded)
            run = document[algorithm]
            summaries.append({"case_id": scenario.scenario_id, "algorithm": algorithm, **cell,
                              "early_warning_completed": len(extracted), "excluded": dict(Counter(r["reason"] for r in excluded)),
                              "kpi": run["simulation"]["kpi"], "operational_sha256": run["replay_sha256"], "runtime": run["runtime"]})
        # Preserve complete decisions/event provenance for independent verification.
        pair_path = OUTPUT/f"{scenario.scenario_id}.json"
        s1.write(pair_path, document)
        paths_written[pair_path.name] = s1.sha(pair_path)
        if i == 0:
            for algorithm in plan["algorithms"]:
                print(f"  Integrity-only replay {algorithm}", flush=True)
                replay_checks.append(deterministic_replay(document, algorithm))
    frame = pd.DataFrame(records).sort_values(["case_id", "algorithm", "task_id"]).reset_index(drop=True)
    s1.check(not frame.duplicated(["case_id", "algorithm", "task_id"]).any() and not frame.isna().any().any(), "Dataset duplicate/missing")
    x = frozen.get_inputs(frame)
    probabilities = {name: frozen.predict_model(bundle["models"][name], x) for name in PREDICTORS}
    reasons, api_probabilities = [], []
    for j, features in enumerate(x.to_dict("records")):
        p, reason = scorer.score(features)
        reasons.append(reason); api_probabilities.append(p)
        if p is not None:
            s1.check(abs(p-probabilities["catboost"][j]) < 1e-14, "Frozen API/pipeline probability differs")
    supported = np.array([r is None for r in reasons])
    dataset = frame.copy()
    for name, p in probabilities.items():
        dataset[f"probability_{name}"] = p
    dataset["api_supported"] = supported
    dataset["unsupported_reason"] = reasons
    dataset["api_catboost_probability"] = api_probabilities
    dataset.to_parquet(OUTPUT/"predictions.parquet", index=False)
    pd.testing.assert_frame_equal(dataset, pd.read_parquet(OUTPUT/"predictions.parquet"))
    metrics = report_metrics(frame, probabilities, supported)
    per_scenario = {}
    for case_id, positions in frame.groupby("case_id").indices.items():
        part = frame.iloc[positions].reset_index(drop=True)
        per_scenario[case_id] = report_metrics(part, {k: p[positions] for k, p in probabilities.items()}, supported[positions])
    support = {"n": len(frame), "supported": int(supported.sum()), "coverage": float(supported.mean()),
               "unsupported_reasons": dict(Counter(r for r in reasons if r is not None)),
               "by_scenario_algorithm": []}
    for (case_id, algorithm), positions in frame.groupby(["case_id", "algorithm"]).indices.items():
        support["by_scenario_algorithm"].append({"case_id": case_id, "algorithm": algorithm, "n": len(positions), "supported": int(supported[positions].sum())})
    s1.write(OUTPUT/"metrics.json", {"overall": metrics, "per_scenario": per_scenario, "support": support,
        "label_distribution": {"n": len(frame), "late": int(frame.late_label.sum()), "on_time": int(frame.late_label.eq(0).sum()),
                               "by_algorithm": {a: {"n": len(g), "late": int(g.late_label.sum())} for a,g in frame.groupby("algorithm")}},
        "exclusions": {"counts": dict(Counter(r["reason"] for r in exclusions)), "rows": exclusions}, "run_summaries": summaries,
        "conclusion": "MIXED", "conclusion_basis": config["confirmation_thresholds"],
        "limits": ["Two demand families and two traffic worlds, workload prefixes and paired policies correlated; not independent task rows",
                   "Same synthetic Traffic V2 and calendar/location/model distribution; new seeds do not validate real-world traffic",
                   "Only workloads 60/100 and 30-minute deadlines; near-deadline/late subgroups may have few positive events",
                   "No refit/calibration/threshold changes; no Dashboard/API promotion or optimizer effect claimed"],
        "elapsed_seconds": time.perf_counter()-started})
    # No source/config/model writes, including the old NOT_RUN plan marker.
    s1.check(all(s1.sha(ROOT/name) == expected for name, expected in protected.items()), "Existing source/artifact changed")
    s1.check(s1.sha(OUTPUT/"configuration.json") == config_hash, "Design changed after outcomes")
    provenance = {"source_model_version": scorer.version, "configuration_sha256": config_hash,
                  "research_code_sha256": s1.sha(Path(__file__)), "frozen_feature_schema_sha256": s1.sha(MODEL/"feature_schema.json"),
                  "frozen_bundle_sha256": s1.sha(MODEL/"model_bundle.joblib"), "original_plan_unchanged": True,
                  "existing_input_sha256": protected, "new_primary_pair_sha256": paths_written,
                  "dataset_columns": {c: {"dtype": str(dataset[c].dtype), "role": "model_input" if c in frozen.FEATURES else "audit_label_support_or_prediction_only"} for c in dataset.columns},
                  "feature_definition_source": "Frozen feature_schema.json and backend.app.late_risk.committed_features, crosschecked against Step 1 extraction in focused tests",
                  "predictors": PREDICTORS, "no_fitting": True}
    s1.write(OUTPUT/"provenance.json", provenance)
    s1.write(OUTPUT/"verification.json", {"status": "PASS", "conclusion": "MIXED", "seed_novelty": audit,
        "primary_pairs": 8, "primary_policy_runs": 16, "additional_integrity_engine_replays": len(replay_checks),
        "replay_checks": replay_checks, "early_warning_rows": len(frame), "api_supported_rows": int(supported.sum()),
        "checks": {"registered_eight_cases_only": True, "new_seed_axes_disjoint_from_development": True,
                   "no_historical_scenario_or_task_sequence_reuse": True, "observed_commit_only_feature_contract": True,
                   "original_label_event_trip_joins": True, "no_outcome_or_future_traffic_features": True,
                   "parquet_exact_roundtrip": True, "model_and_baselines_frozen": True, "dashboard_api_predictions_match_supported_rows": True,
                   "paired_world_identity": True, "no_new_acceptance_thresholds": True, "all_previous_artifacts_and_sources_unchanged": True},
        "output_sha256": {p.name: s1.sha(p) for p in OUTPUT.iterdir() if p.is_file()}})
    print(json.dumps({"status": "PASS", "conclusion": "MIXED", "primary_runs": 16, "early_warning_rows": len(frame), "supported": int(supported.sum())}), flush=True)


if __name__ == "__main__":
    main()
