"""Bounded candidate pilot: exact historical replay, isolated live Engine forks.

Research only. Does not call dispatch optimizers or modify production classes.
Run: .venv/Scripts/python.exe -B -m research.late_risk_step3
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import random
import time
from collections import OrderedDict, Counter
from collections.abc import Mapping
from pathlib import Path
from threading import RLock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from backend.routing.service import RoutingService
from simulation.domain import Scenario, Task, Shipper, ServiceDurations, TripPlan, StopPlan, utc_time
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.solution import SolutionEvaluator
from simulation.traffic_v2 import IndependentTrafficV2
from research import late_risk_step1 as s1

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/late_risk/phase10_step3"
CASES = ["n100_d15_g11004_t7304", "n140_d15_g11004_t7304"]
SEED = 91003
STATE_LIMIT, CANDIDATE_LIMIT, EVALUATION_LIMIT, POOL_LIMIT = 2, 3, 24, 12
RISK_NAMES = ["slack_only_calibration", "global_residual_probability", "group_residual_probability"]
NUMERIC_SUPPORT = ["predicted_slack_seconds", "stop_position", "trip_stop_count",
                   "trip_predicted_travel_seconds", "trip_predicted_waiting_seconds",
                   "task_quantity", "trip_total_parcels", "shipper_capacity"]


def canonical(value):
    if dataclasses.is_dataclass(value):
        return {f.name: canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, ZoneInfo):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def hidden_digest(engine):
    # Includes event queue/sequence, in-flight progress, first-leg routes, service
    # state and the complete V2 field realization/cache. Not exposed to scoring.
    return digest({"engine": {k: v for k, v in engine.__dict__.items() if k not in ("_routing", "_traffic")},
                   "traffic": engine._traffic.__dict__})


def fork_exact(engine, evaluator):
    if not isinstance(engine._traffic, IndependentTrafficV2):
        raise ValueError("Unsupported execution field for exact fork")
    # Only immutable edge tuples are shared with V2. All mutable field caches,
    # profiles, arrays and calibration dictionaries are copied.
    traffic = copy.deepcopy(engine._traffic, {id(engine._traffic._edges): engine._traffic._edges})
    # Routing snapshots are immutable. Isolate its LRU and lock; static graph,
    # features and inference model are shared read-only and never mutated here.
    routing = copy.copy(engine._routing)
    routing._cache = OrderedDict(engine._routing._cache)
    routing._lock = RLock()
    child = copy.deepcopy(engine, {id(engine._routing): routing, id(engine._traffic): traffic})
    child_eval = copy.copy(evaluator)
    child_eval.api = child.planner()
    child_eval._commitments = copy.deepcopy(evaluator._commitments)
    s1.check(hidden_digest(child) == hidden_digest(engine), "Live fork hidden state differs")
    for key in ["_events", "_event_log", "_tasks", "_shippers", "_trips", "_moving", "_waiting", "_first_routes", "_legs"]:
        s1.check(getattr(child, key) is not getattr(engine, key), f"Shared mutable engine state: {key}")
    s1.check(child._traffic._cache is not engine._traffic._cache, "Shared traffic cache")
    s1.check(child._routing._cache is not engine._routing._cache, "Shared routing cache")
    return child, child_eval


def scenario_from_document(document):
    s = document["scenario"]
    return Scenario(s["scenario_id"], utc_time(s["start_time"]), utc_time(s["horizon"]),
                    tuple(Task(**x) for x in s["tasks"]), tuple(Shipper(**x) for x in s["shippers"]),
                    ServiceDurations(**s["service"]), s["traffic_seed"], s["provenance"])


def plan_from_decision(decision):
    return TripPlan(decision["shipper_id"], tuple(StopPlan(s["location_id"], tuple(s["task_ids"])) for s in decision["stops"]))


def replay_submit(engine, evaluator, decision):
    ctx = evaluator.context()
    result = evaluator.evaluate(ctx, (plan_from_decision(decision),))
    s1.check(result is not None, "Historical submission infeasible during exact replay")
    schedule = result.schedules[0]
    s1.check(dict(schedule.pickups) == {tid: utc_time(at) for tid, at in decision["predicted_pickup_completions"].items()}, "Original forecast not reproduced")
    s1.check(evaluator.submit(ctx, schedule) == decision["trip_id"], "Trip numbering/replay ordering differs")


def continue_history(engine, evaluator, decisions, start=0):
    previous = None
    for decision in decisions[start:]:
        # Submit all trips in a dispatch batch before advancing new same-time
        # departure events. Calling advance before every same-time trip is wrong.
        if decision["now"] != previous:
            engine.advance(decision["now"])
            previous = decision["now"]
        replay_submit(engine, evaluator, decision)
    engine.advance(engine._scenario.horizon)
    return engine.result()


def candidate_features(ctx, scheduled, service):
    """Pure observable-context + validated-plan feature builder; no Engine/V2."""
    plan = scheduled.plan
    shipper = ctx.shippers[plan.shipper_id]
    pending = [t for t in ctx.tasks.values() if t["status"] == "PENDING" and not t["assigned_trip"]]
    pickup_map, rows, prefix = dict(scheduled.pickups), [], 0.
    for position, stop in enumerate(plan.stops, 1):
        tasks = [ctx.tasks[tid] for tid in stop.task_ids]
        stop_q = sum(t["quantity"] for t in tasks)
        prefix += service.pickup(stop_q)
        for task in tasks:
            tid = task["task_id"]
            release, ready, deadline = (utc_time(task[k]) for k in ["release_time", "ready_time", "deadline"])
            s1.check(release <= ctx.now and task["status"] == "PENDING" and not task["assigned_trip"], "Candidate uses an unavailable task")
            predicted = pickup_map[tid]
            slack = (deadline-predicted).total_seconds()
            rows.append({"task_id": tid, "shipper_id": plan.shipper_id, "decision_time": ctx.now,
                         "release_time": release, "ready_time": ready, "deadline": deadline,
                         "predicted_pickup_completion": predicted, "predicted_slack_seconds": slack,
                         "already_overdue_at_decision": ctx.now >= deadline, "predicted_on_time": slack >= 0,
                         "shop_id": task["shop_id"], "task_quantity": task["quantity"], "stop_position": position,
                         "trip_stop_count": len(plan.stops), "trip_total_parcels": scheduled.quantity,
                         "trip_predicted_travel_seconds": scheduled.travel, "trip_predicted_waiting_seconds": scheduled.waiting,
                         "shipper_capacity": shipper["capacity"], "trip_remaining_capacity": shipper["capacity"]-scheduled.quantity,
                         "stop_task_count": len(tasks), "stop_total_parcels": stop_q,
                         "stop_service_seconds": service.pickup(stop_q), "prefix_service_seconds": prefix,
                         "stop_ready_seconds_from_decision": (max(utc_time(t["ready_time"]) for t in tasks)-ctx.now).total_seconds(),
                         "predicted_pickup_seconds_from_decision": (predicted-ctx.now).total_seconds(),
                         "deadline_seconds_from_decision": (deadline-ctx.now).total_seconds(),
                         "ready_seconds_from_decision": (ready-ctx.now).total_seconds(),
                         "decision_hour_local": ctx.now.astimezone(ZoneInfo("America/New_York")).hour,
                         "visible_pending_task_count": len(pending), "visible_pending_parcels": sum(t["quantity"] for t in pending),
                         "stop_position_band": s1.group_band(position), "trip_stop_count_band": s1.group_band(len(plan.stops)),
                         "trip_predicted_travel_band": s1.travel_band(scheduled.travel),
                         "candidate_start": scheduled.start,
                         "due_now_idle_empty_depot": scheduled.start == ctx.now and shipper["state"] == "IDLE" and
                             shipper["current_load"] == 0 and shipper["active_trip"] is None and shipper["current_location"] == "depot"})
    return rows


class FrozenRisk:
    """Reuse exactly Step 1 TRAIN residuals and stored isotonic knots; no fit."""
    def __init__(self, df, stored):
        train = df.loc[df.split.eq("train") & ~df.already_overdue_at_decision]
        key_hash = hashlib.sha256(train[["case_id", "algorithm", "task_id"]].to_csv(index=False).encode()).hexdigest()
        s1.check(key_hash == stored["fit_row_keys_sha256"], "Frozen TRAIN row identity changed")
        self.global_errors = train.forecast_error_seconds.to_numpy()
        self.groups = {key: g.forecast_error_seconds.to_numpy() for key, g in train.groupby(s1.GROUP_KEYS) if len(g) >= 200}
        self.bounds = {key: (float(train[key].min()), float(train[key].max())) for key in NUMERIC_SUPPORT}
        self.knots = stored["isotonic_calibration_knots"]
        self.version = digest({"fit_rows": key_hash, "stored_baselines": stored, "support_rules": self.bounds})

    def score(self, row):
        reasons = []
        if not row["due_now_idle_empty_depot"]:
            reasons.append("unsupported_future_or_nonidle_trip")
        for name, (low, high) in self.bounds.items():
            value = row[name]
            if not np.isfinite(value) or not low <= value <= high:
                reasons.append(f"outside_train_range:{name}")
        key = tuple(row[name] for name in s1.GROUP_KEYS)
        if key not in self.groups:
            reasons.append("group_absent_or_below_200_train_rows")
        probabilities = {name: None for name in RISK_NAMES}
        if not reasons:
            slack = row["predicted_slack_seconds"]
            probabilities = {
                "slack_only_calibration": float(np.interp(slack, self.knots["slack_seconds"], self.knots["probability"])),
                "global_residual_probability": float(s1.residual_probability(self.global_errors, [slack])[0]),
                "group_residual_probability": float(s1.residual_probability(self.groups[key], [slack])[0]),
            }
            if row["already_overdue_at_decision"]:
                probabilities = {name: 1. for name in RISK_NAMES}
        return {"supported": not reasons, "unsupported_reasons": reasons, "probabilities": probabilities,
                "train_group_rows": len(self.groups.get(key, [])), "risk_version": self.version,
                "support_caveat": "Group count and marginal ranges only; not proof of joint support or counterfactual calibration"}


def plans_for_state(ctx, evaluator, original, anchor, seed):
    rng = random.Random(seed)
    proposals = [original]
    # Same task set permutations first; also shrink to anchor or use production
    # insertion enumeration for a few observed pending tasks. No actual outcomes.
    for i in range(len(original.stops)-1):
        stops = list(original.stops); stops[i], stops[i+1] = stops[i+1], stops[i]
        proposals.append(TripPlan(original.shipper_id, tuple(stops)))
    proposals.append(TripPlan(original.shipper_id, (StopPlan(ctx.tasks[anchor]["shop_id"], (anchor,)),)))
    pending = sorted(tid for tid, t in ctx.tasks.items() if t["status"] == "PENDING" and not t["assigned_trip"] and
                     tid not in {x for stop in original.stops for x in stop.task_ids})
    rng.shuffle(pending)
    for tid in pending[:3]:
        for stops in FleetGreedyDispatcher.insertions(original.stops, tid, ctx.tasks[tid]["shop_id"]):
            if sum(ctx.tasks[t]["quantity"] for stop in stops for t in stop.task_ids) <= ctx.shippers[original.shipper_id]["capacity"]:
                proposals.append(TripPlan(original.shipper_id, stops))
    unique, candidates = set(), []
    # Fixed selection order randomized among alternatives, selected original first.
    alternatives = proposals[1:]; rng.shuffle(alternatives)
    evaluations = 0
    for plan in [original, *alternatives]:
        key = digest(plan)
        if key in unique:
            continue
        unique.add(key)
        if evaluations >= EVALUATION_LIMIT:
            break
        evaluations += 1
        result = evaluator.evaluate(ctx, (plan,))
        if result is not None and result.schedules[0].start == ctx.now:
            candidates.append({"plan": plan, "schedule": result.schedules[0], "selected": plan == original,
                               "candidate_id": key[:16]})
        if len(candidates) == CANDIDATE_LIMIT:
            break
    return candidates, evaluations


def pool_indices(document, case_index):
    tasks = {t["task_id"]: t for t in document["scenario"]["tasks"]}
    pool, previous = [], None
    for index, decision in enumerate(document["alns"]["decisions"]):
        first_in_batch = decision["now"] != previous
        previous = decision["now"]
        now = utc_time(decision["now"])
        eligible = [(abs((utc_time(tasks[tid]["deadline"])-utc_time(at)).total_seconds()-150), tid)
                    for tid, at in decision["predicted_pickup_completions"].items()
                    if now < utc_time(tasks[tid]["deadline"]) and 0 <= (utc_time(tasks[tid]["deadline"])-utc_time(at)).total_seconds() <= 600]
        if first_in_batch and eligible:
            pool.append((index, min(eligible)[1]))
    rng = random.Random(SEED+case_index)
    chosen = rng.sample(pool, min(POOL_LIMIT, len(pool)))
    return dict(chosen), len(pool)


def audited_replay(document, case_id, case_index, df):
    scenario = scenario_from_document(document)
    routing = RoutingService.from_artifacts()
    engine = SimulationEngine(scenario, routing, IndependentTrafficV2(routing._graph, seed=scenario.traffic_seed))
    evaluator = SolutionEvaluator(engine.planner(), engine.depot.location_id, scenario.service)
    decisions = document["alns"]["decisions"]
    pool, eligible_count = pool_indices(document, case_index)
    captures, considered, previous = [], [], None
    for index, decision in enumerate(decisions):
        if decision["now"] != previous:
            engine.advance(decision["now"]); previous = decision["now"]
        if index in pool and len(captures) < STATE_LIMIT:
            ctx = evaluator.context()
            candidates, evaluations = plans_for_state(ctx, evaluator, plan_from_decision(decision), pool[index], SEED+case_index*1000+index)
            considered.append({"decision_index": index, "candidate_count": len(candidates), "evaluation_requests": evaluations})
            if len(candidates) >= 2:
                rows = candidate_features(ctx, candidates[0]["schedule"], scenario.service)
                original_rows = df.loc[df.case_id.eq(case_id) & df.algorithm.eq("alns") & df.trip_id.eq(decision["trip_id"])].set_index("task_id")
                for row in rows:
                    for key, value in row.items():
                        if key in original_rows.columns:
                            expected = original_rows.loc[row["task_id"], key]
                            if isinstance(value, float):
                                s1.check(abs(value-expected) <= 1e-8, f"Step 1 feature mismatch: {key}")
                            else:
                                s1.check(value == expected, f"Step 1 feature mismatch: {key}")
                child, child_eval = fork_exact(engine, evaluator)
                captures.append({"state_id": f"{case_id}:d{index}", "case_id": case_id, "decision_index": index,
                                 "anchor_task": pool[index], "engine": child, "evaluator": child_eval,
                                 "hidden_digest": hidden_digest(child), "candidates": candidates,
                                 "observable_context": canonical(ctx.observation), "selected_feature_checks": len(rows),
                                 "historical_selected_trip_id": decision["trip_id"]})
        replay_submit(engine, evaluator, decision)
    engine.advance(scenario.horizon)
    s1.check(engine.result() == document["alns"]["simulation"], "Full historical replay differs: BLOCK counterfactual execution")
    s1.check(all(hidden_digest(c["engine"]) == c["hidden_digest"] for c in captures), "Captured state changed during historical continuation")
    return captures, {"case_id": case_id, "full_result_exact": True, "result_sha256": digest(engine.result()),
                       "eligible_first_batch_decisions": eligible_count, "considered": considered,
                       "captured_states": len(captures), "historical_decisions_replayed": len(decisions)}


def execute_branch(capture, candidate):
    parent, parent_eval = capture["engine"], capture["evaluator"]
    before = hidden_digest(parent)
    engine, evaluator = fork_exact(parent, parent_eval)
    immutable = copy.deepcopy(evaluator._commitments)
    ctx = evaluator.context()
    evaluated = evaluator.evaluate(ctx, (candidate["plan"],))
    s1.check(evaluated is not None and evaluated.schedules[0] == candidate["schedule"], "Fork candidate schedule differs")
    trip_id = evaluator.submit(ctx, evaluated.schedules[0])
    # Explicit continuation policy: no new dispatch. Already committed trips and
    # the tested candidate execute; later released tasks remain pending.
    engine.advance(engine._scenario.horizon)
    for trip, old in immutable.items():
        s1.check(evaluator._commitments[trip] == old, "Immutable evaluator commitment changed")
        s1.check(parent._trips[trip].stops == engine._trips[trip].stops or
                 [(s.location_id, s.task_ids) for s in parent._trips[trip].stops] == [(s.location_id, s.task_ids) for s in engine._trips[trip].stops], "Committed stop/task identity changed")
    tasks = {t["task_id"]: t for t in engine.planning_state()["tasks"]}
    outcomes = []
    for stop in candidate["plan"].stops:
        for tid in stop.task_ids:
            task = tasks[tid]
            actual = utc_time(task["pickup_completed_at"]) if task["pickup_completed_at"] else None
            deadline = utc_time(task["deadline"])
            outcomes.append({"task_id": tid, "branch_trip_id": trip_id, "actual_pickup_completion": actual,
                             "completion_observed": actual is not None,
                             "observed_late_label": int(actual > deadline) if actual is not None else None,
                             "deadline_miss_known_by_horizon": int(actual > deadline) if actual else (1 if deadline <= engine.now else None),
                             "lateness_seconds": max(0., (actual-deadline).total_seconds()) if actual else None,
                             "outcome_type": "completed" if actual else "not_picked_at_horizon_no_fabricated_completion"})
    s1.check(hidden_digest(parent) == before, "Branch mutated parent hidden state")
    return outcomes, digest(engine.result())


def pilot_diagnostics(observations, outcomes):
    # Candidate/task observations are dependent. Ranking compares the same
    # anchor only, not different sets of tasks or full-day U/L/T.
    lookup = {(x["state_id"], x["candidate_id"], x["task_id"]): x for x in outcomes}
    all_rows = []
    severe = []
    for state in observations:
        for candidate in state["candidates"]:
            for row in candidate["tasks"]:
                actual = lookup[(state["state_id"], candidate["candidate_id"], row["features"]["task_id"])]
                scored = {"state_id": state["state_id"], "candidate_id": candidate["candidate_id"], "selected": candidate["selected"],
                          "anchor": row["features"]["task_id"] == state["anchor_task"], "supported": row["risk"]["supported"],
                          "label": actual["observed_late_label"], "probabilities": row["risk"]["probabilities"]}
                all_rows.append(scored)
                if scored["supported"] and scored["label"] is not None:
                    p = scored["probabilities"]["group_residual_probability"]
                    if (p <= .2 and scored["label"] == 1) or (p >= .8 and scored["label"] == 0):
                        severe.append({**scored, "task_id": row["features"]["task_id"], "features": row["features"], "outcome": actual})
    metrics = {}
    for population in ["all", "selected", "nonselected"]:
        rows = [x for x in all_rows if x["supported"] and x["label"] is not None and (population == "all" or x["selected"] == (population == "selected"))]
        y = np.array([x["label"] for x in rows])
        enough = len(y) >= 100 and len(set(y)) == 2 and min(int(y.sum()), len(y)-int(y.sum())) >= 5
        metrics[population] = {"n": len(rows), "late": int(y.sum()), "brier_and_calibration_status": "OK" if enough else "N/A: pilot below 100 rows or fewer than 5 per class",
                               "models": {name: {"brier": float(np.mean([(x["probabilities"][name]-x["label"])**2 for x in rows])) if enough else None,
                                                  "calibration": s1.reliability(y, np.array([x["probabilities"][name] for x in rows])) if enough else None} for name in RISK_NAMES}}
    ranking = []
    for state in observations:
        anchor = [x for x in all_rows if x["state_id"] == state["state_id"] and x["anchor"]]
        for a, b in itertools.combinations(anchor, 2):
            entry = {"state_id": state["state_id"], "candidate_a": a["candidate_id"], "candidate_b": b["candidate_id"],
                     "labels": [a["label"], b["label"]], "both_supported": a["supported"] and b["supported"], "models": {}}
            for name in RISK_NAMES:
                pa, pb = a["probabilities"][name], b["probabilities"][name]
                if pa is None or pb is None or a["label"] is None or b["label"] is None:
                    status = "unsupported_or_censored"
                elif a["label"] == b["label"]:
                    status = "outcome_tie_not_informative"
                elif pa == pb:
                    status = "risk_tie"
                else:
                    status = "concordant" if (pa-pb)*(a["label"]-b["label"]) > 0 else "discordant"
                entry["models"][name] = {"probabilities": [pa, pb], "status": status}
            ranking.append(entry)
    return {"scope": "Tiny selected-state candidate feasibility pilot; dependent observations, no significance, generalization or dispatch benefit claim",
            "task_candidate_observations": len(all_rows), "supported_rows": sum(x["supported"] for x in all_rows),
            "selected_rows": sum(x["selected"] for x in all_rows), "metrics": metrics,
            "same_anchor_candidate_pairs": ranking, "severe_group_errors_prespecified_p_0_2_or_0_8": severe,
            "ranking_counts": {name: dict(Counter(x["models"][name]["status"] for x in ranking)) for name in RISK_NAMES},
            "policy_bias": "States selected by historical ALNS and near-deadline forecasts; bounded randomized alternatives reduce neither all selection bias nor establish applicability to arbitrary candidates"}


def main():
    s1.check(not OUTPUT.exists(), "Refuse to overwrite pilot outputs")
    protected = s1.read(ROOT/"data/late_risk/phase10_step2/verification.json")["protected_input_sha256"]
    for folder in ["data/late_risk/phase10_step1", "data/late_risk/phase10_step2"]:
        protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in (ROOT/folder).iterdir() if p.is_file()})
    protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in (ROOT/"research").glob("*.py") if "step3" not in p.name})
    s1.check(all(s1.sha(ROOT/name) == value for name, value in protected.items()), "Protected source changed")
    summary = s1.read(ROOT/"data/simulation/final_validation/summary.json")
    entries = {r["case_id"]: r for r in summary["pairs"]}
    config = {"version": "phase10_step3_v1", "cases_fixed_before_candidate_outcomes": CASES,
              "logging_policy": "alns", "source_split": "Step 1 VAL; previously inspected historical development, not final confirmation",
              "sampling_seed": SEED, "states_per_case_max": STATE_LIMIT, "candidate_count_per_state_max": CANDIDATE_LIMIT,
              "candidate_evaluation_limit_per_state": EVALUATION_LIMIT, "state_scan_pool_limit_per_case": POOL_LIMIT,
              "state_sampling": "First submission in batch; selected anchor not overdue and forecast slack [0,600]; closest to 150 seconds; seeded pool then earliest feasible states in replay",
              "candidate_sampling": "Original plus bounded seeded reorder, singleton-anchor and insertion variants; same anchor and original idle shipper; shared evaluator validates",
              "repeats_per_candidate": 2, "repeat_order": "Forward then reverse candidate order",
              "continuation": "No new dispatch after tested submission. Existing commitments and candidate execute until 17:00; other tasks pending. Only candidate-task outcomes analyzed; no full-day KPI comparison.",
              "scoring": "Original Step 1 TRAIN only, stored isotonic knots, no refit on pilot; all models abstain on failed scope/range/group-support checks",
              "support": {"numeric_marginal_ranges": NUMERIC_SUPPORT, "minimum_train_group_rows": 200, "joint_support_not_proven": True},
              "metric_minimum": {"rows": 100, "positive_and_negative_each": 5, "smaller": "Brier/calibration N/A; dependent anchor-pair ranks descriptive only"},
              "exactness_gate": "Full live replay must equal every field of historical Engine.result; all branches fork complete live state, never a public replay snapshot",
              "integration_design": {"interface": "score_risk(observable_context, validated_solution, risk_version) -> task_scores, support_flags, provenance",
                  "cache_key": "observation cutoff + commitment identity + canonical full plan and starts + graph/model/snapshot + risk version",
                  "placement": "After shared feasibility/scheduling, before optional equal-U/L/T tie-break or heuristic insertion ordering; keep original best-objective selection",
                  "budget": "Count/cache risk calls separately; any additional latency and evaluation-budget effect need a separate experiment",
                  "unsupported_future_trips": "Return probability=null and reason; do not silently extrapolate or alter feasibility",
                  "production_status": "Design only; research feature/scoring adapter is not called by production"}}
    OUTPUT.mkdir(parents=True)
    s1.write(OUTPUT/"pilot_configuration.json", config)
    started = time.perf_counter()
    df = pd.read_parquet(ROOT/"data/late_risk/phase10_step1/dataset.parquet")
    scorer = FrozenRisk(df, s1.read(ROOT/"data/late_risk/phase10_step1/baseline_results.json"))
    captures, replay_audits, source_documents = [], [], {}
    try:
        for case_index, case_id in enumerate(CASES):
            row = entries[case_id]
            s1.check(s1.sha(ROOT/row["path"]) == row["artifact_sha256"], "Pilot historical document changed")
            document = s1.read(ROOT/row["path"]); source_documents[case_id] = document
            print(f"Exact replay audit: {case_id}", flush=True)
            new, audit = audited_replay(document, case_id, case_index, df)
            captures.extend(new); replay_audits.append(audit)
        s1.check(captures, "No valid candidate state; no counterfactual execution")
        # One full continuation from a live fork verifies event ordering beyond
        # current candidate, independently of the short branch outcome checks.
        first = captures[0]
        child, evaluator = fork_exact(first["engine"], first["evaluator"])
        original = source_documents[first["case_id"]]
        print("Full historical continuation from live fork", flush=True)
        control = continue_history(child, evaluator, original["alns"]["decisions"], first["decision_index"])
        s1.check(control == original["alns"]["simulation"], "Fork historical continuation differs")
    except (ValueError, AssertionError, TypeError) as exc:
        s1.write(OUTPUT/"verification.json", {"status": "BLOCKED", "counterfactual_execution": "not started", "reason": str(exc),
                 "replay_audits": replay_audits, "research_code_sha256": s1.sha(Path(__file__))})
        raise
    replay_seconds = time.perf_counter()-started
    observations, outcomes, branch_checks = [], [], []
    feature_seconds = scoring_seconds = branch_seconds = 0.
    for state in captures:
        print(f"Bounded branch pilot: {state['state_id']}", flush=True)
        ctx = state["evaluator"].context()
        obs = {k: state[k] for k in ["state_id", "case_id", "decision_index", "anchor_task", "hidden_digest", "historical_selected_trip_id"]}
        obs["observable_context"] = state["observable_context"]
        obs["candidates"] = []
        for candidate in state["candidates"]:
            tick = time.perf_counter(); rows = candidate_features(ctx, candidate["schedule"], state["engine"]._scenario.service)
            feature_seconds += time.perf_counter()-tick
            task_rows = []
            for row in rows:
                tick = time.perf_counter(); risk = scorer.score(row); scoring_seconds += time.perf_counter()-tick
                task_rows.append({"features": row, "risk": risk})
            obs["candidates"].append({"candidate_id": candidate["candidate_id"], "selected": candidate["selected"],
                                       "plan": candidate["plan"], "tasks": task_rows})
        # Features/risk are frozen before any branch outcome is executed.
        observations.append(canonical(obs))
        repeats = {}
        for repeat in range(2):
            candidates = state["candidates"] if repeat == 0 else list(reversed(state["candidates"]))
            for candidate in candidates:
                tick = time.perf_counter(); result, result_hash = execute_branch(state, candidate); branch_seconds += time.perf_counter()-tick
                key = candidate["candidate_id"]
                if repeat == 0:
                    repeats[key] = (result, result_hash)
                    for row in result:
                        outcomes.append(canonical({"state_id": state["state_id"], "candidate_id": key, "selected": candidate["selected"], **row}))
                    if candidate["selected"]:
                        tasks = {t["task_id"]: t for t in source_documents[state["case_id"]]["alns"]["simulation"]["state"]["tasks"]}
                        s1.check(all(r["actual_pickup_completion"] == utc_time(tasks[r["task_id"]]["pickup_completed_at"]) for r in result), "Selected branch actual pickup differs from history")
                else:
                    s1.check(repeats[key] == (result, result_hash), "Repeated candidate execution differs")
                    branch_checks.append({"state_id": state["state_id"], "candidate_id": key, "repeat_result_sha256": result_hash, "exact_repeat": True})
        s1.check(hidden_digest(state["engine"]) == state["hidden_digest"], "Pilot changed captured parent")
    diagnostics = pilot_diagnostics(observations, outcomes)
    diagnostics["timing_seconds"] = {"replay_and_full_fork_control": replay_seconds, "candidate_feature_build": feature_seconds,
                                      "risk_scoring": scoring_seconds, "all_branch_forks_and_execution": branch_seconds,
                                      "total_wall": time.perf_counter()-started,
                                      "scope": "Descriptive on one host with warm/cold predicted routing caches mixed; not optimizer throughput or controlled speedup"}
    diagnostics["decision"] = "CONDITIONAL GO: valid tiny counterfactual method and feature adapter; sample/ranking evidence insufficient for universal candidate calibration or complex ML/integration"
    provenance = {"research_code_sha256": s1.sha(Path(__file__)), "risk_version": scorer.version,
                  "source_documents": {case: {"path": entries[case]["path"], "sha256": entries[case]["artifact_sha256"]} for case in CASES},
                  "step1_train_only": True, "pilot_outcomes_used_for_fit": False}
    for name, body in [("candidate_observations.json", {"provenance": provenance, "states": observations}),
                       ("counterfactual_outcomes.json", {"provenance": provenance, "candidate_task_outcomes_only": outcomes}),
                       ("diagnostics.json", {"provenance": provenance, **diagnostics})]:
        s1.write(OUTPUT/name, canonical(body))
    s1.check(all(s1.sha(ROOT/name) == value for name, value in protected.items()), "Protected input changed during pilot")
    s1.write(OUTPUT/"verification.json", {"status": "PASS", "provenance": provenance,
        "replay_audits": replay_audits, "full_fork_historical_continuation_exact": True,
        "branch_checks": branch_checks, "states": len(captures), "unique_candidates": len(branch_checks), "executed_candidate_branches": 2*len(branch_checks),
        "checks": {"hidden_state_includes_event_order_and_inflight_progress": True, "parent_and_branch_mutable_state_isolated": True,
                   "traffic_world_preserved": True, "existing_committed_stops_unchanged": True, "selected_branch_pickups_match_history": True,
                   "selected_candidate_features_match_step1": True, "features_and_risk_fixed_before_execution": True,
                   "no_public_snapshot_fork": True, "no_refit_or_future_features": True, "no_full_day_dispatch_benefit_claim": True,
                   "production_and_prior_artifacts_unchanged": True},
        "protected_input_sha256": protected,
        "output_sha256": {p.name: s1.sha(p) for p in OUTPUT.iterdir() if p.is_file()},
        "fork_sharing": "Only immutable traffic edge tuples and read-only routing graph/features/model/snapshots shared; traffic mutable data, Engine objects, routing LRU and lock isolated",
        "scope": "Research-only private-state adapter tied to current Engine/Traffic versions; not a public production checkpoint API"})
    print(json.dumps({"status": "PASS", "states": len(captures), "unique_candidates": len(branch_checks), "branch_executions": 2*len(branch_checks)}), flush=True)


if __name__ == "__main__":
    main()
