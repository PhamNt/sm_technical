"""Final bounded disagreement study. No training or production integration.

Run: .venv/Scripts/python.exe -B -m research.late_risk_step4
Preserves Step 1--3; writes only five Step 4 artifacts. Reuses the exact Step 3
fork/execution helpers. Selection freezes before the first new branch execution.
"""
from __future__ import annotations

import itertools
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from research import late_risk_step1 as s1
from research import late_risk_step3 as s3
from backend.routing.service import RoutingService
from simulation.domain import TripPlan, StopPlan, utc_time
from simulation.engine import SimulationEngine
from simulation.solution import SolutionEvaluator
from simulation.traffic_v2 import IndependentTrafficV2

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/late_risk/phase10_step4"
CASES = ["n60_d15_g11004_t7301", "n100_d30_g11002_t7304",
         "n140_d30_g11005_t7302", "n180_d15_g11003_t7305"]
SEED = 91004
STATES_PER_CASE, MAX_CANDIDATES = 10, 4
MAX_FOCUS, MAX_CONTROL = 16, 8
PROB_MARGIN, SLACK_MARGIN_SECONDS = .05, 30.
SLACK, GLOBAL, GROUP = s3.RISK_NAMES


def protocol():
    return {
        "version": "phase10_step4_v1", "cases": CASES, "logging_policy": "alns",
        "development_scope": "Existing inspected seeds 11002..11005 and 7301/7302/7304/7305, all four cases excluded cross-block cells in Step 1. No new final/Phase 11 seeds.",
        "seed": SEED, "max_surveyed_decision_states": 40, "max_states_per_case": STATES_PER_CASE,
        "max_validated_scored_candidates_per_state": MAX_CANDIDATES,
        "state_eligibility": "First submission of a historical dispatch batch, NYC hour >=9 and <15, selected anchor still before deadline and forecast slack [0,900]; anchor closest to 150 seconds; uniform seeded sample of <=10 eligible indices per case",
        "proposal_rule": "Original, single-prefix+anchor, double-prefix+anchor, shuffled-original (singleton anchor if original order unchanged); <=4 unique complete plans evaluated; no retry/fill after invalid proposal",
        "prefix_design": "At most six lowest-quantity visible pending tasks (seeded ties), excluding anchor. <=6 single and <=30 ordered-double partial-prefix ETA probes using current predicted routes/known ready/service, no return/horizon validation or risk scoring of probes. Choose single/double pair lexicographically: both anchor slacks [0,300), then both [-300,600], then later-position finishes earlier, then ETA gap closest to 60 seconds, then seeded tie. Probes are not executed candidates.",
        "candidate_support": "Reuse Step 3: due-now idle empty depot, TRAIN marginal feature bounds, observed group >=200 TRAIN rows. Unsupported scores null. No pilot refit.",
        "disagreement": {"primary": "Same anchor/same state, both supported, signs of calibrated slack and group probability differences opposite; abs difference >=0.05 for each method",
                          "secondary": "Global/group robust reversals; raw-slack/group reversals also recorded, requiring raw slack gap >=30 seconds and group probability gap >=0.05",
                          "close_or_tied": "abs probability gap <0.05; not claimed as reliable discrimination or inferential uncertainty estimate"},
        "cohort_selection": "Draw <=8 control states uniformly from all admitted states with >=2 supported anchor candidates before inspecting disagreement flags; then draw <=16 robust slack/group-disagreement states from remaining pool. Record disagreements also present in control. No outcome-based resampling.",
        "execution_budget": {"max_selected_states": MAX_CONTROL+MAX_FOCUS, "max_unique_candidate_branches": (MAX_CONTROL+MAX_FOCUS)*MAX_CANDIDATES,
                             "repeat_rule": "Repeat every fifth selected state, indices 0,5,..., in reverse candidate order; at most 20 extra candidate executions",
                             "continuation": "Exactly Step 3: no new dispatch; immutable existing commitments and candidate execute to fixed horizon"},
        "metrics": {"primary": "Within-state same-anchor disagreements: which method picks observed on-time vs late; ties explicit. Also compare lateness seconds and actual completion separately, no weighted aggregate.",
                    "candidate_level": "Report each trip's task set, completed/late count and sum lateness. Candidate-level comparisons only for identical task sets in same state; no full-day U/L/T.",
                    "dependence": "Pairs within state, states within demand/traffic worlds, workload prefixes dependent; report state/environment summaries, no significance or IID intervals",
                    "support": "All surveyed proposals included in coverage, unsupported not imputed",
                    "small_sample": "No calibration/generalization claims; ranking evidence alone need not justify complex modeling"},
        "stop_conditions": ["Stop after four fixed historical case replays and <=40 sampled states even if no disagreements",
                            "No budget expansion, no TEST tuning, no baseline refit", "Exact historical replay/fork/isolation/repeat mismatch blocks further execution"],
        "final_gate": {"GO FOR MODELING": "Consistent non-slack selection benefit across >=3 distinct development seed pairs, >=6 outcome-informative states and >=10 primary outcome-discordant robust-disagreement pairs, group wins overall and in more environments than slack, and independent reason simple residual groups inadequate; not automatic from a numeric win count",
                       "GO FOR SIMPLE RISK": "Same bounded consistency evidence for candidate choices, but no reason for a complex model",
                       "STOP LATE RISK": "No supported robust disagreements, or direction consistently favors slack, or prohibitive cost",
                       "INCONCLUSIVE": "Other ambiguous/low-support/mixed findings; recommend ending extension within current thesis scope, no autonomous expansion"},
    }


def pair_diagnostic(a, b, anchor):
    aa = next(r for r in a["tasks"] if r["features"]["task_id"] == anchor)
    bb = next(r for r in b["tasks"] if r["features"]["task_id"] == anchor)
    output = {"candidate_a": a["candidate_id"], "candidate_b": b["candidate_id"], "task_id": anchor,
              "same_task_set": sorted(r["features"]["task_id"] for r in a["tasks"]) == sorted(r["features"]["task_id"] for r in b["tasks"]),
              "both_supported": aa["risk"]["supported"] and bb["risk"]["supported"]}
    if not output["both_supported"]:
        return {**output, "robust_disagreement": False, "reason": "unsupported", "strict_reversal": None,
                "weak_reversal": False, "close_or_tied": None}
    p, q = aa["risk"]["probabilities"], bb["risk"]["probabilities"]
    ds, dg, dp = p[SLACK]-q[SLACK], p[GROUP]-q[GROUP], p[GLOBAL]-q[GLOBAL]
    ds_raw = aa["features"]["predicted_slack_seconds"]-bb["features"]["predicted_slack_seconds"]
    strict = ds*dg < 0
    robust = strict and abs(ds) >= PROB_MARGIN and abs(dg) >= PROB_MARGIN
    changed = {key: [aa["features"][key], bb["features"][key]] for key in
               ["predicted_slack_seconds", "stop_position", "trip_stop_count", "trip_predicted_travel_seconds", "trip_predicted_waiting_seconds",
                "stop_position_band", "trip_stop_count_band", "trip_predicted_travel_band"] if aa["features"][key] != bb["features"][key]}
    return {**output, "probabilities_a": p, "probabilities_b": q, "slack_probability_gap": ds,
            "group_probability_gap": dg, "global_probability_gap": dp, "raw_slack_gap_seconds": ds_raw,
            "strict_reversal": strict, "robust_disagreement": robust, "weak_reversal": strict and not robust,
            "global_group_robust_disagreement": dp*dg < 0 and abs(dp) >= PROB_MARGIN and abs(dg) >= PROB_MARGIN,
            "raw_slack_group_robust_disagreement": ds_raw*dg > 0 and abs(ds_raw) >= SLACK_MARGIN_SECONDS and abs(dg) >= PROB_MARGIN,
            "close_or_tied": abs(ds) < PROB_MARGIN or abs(dg) < PROB_MARGIN,
            "changed_features": changed, "interpretation": "Joint feature changes documented; not causal attribution to a single feature"}


def audit_step3():
    states = s1.read(ROOT/"data/late_risk/phase10_step3/candidate_observations.json")["states"]
    counts, rows = Counter(), []
    for state in states:
        for a, b in itertools.combinations(state["candidates"], 2):
            common = set(r["features"]["task_id"] for r in a["tasks"]) & set(r["features"]["task_id"] for r in b["tasks"])
            for tid in sorted(common):
                task = next(r["features"] for r in a["tasks"] if r["features"]["task_id"] == tid)
                if task["already_overdue_at_decision"]:
                    continue
                row = {"state_id": state["state_id"], **pair_diagnostic(a, b, tid)}
                rows.append(row)
                counts["comparable_task_pairs"] += int(row["both_supported"])
                counts["strict_reversal"] += int(bool(row["strict_reversal"]))
                counts["robust_disagreement"] += int(row["robust_disagreement"])
                counts["close_or_tied"] += int(bool(row["close_or_tied"]))
    return {"source": "Step 3 candidate observations only; outcomes not used", "counts": dict(counts), "pairs": rows}


def choose_indices(document, case_index):
    tasks = {t["task_id"]: t for t in document["scenario"]["tasks"]}
    eligible, previous = [], None
    for index, decision in enumerate(document["alns"]["decisions"]):
        first = decision["now"] != previous
        previous = decision["now"]
        now = utc_time(decision["now"])
        hour = s1.instant(decision["now"]).hour
        choices = []
        if first and 9 <= hour < 15:
            for tid, forecast in decision["predicted_pickup_completions"].items():
                deadline = utc_time(tasks[tid]["deadline"])
                slack = (deadline-utc_time(forecast)).total_seconds()
                if now < deadline and 0 <= slack <= 900:
                    choices.append((abs(slack-150), tid))
        if choices:
            eligible.append((index, min(choices)[1]))
    rng = random.Random(SEED+case_index)
    return dict(rng.sample(eligible, min(STATES_PER_CASE, len(eligible)))), len(eligible)


def stops_for_tasks(ctx, tids):
    stops = []
    for tid in tids:
        shop = ctx.tasks[tid]["shop_id"]
        if stops and stops[-1].location_id == shop:
            stops[-1] = StopPlan(shop, tuple(sorted((*stops[-1].task_ids, tid))))
        else:
            stops.append(StopPlan(shop, (tid,)))
    return tuple(stops)


def prefix_eta(ctx, evaluator, stops):
    # Partial-prefix observable forecast only: no risk call, traffic world,
    # return leg, full plan evaluation or outcome. At most 36 probes/state.
    clock, origin = ctx.now, "depot"
    from datetime import timedelta
    for stop in stops:
        tasks = [ctx.tasks[t] for t in stop.task_ids]
        clock += timedelta(seconds=evaluator.route_seconds(ctx, origin, stop.location_id))
        clock = max(clock, max(utc_time(t["ready_time"]) for t in tasks))
        clock += timedelta(seconds=evaluator.service.pickup(sum(t["quantity"] for t in tasks)))
        origin = stop.location_id
    return clock


def propose_four(ctx, evaluator, original, anchor, seed):
    rng = random.Random(seed)
    pending = [tid for tid, t in ctx.tasks.items() if tid != anchor and t["status"] == "PENDING" and not t["assigned_trip"]]
    ties = {tid: rng.random() for tid in sorted(pending)}
    pending.sort(key=lambda tid: (ctx.tasks[tid]["quantity"], ties[tid], tid))
    pool = pending[:6]
    capacity = ctx.shippers[original.shipper_id]["capacity"]
    singles, doubles = [], []
    probes = 0
    for length in [1, 2]:
        for prefix in itertools.permutations(pool, length):
            tids = (*prefix, anchor)
            if sum(ctx.tasks[t]["quantity"] for t in tids) > capacity:
                continue
            stops = stops_for_tasks(ctx, tids)
            end = prefix_eta(ctx, evaluator, stops); probes += 1
            item = {"prefix": prefix, "stops": stops, "end": end,
                    "slack": (utc_time(ctx.tasks[anchor]["deadline"])-end).total_seconds()}
            (singles if length == 1 else doubles).append(item)
    chosen = []
    options = []
    for a, b in itertools.product(singles, doubles):
        if set(a["prefix"]) & set(b["prefix"]):
            continue
        # We want different stop-position groups but similar forecast slack.
        both_near = 0 <= a["slack"] < 300 and 0 <= b["slack"] < 300
        both_broad = -300 <= a["slack"] <= 600 and -300 <= b["slack"] <= 600
        gap = (a["end"]-b["end"]).total_seconds()
        key = (not both_near, not both_broad, not (gap > 0), abs(gap-60), rng.random())
        options.append((key, a, b))
    if options:
        _, a, b = min(options, key=lambda x: x[0]); chosen = [a, b]
    else:
        if singles:
            chosen.append(min(singles, key=lambda x: (abs(x["slack"]-150), x["prefix"])))
        if doubles:
            chosen.append(min(doubles, key=lambda x: (abs(x["slack"]-150), x["prefix"])))
    proposals = [("historical_selected", original)]
    proposals.extend(("single_prefix" if len(x["prefix"]) == 1 else "double_prefix", TripPlan(original.shipper_id, x["stops"])) for x in chosen)
    shuffled = list(original.stops); rng.shuffle(shuffled)
    alternative = TripPlan(original.shipper_id, tuple(shuffled))
    if alternative == original:
        alternative = TripPlan(original.shipper_id, (StopPlan(ctx.tasks[anchor]["shop_id"], (anchor,)),))
    proposals.append(("shuffled_or_singleton", alternative))
    seen, result = set(), []
    for origin, plan in proposals:
        identity = s3.digest(plan)
        if identity not in seen:
            seen.add(identity); result.append((origin, plan))
    s1.check(len(result) <= 4 and probes <= 36, "Candidate/probe budget exceeded")
    return result, probes


def survey_case(document, case_id, case_index, scorer, df):
    scenario = s3.scenario_from_document(document)
    routing = RoutingService.from_artifacts()
    engine = SimulationEngine(scenario, routing, IndependentTrafficV2(routing._graph, seed=scenario.traffic_seed))
    evaluator = SolutionEvaluator(engine.planner(), engine.depot.location_id, scenario.service)
    indices, eligible_count = choose_indices(document, case_index)
    observations, captures, previous = [], {}, None
    feature_seconds = scoring_seconds = 0.
    for index, decision in enumerate(document["alns"]["decisions"]):
        if decision["now"] != previous:
            engine.advance(decision["now"]); previous = decision["now"]
        if index in indices:
            anchor = indices[index]; ctx = evaluator.context()
            proposals, probes = propose_four(ctx, evaluator, s3.plan_from_decision(decision), anchor, SEED+case_index*1000+index)
            candidates, records, invalid = [], [], []
            for origin, plan in proposals:
                evaluated = evaluator.evaluate(ctx, (plan,))
                if evaluated is None or evaluated.schedules[0].start != ctx.now:
                    invalid.append({"origin": origin, "plan": s3.canonical(plan), "reason": "shared_evaluator_no_valid_due_now_schedule"})
                    continue
                scheduled = evaluated.schedules[0]
                tick = time.perf_counter(); features = s3.candidate_features(ctx, scheduled, scenario.service); feature_seconds += time.perf_counter()-tick
                rows = []
                for row in features:
                    tick = time.perf_counter(); risk = scorer.score(row); scoring_seconds += time.perf_counter()-tick
                    rows.append({"features": row, "risk": risk})
                    if plan == s3.plan_from_decision(decision):
                        historical = df.loc[df.case_id.eq(case_id) & df.algorithm.eq("alns") & df.task_id.eq(row["task_id"])].iloc[0]
                        for key, value in row.items():
                            if key in historical.index:
                                expected = historical[key]
                                s1.check(abs(value-expected) <= 1e-8 if isinstance(value, float) else value == expected, f"Step 1 candidate feature mismatch: {key}")
                identity = s3.digest(plan)[:16]
                candidates.append({"plan": plan, "schedule": scheduled, "selected": origin == "historical_selected", "candidate_id": identity})
                records.append({"candidate_id": identity, "origin": origin, "selected": origin == "historical_selected", "plan": plan, "tasks": rows})
            state_id = f"{case_id}:d{index}"
            pairs = [pair_diagnostic(a, b, anchor) for a, b in itertools.combinations(records, 2)]
            supported_anchors = sum(next(row for row in c["tasks"] if row["features"]["task_id"] == anchor)["risk"]["supported"] for c in records)
            obs = {"state_id": state_id, "case_id": case_id, "decision_index": index, "anchor_task": anchor,
                   "decision_time": decision["now"], "demand_seed": document["summary"]["demand_seed"], "traffic_seed": scenario.traffic_seed,
                   "candidates": records, "pairs": pairs, "partial_prefix_eta_probes": probes,
                   "complete_plan_evaluations": len(proposals), "invalid_proposals": invalid,
                   "admitted": supported_anchors >= 2, "has_robust_disagreement": any(p["robust_disagreement"] for p in pairs),
                   "observable_context": ctx.observation}
            if obs["admitted"]:
                child, child_eval = s3.fork_exact(engine, evaluator)
                captures[state_id] = {"state_id": state_id, "case_id": case_id, "engine": child, "evaluator": child_eval,
                                      "hidden_digest": s3.hidden_digest(child), "candidates": candidates}
                obs["hidden_digest"] = captures[state_id]["hidden_digest"]
            observations.append(s3.canonical(obs))
        s3.replay_submit(engine, evaluator, decision)
    engine.advance(scenario.horizon)
    s1.check(engine.result() == document["alns"]["simulation"], "Exact source replay failed; stop Step 4")
    for capture in captures.values():
        s1.check(s3.hidden_digest(capture["engine"]) == capture["hidden_digest"], "Parent changed during replay")
    audit = {"case_id": case_id, "source_replay_exact": True, "result_sha256": s3.digest(engine.result()),
             "eligible_states": eligible_count, "surveyed_states": len(observations), "admitted_states": len(captures),
             "feature_seconds": feature_seconds, "risk_scoring_seconds": scoring_seconds}
    return observations, captures, audit


def select_cohorts(states):
    eligible = sorted((s for s in states if s["admitted"]), key=lambda x: x["state_id"])
    # Control drawn first from all admitted states; flag is not part of sampling.
    rng = random.Random(SEED+100000)
    control = rng.sample([s["state_id"] for s in eligible], min(MAX_CONTROL, len(eligible)))
    remaining = [s["state_id"] for s in eligible if s["state_id"] not in control and s["has_robust_disagreement"]]
    focus = rng.sample(remaining, min(MAX_FOCUS, len(remaining)))
    return {sid: "random_control" for sid in sorted(control)} | {sid: "disagreement_focus" for sid in sorted(focus)}


def outcome_preference(a, b, key, tolerance=0.):
    if a[key] is None or b[key] is None:
        return "unknown_or_censored"
    delta = a[key]-b[key]
    return "a" if delta < -tolerance else "b" if delta > tolerance else "tie"


def comparisons(states, executed, cohorts):
    truth = {(row["state_id"], row["candidate_id"], row["task_id"]): row for row in executed}
    results, trip_summaries, same_sets = [], [], []
    for state in states:
        if state["state_id"] not in cohorts:
            continue
        sid = state["state_id"]
        for candidate in state["candidates"]:
            rows = [truth[(sid, candidate["candidate_id"], r["features"]["task_id"])] for r in candidate["tasks"]]
            trip_summaries.append({"state_id": sid, "candidate_id": candidate["candidate_id"], "cohort": cohorts[sid],
                                   "task_ids": sorted(r["task_id"] for r in rows), "n_tasks": len(rows),
                                   "n_observed_completed": sum(r["completion_observed"] for r in rows),
                                   "n_observed_late": sum(r["observed_late_label"] or 0 for r in rows),
                                   "sum_observed_lateness_seconds": sum(r["lateness_seconds"] or 0 for r in rows),
                                   "scope": "Candidate-task set only; not whole-day objective and not comparable across unequal task sets"})
        for pair in state["pairs"]:
            a = truth[(sid, pair["candidate_a"], state["anchor_task"])]
            b = truth[(sid, pair["candidate_b"], state["anchor_task"])]
            row = {"state_id": sid, "case_id": state["case_id"], "cohort": cohorts[sid],
                   "environment": f"g{state['demand_seed']}:t{state['traffic_seed']}", **pair,
                   "outcome_a": a, "outcome_b": b,
                   "better_observed_late_label": outcome_preference(a, b, "observed_late_label"),
                   "better_lateness_seconds": outcome_preference(a, b, "lateness_seconds", 1.),
                   "earlier_actual_pickup": "unknown_or_censored" if not a["completion_observed"] or not b["completion_observed"] else
                       "a" if utc_time(a["actual_pickup_completion"]) < utc_time(b["actual_pickup_completion"]) else
                       "b" if utc_time(a["actual_pickup_completion"]) > utc_time(b["actual_pickup_completion"]) else "tie",
                   "method_choices": {}}
            for method in s3.RISK_NAMES:
                if not pair["both_supported"]:
                    row["method_choices"][method] = "unsupported"
                else:
                    gap = pair["probabilities_a"][method]-pair["probabilities_b"][method]
                    row["method_choices"][method] = "too_close_or_tied" if abs(gap) < PROB_MARGIN else "a" if gap < 0 else "b"
            results.append(row)
            if pair["same_task_set"]:
                ta = next(r for r in trip_summaries if r["state_id"] == sid and r["candidate_id"] == pair["candidate_a"])
                tb = next(r for r in trip_summaries if r["state_id"] == sid and r["candidate_id"] == pair["candidate_b"])
                same_sets.append({"state_id": sid, "candidate_a": pair["candidate_a"], "candidate_b": pair["candidate_b"],
                                  "task_ids": ta["task_ids"], "late_count_difference_a_minus_b": ta["n_observed_late"]-tb["n_observed_late"],
                                  "lateness_seconds_difference_a_minus_b": ta["sum_observed_lateness_seconds"]-tb["sum_observed_lateness_seconds"],
                                  "no_weighted_winner_or_fleet_claim": True})
    def aggregate(rows):
        counts = Counter()
        for r in rows:
            if not r["robust_disagreement"]:
                continue
            counts["robust_disagreement_pairs"] += 1
            for key, target in [("better_observed_late_label", "primary_binary"), ("better_lateness_seconds", "secondary_lateness")]:
                better = r[key]
                if better == "tie":
                    counts[f"{target}:tie"] += 1
                elif better == "unknown_or_censored":
                    counts[f"{target}:unknown"] += 1
                elif better == r["method_choices"][GROUP]:
                    counts[f"{target}:group_better"] += 1
                elif better == r["method_choices"][SLACK]:
                    counts[f"{target}:slack_better"] += 1
        return dict(counts)
    robust = [r for r in results if r["robust_disagreement"]]
    environments = {name: aggregate([r for r in results if r["environment"] == name]) for name in sorted({r["environment"] for r in results})}
    state_results = {sid: aggregate([r for r in results if r["state_id"] == sid]) for sid in sorted(cohorts)}
    method_ranking = {}
    for cohort in ["all", "random_control", "disagreement_focus"]:
        method_ranking[cohort] = {}
        for method in s3.RISK_NAMES:
            count = Counter()
            for row in results:
                if cohort != "all" and row["cohort"] != cohort:
                    continue
                count["anchor_pairs"] += 1
                better, chosen = row["better_observed_late_label"], row["method_choices"][method]
                status = "outcome_tie" if better == "tie" else "unknown_or_censored" if better == "unknown_or_censored" else \
                         chosen if chosen in ["unsupported", "too_close_or_tied"] else "concordant" if chosen == better else "discordant"
                count[status] += 1
            method_ranking[cohort][method] = dict(count)
    counts = aggregate(results)
    informative = counts.get("primary_binary:group_better", 0)+counts.get("primary_binary:slack_better", 0)
    favored = sum(x.get("primary_binary:group_better", 0) > x.get("primary_binary:slack_better", 0) for x in environments.values())
    opposed = sum(x.get("primary_binary:group_better", 0) < x.get("primary_binary:slack_better", 0) for x in environments.values())
    informative_states = sum(x.get("primary_binary:group_better", 0)+x.get("primary_binary:slack_better", 0) > 0 for x in state_results.values())
    if not robust:
        gate = "STOP LATE RISK"
        reason = "No supported robust slack/group ranking disagreement executed within fixed budget. No case for additional complexity from this study."
    elif informative >= 10 and informative_states >= 6 and favored >= 3 and favored > opposed and counts.get("primary_binary:group_better", 0) > counts.get("primary_binary:slack_better", 0):
        gate = "GO FOR SIMPLE RISK"
        reason = "Prespecified bounded consistency criterion met; simple grouped residual already gives the signal, no independent reason to train a complex model. Integration would require a separate approval/experiment."
    elif informative >= 10 and informative_states >= 6 and opposed >= 3 and opposed > favored and counts.get("primary_binary:slack_better", 0) > counts.get("primary_binary:group_better", 0):
        gate = "STOP LATE RISK"
        reason = "Candidate binary selection direction consistently favors slack across development environments."
    else:
        gate = "INCONCLUSIVE"
        reason = "Insufficient or mixed outcome-discordant evidence across environments. Recommend stopping extension within current thesis scope, not expanding automatically."
    return {"primary_robust_disagreement_counts": counts, "by_environment": environments, "by_state": state_results,
            "outcome_informative_robust_disagreement_states": informative_states,
            "method_anchor_ranking_by_cohort": method_ranking,
            "by_cohort": {name: aggregate([r for r in results if r["cohort"] == name]) for name in ["random_control", "disagreement_focus"]},
            "all_anchor_pairs": results, "candidate_task_set_summaries": trip_summaries,
            "same_task_set_candidate_comparisons_only": same_sets, "gate": gate, "gate_reason": reason,
            "policy_scope": "Task-level selection within shared state/world. Different task sets are not fleet-level choices. No full-day policy benefit or significance claimed.",
            "dependency_warning": "Shared state pairs, workload prefixes and reused development worlds are correlated. Counts are not independent trials."}


def main():
    s1.check(not OUTPUT.exists(), "Refuse to overwrite Step 4")
    protected = s1.read(ROOT/"data/late_risk/phase10_step3/verification.json")["protected_input_sha256"]
    for folder in ["data/late_risk/phase10_step1", "data/late_risk/phase10_step2", "data/late_risk/phase10_step3"]:
        protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in (ROOT/folder).iterdir() if p.is_file()})
    protected.update({p.relative_to(ROOT).as_posix(): s1.sha(p) for p in (ROOT/"research").glob("*.py") if "step4" not in p.name})
    s1.check(all(s1.sha(ROOT/name) == value for name, value in protected.items()), "Prior artifacts/source changed")
    config = {**protocol(), "code_sha256": s1.sha(Path(__file__)),
              "step3_fork_code_sha256": s1.sha(ROOT/"research/late_risk_step3.py"), "protected_input_sha256": protected}
    OUTPUT.mkdir(parents=True)
    s1.write(OUTPUT/"preregistered_configuration.json", config)
    config_hash = s1.sha(OUTPUT/"preregistered_configuration.json")
    clock = time.perf_counter()
    df = pd.read_parquet(ROOT/"data/late_risk/phase10_step1/dataset.parquet")
    scorer = s3.FrozenRisk(df, s1.read(ROOT/"data/late_risk/phase10_step1/baseline_results.json"))
    step3_audit = audit_step3()
    entries = {r["case_id"]: r for r in s1.read(ROOT/"data/simulation/final_validation/summary.json")["pairs"]}
    observations, captures, audits, documents = [], {}, [], {}
    for index, case in enumerate(CASES):
        entry = entries[case]
        s1.check(s1.sha(ROOT/entry["path"]) == entry["artifact_sha256"], "Historical case changed")
        document = s1.read(ROOT/entry["path"]); documents[case] = document
        print(f"Observable candidate survey and exact replay: {case}", flush=True)
        obs, cap, audit = survey_case(document, case, index, scorer, df)
        observations.extend(obs); captures.update(cap); audits.append(audit)
    s1.check(len(observations) <= 40 and all(len(s["candidates"]) <= 4 for s in observations), "State/candidate hard cap exceeded")
    cohorts = select_cohorts(observations)
    proposal_tasks = [r for s in observations for c in s["candidates"] for r in c["tasks"]]
    pair_counts = Counter()
    for state in observations:
        for pair in state["pairs"]:
            for key in ["both_supported", "strict_reversal", "robust_disagreement", "weak_reversal", "close_or_tied", "global_group_robust_disagreement", "raw_slack_group_robust_disagreement"]:
                pair_counts[key] += int(bool(pair.get(key)))
    ranking = {"preregistered_configuration_sha256": config_hash, "risk_version": scorer.version,
               "step3_observable_audit": step3_audit, "states": observations, "replay_audits": audits,
               "selection_manifest_frozen_before_new_branches": cohorts,
               "counts": {"surveyed_states": len(observations), "admitted_states": len(captures),
                          "complete_plan_evaluations": sum(s["complete_plan_evaluations"] for s in observations),
                          "valid_candidates": sum(len(s["candidates"]) for s in observations),
                          "partial_prefix_eta_probes": sum(s["partial_prefix_eta_probes"] for s in observations),
                          "task_candidate_rows": len(proposal_tasks), "supported_task_candidate_rows": sum(r["risk"]["supported"] for r in proposal_tasks),
                          "robust_disagreement_states": sum(s["has_robust_disagreement"] for s in observations),
                          "selected_cohorts": dict(Counter(cohorts.values())), "anchor_pair_counts": dict(pair_counts)},
               "unsupported_reasons": dict(Counter(reason for r in proposal_tasks for reason in r["risk"]["unsupported_reasons"])),
               "outcome_blinding": "No new branch executed before this file was written. Selection depends only on observable features, frozen TRAIN scores, seeded rules; historical outcomes only used by replay/feature integrity gates.",
               "survey_seconds": time.perf_counter()-clock}
    s1.write(OUTPUT/"candidate_ranking_diagnostics.json", s3.canonical(ranking))
    selection_hash = s1.sha(OUTPUT/"candidate_ranking_diagnostics.json")
    branch_clock = time.perf_counter(); executed, checks = [], []
    for position, sid in enumerate(sorted(cohorts)):
        capture = captures[sid]
        print(f"Counterfactual {position+1}/{len(cohorts)}: {cohorts[sid]} {sid}", flush=True)
        repeated = position % 5 == 0
        first = {}
        for repeat in range(2 if repeated else 1):
            candidates = capture["candidates"] if repeat == 0 else list(reversed(capture["candidates"]))
            for candidate in candidates:
                truth, result_hash = s3.execute_branch(capture, candidate)
                key = candidate["candidate_id"]
                if repeat == 0:
                    first[key] = (truth, result_hash)
                    executed.extend(s3.canonical({"state_id": sid, "case_id": capture["case_id"], "candidate_id": key,
                                                  "cohort": cohorts[sid], **row}) for row in truth)
                    if candidate["selected"]:
                        source = {t["task_id"]: t for t in documents[capture["case_id"]]["alns"]["simulation"]["state"]["tasks"]}
                        s1.check(all(r["actual_pickup_completion"] == utc_time(source[r["task_id"]]["pickup_completed_at"]) for r in truth), "Selected trip outcome differs from history")
                    checks.append({"state_id": sid, "candidate_id": key, "result_sha256": result_hash, "repeated": repeated})
                else:
                    s1.check(first[key] == (truth, result_hash), "Repeated branch differs")
        s1.check(s3.hidden_digest(capture["engine"]) == capture["hidden_digest"], "Parent mutation")
    branch_seconds = time.perf_counter()-branch_clock
    result = comparisons(observations, executed, cohorts)
    result["computational_cost_seconds"] = {"source_replay_and_candidate_survey": ranking["survey_seconds"],
        "feature_build": sum(a["feature_seconds"] for a in audits), "risk_scoring": sum(a["risk_scoring_seconds"] for a in audits),
        "counterfactual_fork_and_execution": branch_seconds, "total_wall": time.perf_counter()-clock,
        "scope": "Research wall-clock only; includes mixed prediction cache conditions, no controlled throughput claim"}
    provenance = {"configuration_sha256": config_hash, "frozen_selection_sha256": selection_hash,
                  "code_sha256": config["code_sha256"], "risk_version": scorer.version, "pilot_outcome_refit": False}
    s1.write(OUTPUT/"counterfactual_observations.json", {"provenance": provenance, "task_candidate_outcomes": executed,
             "unique_branch_checks": checks, "continuation": config["execution_budget"]["continuation"]})
    s1.write(OUTPUT/"comparison_results.json", {"provenance": provenance, **result})
    s1.check(s1.sha(OUTPUT/"preregistered_configuration.json") == config_hash and s1.sha(OUTPUT/"candidate_ranking_diagnostics.json") == selection_hash, "Preregistration/selection changed after outcomes")
    s1.check(all(s1.sha(ROOT/name) == value for name, value in protected.items()), "Protected input modified")
    unique = len(checks); repeats = sum(c["repeated"] for c in checks)
    s1.write(OUTPUT/"verification.json", {"status": "PASS", "provenance": provenance,
        "counts": {"surveyed_states": len(observations), "executed_states": len(cohorts), "unique_candidate_branches": unique,
                   "repeat_candidate_executions": repeats, "total_candidate_executions": unique+repeats, "candidate_task_outcomes": len(executed)},
        "checks": {"preregistration_and_selection_before_counterfactuals": True, "hard_budgets_respected": True,
                   "four_exact_source_replays": True, "step3_exact_fork_used_unchanged": True, "parent_isolation_and_immutable_commitments": True,
                   "sampled_repeats_exact": True, "selected_trips_match_historical_pickup": True,
                   "no_future_features_or_outcome_selection_or_refit": True, "prior_artifacts_production_unchanged": True,
                   "task_level_separated_from_candidate_set_and_whole_day": True},
        "protected_input_sha256": protected,
        "output_sha256": {p.name: s1.sha(p) for p in OUTPUT.iterdir() if p.is_file()},
        "final_gate": result["gate"], "phase11_started": False})
    print(json.dumps({"status": "PASS", "gate": result["gate"], "states": len(cohorts), "unique_branches": unique,
                      "primary_disagreement_results": result["primary_robust_disagreement_counts"]}), flush=True)


if __name__ == "__main__":
    main()
