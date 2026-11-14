"""Descriptive summaries for the fixed correlated 48-case subset; no tuning."""
import json
from collections import Counter

import numpy as np

from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.validate_alns_experiments import percentile
from simulation.validate_alns_multiseed import OUTPUT, CELLS, cell_id, ensure_frozen

METRICS = ("unserved_tasks","total_lateness_seconds","total_simulated_actual_travel_seconds",
           "on_time_completed_tasks","late_completed_tasks","total_travel_distance_m","number_of_trips","total_predicted_travel_seconds")


def distribution(values):
    return {"mean":float(np.mean(values)),"median":float(np.median(values)),"p10":float(np.percentile(values,10)),
            "p90":float(np.percentile(values,90)),"min":float(min(values)),"max":float(max(values)),
            "negative":sum(v < 0 for v in values),"zero":sum(v == 0 for v in values),"positive":sum(v > 0 for v in values)}


def summarize(rows):
    counts = Counter(r["alns_lexicographic_outcome"] for r in rows)
    result = {"cases":len(rows),"win_tie_loss":[counts["win"],counts["tie"],counts["loss"]],
              "paired_differences_alns_minus_greedy":{k:distribution([r["delta_alns_minus_greedy"][k] for r in rows]) for k in METRICS}}
    for name in ("greedy","alns"):
        result[name] = {"mean_kpi":{k:float(np.mean([r[name]["kpi"][k] for r in rows])) for k in METRICS},
                        "planner_seconds_sum":sum(r[name]["runtime"]["planner_seconds"] for r in rows),
                        "total_seconds_sum":sum(r[name]["runtime"]["total_execution_seconds"] for r in rows),
                        "solution_evaluations":sum(r[name]["counts"]["solution_evaluations"] for r in rows)}
    return result


def groups(rows,keys):
    distinct = sorted({tuple(r[k] for k in keys) for r in rows})
    return {"/".join(map(str,values)):summarize([r for r in rows if tuple(r[k] for k in keys) == values]) for values in distinct}


def seed_contrasts(rows,factor,low,high,other_factor):
    blocks = {}
    for row in rows:
        blocks.setdefault((row["tasks"],row["deadline_minutes"],row[other_factor]),{})[row[factor]] = row
    assert len(blocks) == 24 and all(set(v) == {low,high} for v in blocks.values())
    result = {"blocks":24,"contrast":f"{factor} {high} minus {low}, matched workload/deadline/{other_factor}",
              "scope":"Descriptive matched contrasts, shared seeds imply dependence"}
    for name in ("greedy","alns"):
        result[name] = {k:distribution([v[high][name]["kpi"][k]-v[low][name]["kpi"][k] for v in blocks.values()]) for k in METRICS[:3]}
    result["change_in_alns_minus_greedy_effect"] = {k:distribution([v[high]["delta_alns_minus_greedy"][k]-v[low]["delta_alns_minus_greedy"][k] for v in blocks.values()]) for k in METRICS[:3]}
    return result


def task_evidence(doc,tid):
    result = {"task_id":tid}
    for name in ("greedy","alns"):
        run = doc[name]
        task = next(t for t in run["simulation"]["state"]["tasks"] if t["task_id"] == tid)
        decision = next((d for d in run["decisions"] if tid in d["task_ids"]),None)
        predicted = decision["predicted_pickup_completions"][tid] if decision else None
        actual = task["pickup_completed_at"]
        result[name] = {"status":task["status"],"quantity":task["quantity"],"release":task["release_time"],"ready":task["ready_time"],
                        "deadline":task["deadline"],"actual_pickup":actual,"predicted_pickup":predicted,
                        "assignment_time":decision["now"] if decision else None,"trip_tasks":decision["task_ids"] if decision else [],
                        "lateness_seconds":max(0.,(utc_time(actual)-utc_time(task["deadline"])).total_seconds()) if actual else 0.,
                        "prediction_error_seconds":(utc_time(actual)-utc_time(predicted)).total_seconds() if actual and predicted else None}
    return result


def run():
    summary = json.loads((OUTPUT/"summary.json").read_text())
    manifest = json.loads((OUTPUT/"manifest.json").read_text())
    assert summary["status"] == "PASS" and summary["completed_pairs"] == 48
    ensure_frozen(manifest["protected_sha256"])
    rows = summary["pairs"]
    assert [r["case_id"] for r in rows] == [cell_id(c) for c in CELLS]
    losses,latencies,best_diff,stops = [],{"greedy":[],"alns":[]},0,Counter()
    primary_u_cases = []
    budgets = {"max_attempted_iterations":0,"max_evaluation_requests":0,"best_not_worse_violations":0}
    demand_fingerprints,first_decisions = {},{}
    timing_by_origin = {origin:{"greedy":[],"alns":[]} for origin in ("historical","new")}
    artifact_hashes = {}
    for row in rows:
        path = ROOT/row["path"]
        assert sha256(path) == row["artifact_sha256"]
        doc = json.loads(path.read_text())
        artifact_hashes[row["path"]] = row["artifact_sha256"]
        definitions = [{k:v for k,v in t.items() if k != "deadline"} for t in doc["scenario"]["tasks"]]
        key = (row["tasks"],row["demand_seed"])
        fingerprint = replay_digest(definitions)
        assert demand_fingerprints.setdefault(key,fingerprint) == fingerprint, "Demand changed with traffic/deadline"
        for name in ("greedy","alns"):
            measurements = [m["seconds"] for m in doc[name]["instrumentation"]["per_dispatch"] if m["planned"]]
            latencies[name].extend(measurements)
            timing_by_origin[row["origin"]][name].extend(measurements)
            # Initial executable plan precedes any traffic-dependent arrival.
            first = {k:doc[name]["decisions"][0][k] for k in ("now","shipper_id","task_ids","stops","predicted_pickup_completions")}
            key_first = (name,row["tasks"],row["deadline_minutes"],row["demand_seed"])
            assert first_decisions.setdefault(key_first,first) == first, "Initial plan depends on future traffic seed"
        for h in doc["alns"]["search_history"]:
            current = tuple(h["initial_score"])
            for step in h["trace"]:
                if step["accepted"]: current = tuple(step["candidate_score"])
            best_diff += current != tuple(h["best_score"])
            stops[h["stop_reason"]] += 1
            budgets["max_attempted_iterations"] = max(budgets["max_attempted_iterations"],h["attempted_iterations"])
            budgets["max_evaluation_requests"] = max(budgets["max_evaluation_requests"],h["evaluation_requests"])
            budgets["best_not_worse_violations"] += tuple(h["best_score"]) > tuple(h["initial_score"])
        if row["delta_alns_minus_greedy"]["unserved_tasks"]:
            gstates = {t["task_id"]:t for t in doc["greedy"]["simulation"]["state"]["tasks"]}
            astates = {t["task_id"]:t for t in doc["alns"]["simulation"]["state"]["tasks"]}
            changed = [tid for tid in gstates if (gstates[tid]["status"] == "COMPLETED") != (astates[tid]["status"] == "COMPLETED")]
            primary_u_cases.append({"case_id":row["case_id"],"greedy_U_L_T":doc["greedy"]["simulation"]["kpi"]["objective_lex_U_L_T"],
                                    "alns_U_L_T":doc["alns"]["simulation"]["kpi"]["objective_lex_U_L_T"],
                                    "changed_completion_ids":changed,"examples":[task_evidence(doc,tid) for tid in changed[:3]]})
        if row["alns_lexicographic_outcome"] == "loss":
            g,a = doc["greedy"],doc["alns"]
            gs,ats = {t["task_id"]:t for t in g["simulation"]["state"]["tasks"]},{t["task_id"]:t for t in a["simulation"]["state"]["tasks"]}
            unserved_only_a = [tid for tid,t in ats.items() if t["status"] != "COMPLETED" and gs[tid]["status"] == "COMPLETED"]
            lateness = lambda t:max(0.,(utc_time(t["pickup_completed_at"])-utc_time(t["deadline"])).total_seconds()) if t["pickup_completed_at"] else 0.
            worsened = sorted((tid for tid in ats if lateness(ats[tid]) > lateness(gs[tid])),key=lambda tid:-(lateness(ats[tid])-lateness(gs[tid])))
            examples = list(dict.fromkeys(unserved_only_a+worsened))[:3]
            divergence = None
            for gd,ad in zip(g["decisions"],a["decisions"]):
                fields = ("now","shipper_id","task_ids","stops","selected_solution_score_U_L_T","predicted_pickup_completions")
                if any(gd[k] != ad[k] for k in fields[:4]):
                    divergence = {name:{k:d[k] for k in fields} for name,d in (("greedy",gd),("alns",ad))}
                    break
            losses.append({"case_id":row["case_id"],"U_L_T":{"greedy":g["simulation"]["kpi"]["objective_lex_U_L_T"],"alns":a["simulation"]["kpi"]["objective_lex_U_L_T"]},
                           "delta":row["delta_alns_minus_greedy"],"unserved_only_alns":unserved_only_a,
                           "predicted_and_actual_costs":{name:{k:run["simulation"]["kpi"][k] for k in ("total_predicted_travel_seconds","total_simulated_actual_travel_seconds","total_travel_distance_m","number_of_trips")} for name,run in (("greedy",g),("alns",a))},
                           "first_three_estimated_search_improvements":[{"now":h["now"],"initial":h["initial_score"],"best":h["best_score"]} for h in a["search_history"] if tuple(h["best_score"]) < tuple(h["initial_score"])][:3],
                           "top_worsened_tasks":[task_evidence(doc,tid) for tid in examples],"first_divergence":divergence,
                           "scope":"Observed planning/forecast/execution differences, not isolated causal attribution to one operator"})
    controls = []
    for entry in summary["controls"].values():
        assert sha256(ROOT/entry["path"]) == entry["sha256"]
        doc = entry["row"]
        ga,ag = doc["orders"]
        result = {"cell":doc["cell"],"replay_match":True,"protocol":doc["protocol"]}
        for name in ("greedy","alns"):
            first,second = (ga["runs"][name],ag["runs"][name]) if name == "greedy" else (ag["runs"][name],ga["runs"][name])
            assert first["replay_sha256"] == second["replay_sha256"]
            result[name] = {"first_planner_seconds":first["runtime"]["planner_seconds"],"second_planner_seconds":second["runtime"]["planner_seconds"],
                            "second_minus_first_planner_seconds":second["runtime"]["planner_seconds"]-first["runtime"]["planner_seconds"],
                            "first_total_seconds":first["runtime"]["total_execution_seconds"],"second_total_seconds":second["runtime"]["total_execution_seconds"],
                            "first_decision_latency":first["latency"]["planning_decision_latency_seconds"],"second_decision_latency":second["latency"]["planning_decision_latency_seconds"]}
        controls.append(result)
    result = {"status":"PASS","scope":"48 crossed cases, two demand and two traffic seeds; shared demand prefixes/deadline variants and traffic worlds imply dependence; descriptive effects without significance claims",
              "summary_sha256":sha256(OUTPUT/"summary.json"),"analysis_source_sha256":sha256(ROOT/"cache/analyze_phase7_multiseed.py"),
              "overall":summarize(rows),"by_workload_deadline":groups(rows,("tasks","deadline_minutes")),
              "by_workload":groups(rows,("tasks",)),"by_deadline":groups(rows,("deadline_minutes",)),
              "by_demand_seed":groups(rows,("demand_seed",)),"by_traffic_seed":groups(rows,("traffic_seed",)),
              "by_seed_pair":groups(rows,("demand_seed","traffic_seed")),
              "matched_demand_seed_contrast":seed_contrasts(rows,"demand_seed",11001,11002,"traffic_seed"),
              "matched_traffic_seed_contrast":seed_contrasts(rows,"traffic_seed",7301,7302,"demand_seed"),
              "latency_pooled_decisions":{name:percentile(v) for name,v in latencies.items()},
              "latency_by_execution_origin":{origin:{name:percentile(v) for name,v in ns.items()} for origin,ns in timing_by_origin.items()},
              "runtime_notes":"New 36 pairs used two worker processes, reused 12 serial historical runs; runtime totals are measured CPU/host-dependent costs, not a controlled speedup ratio. Controls ran sequentially, fixed GA then AG once per order; no randomized-order or repeated timing confidence interval.",
              "losses":losses,"primary_U_different_cases":primary_u_cases,"controls":controls,"budgets":budgets,"stop_reasons":dict(stops),"best_differs_final_current_decisions":best_diff,
              "same_demand_across_deadlines_and_traffic_seeds":True,"initial_plan_invariant_to_future_traffic_seed":True,
              "input_artifact_sha256":artifact_hashes}
    (OUTPUT/"analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"overall":result["overall"],"by_seed_pair":{k:v["win_tie_loss"] for k,v in result["by_seed_pair"].items()},
                      "loss_cases":[r["case_id"] for r in losses],"latency":result["latency_pooled_decisions"],"controls":controls},indent=2))
    return result


if __name__ == "__main__":
    run()
