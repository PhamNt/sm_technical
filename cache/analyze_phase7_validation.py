"""Descriptive paired diagnostics; does not select/tune algorithm parameters."""
import json
from collections import Counter

from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.validate_alns_experiments import OUTPUT, CELLS, percentile


def run():
    summary = json.loads((OUTPUT/"summary.json").read_text())
    assert summary["status"] == "PASS" and len(summary["pairs"]) == 12
    records,latencies = [],{"greedy":[],"alns":[]}
    task_fingerprints = {}
    for n,d in CELLS:
        doc = json.loads((OUTPUT/f"n{n}_d{d}.json").read_text())
        row = doc["summary"]
        tasks = doc["scenario"]["tasks"]
        identity = [{k:v for k,v in t.items() if k != "deadline"} for t in tasks]
        fingerprint = replay_digest(identity)
        assert task_fingerprints.setdefault(n,fingerprint) == fingerprint
        g,a = doc["greedy"],doc["alns"]
        runtime_delta = {k:a["runtime"][k]-v for k,v in g["runtime"].items() if k in a["runtime"]}
        histories = a["search_history"]
        divergences = []
        for index,(gd,ad) in enumerate(zip(g["decisions"],a["decisions"])):
            fields = ("now","shipper_id","task_ids","stops")
            if any(gd[k] != ad[k] for k in fields):
                divergences.append({"trip_index":index,"greedy":{k:gd[k] for k in fields},"alns":{k:ad[k] for k in fields}})
                break
        improvements = [{"now":h["now"],"initial":h["initial_score"],"best":h["best_score"]} for h in histories if tuple(h["best_score"]) < tuple(h["initial_score"])]
        def material(row):
            old,new = row["initial"],row["best"]
            return new[0] < old[0] or (new[0] == old[0] and (old[1]-new[1] > 1e-6 or (abs(old[1]-new[1]) <= 1e-6 and old[2]-new[2] > 1e-6)))
        late_tasks = {}
        for name,result in (("greedy",g),("alns",a)):
            late_tasks[name] = [{"task_id":t["task_id"],"pickup_completed_at":t["pickup_completed_at"],"deadline":t["deadline"]}
                                for t in result["simulation"]["state"]["tasks"] if t["status"] == "COMPLETED" and t["pickup_completed_at"] > t["deadline"]]
            latencies[name].extend(m["seconds"] for m in result["instrumentation"]["per_dispatch"] if m["planned"])
        late_comparisons = []
        for tid in sorted({t["task_id"] for ts in late_tasks.values() for t in ts}):
            comparison = {"task_id":tid}
            for name,result in (("greedy",g),("alns",a)):
                task = next(t for t in result["simulation"]["state"]["tasks"] if t["task_id"] == tid)
                decision = next((d for d in result["decisions"] if tid in d["task_ids"]),None)
                predicted = decision["predicted_pickup_completions"][tid] if decision else None
                comparison[name] = {"deadline":task["deadline"],"actual_pickup":task["pickup_completed_at"],
                                    "decision_time":decision["now"] if decision else None,
                                    "trip_tasks":decision["task_ids"] if decision else [],"predicted_pickup":predicted,
                                    "pickup_prediction_error_seconds":(utc_time(task["pickup_completed_at"])-utc_time(predicted)).total_seconds() if predicted and task["pickup_completed_at"] else None}
            late_comparisons.append(comparison)
        best_differs_from_final_current = 0
        for h in histories:
            current = tuple(h["initial_score"])
            for step in h["trace"]:
                if step["accepted"]: current = tuple(step["candidate_score"])
            best_differs_from_final_current += tuple(h["best_score"]) != current
        record = {"tasks":n,"deadline_minutes":d,"outcome":row["alns_lexicographic_outcome"],
                  "runtime_delta_alns_minus_greedy_seconds":runtime_delta,
                  "search_requests_per_decision":percentile([h["evaluation_requests"] for h in histories]),
                  "fresh_search_evaluations_per_decision":percentile([h["shared_evaluations"] for h in histories]),
                  "stop_reasons":dict(Counter(h["stop_reason"] for h in histories)),
                  "best_differs_from_final_current_decisions":best_differs_from_final_current,
                  "material_improved_snapshots":sum(material(r) for r in improvements),
                  "material_improvement_definition":"Descriptive >1 microsecond change in first materially different U/L/T component; algorithm retains its original exact float lex comparison",
                  "first_divergence":divergences,"first_three_search_improvements":improvements[:3],
                  "late_task_details":late_tasks,"late_task_paired_comparisons":late_comparisons}
        records.append(record)
    totals = {}
    for name in ("greedy","alns"):
        totals[name] = {"planning_decision_latency_seconds":percentile(latencies[name]),
                       "planning_decisions":len(latencies[name]),
                       "planner_seconds":sum(r[name]["runtime"]["planner_seconds"] for r in summary["pairs"]),
                       "total_seconds":sum(r[name]["runtime"]["total_execution_seconds"] for r in summary["pairs"]),
                       "solution_evaluations":sum(r[name]["counts"]["solution_evaluations"] for r in summary["pairs"])}
    artifact = {"scope":"Descriptive 12 cells, one seed pair; same demand at different deadlines and nested workload prefixes, no statistical independence/significance claim",
                "timing_notes":"No CPU isolation; shared warm routing caches and fixed Greedy-then-ALNS order. A small instrumentation-fixture test subprocess ran during cell 140/30. Use exact evaluation counts for computational-budget comparison; runtime values are descriptive, not a controlled speedup estimate.",
                "summary_sha256":sha256(OUTPUT/"summary.json"),"same_demand_across_deadlines":True,
                "analysis_source_sha256":sha256(ROOT/"cache/analyze_phase7_validation.py"),
                "traffic_config_version":json.loads((ROOT/"config/traffic_v2.json").read_text())["version"],
                "totals":totals,"pairs":records}
    (OUTPUT/"diagnostics.json").write_text(json.dumps(artifact,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"outcomes":summary["outcomes"],"totals":totals,
                      "best_differs_from_current_decisions":sum(r["best_differs_from_final_current_decisions"] for r in records)},indent=2))


if __name__ == "__main__":
    run()
