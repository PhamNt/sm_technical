"""Bounded exhaustive audit of original visible pools, never a dispatcher."""
import itertools
import json
import math

from backend.routing.service import RoutingService
from ml.preprocess import ROOT
from simulation.domain import StopPlan, utc_time
from simulation.scenarios import load_scenarios
from cache.phase6_final_audit import schedule


def groupings(order, tasks):
    options = [()]
    for tid in order:
        shop = tasks[tid].shop_id
        new = []
        for stops in options:
            new.append(stops + (StopPlan(shop, (tid,)),))
            if stops and stops[-1].location_id == shop:
                new.append(stops[:-1] + (StopPlan(shop, stops[-1].task_ids + (tid,)),))
        options = new
    return options


def improved(a, b):
    for x,y in zip(a,b):
        if abs(x-y) > 1e-6:
            return x < y
    return False


def main():
    routing = RoutingService.from_artifacts()
    for scenario in load_scenarios():
        doc = json.loads((ROOT/f"data/simulation/greedy/{scenario.scenario_id}_v2.json").read_text())
        tasks = {t.task_id:t for t in scenario.tasks}
        inspected, skipped_large, evaluated = 0, 0, 0
        u_improvements, t_improvements, examples = 0, 0, []
        for d in doc["decisions"]:
            pool = d["visible_pending_task_ids"]
            if len(pool) < 2:
                continue
            if len(pool) > 6:
                skipped_large += 1
                continue
            inspected += 1
            now, cache = utc_time(d["now"]), {}
            def cost(a,b):
                if (a,b) not in cache:
                    cache[a,b] = routing.route(a,b,now)["predicted_travel_time_seconds"]
                return cache[a,b]
            original = tuple(StopPlan(s["location_id"],tuple(s["task_ids"])) for s in d["stops"])
            feasible, late, travel, quantity = schedule(original,tasks,now,scenario.service,scenario.horizon,cost)
            assert feasible and quantity <= 10
            assert math.isclose(late,d["predicted_lateness_seconds"],abs_tol=1e-5)
            assert math.isclose(travel,d["predicted_travel_seconds"],abs_tol=1e-5)
            original_score = (len(pool)-len(d["task_ids"]),late,travel)
            best, best_stops = original_score, original
            for size in range(1,len(pool)+1):
                for order in itertools.permutations(pool,size):
                    if sum(tasks[t].quantity for t in order) > 10:
                        continue
                    for stops in groupings(order,tasks):
                        evaluated += 1
                        feasible, late, travel, _ = schedule(stops,tasks,now,scenario.service,scenario.horizon,cost)
                        score = (len(pool)-size,late,travel)
                        if feasible and improved(score,best):
                            best,best_stops = score,stops
            if improved(best,original_score):
                u_improvements += best[0] < original_score[0]
                t_improvements += best[0] == original_score[0] and best[1] == original_score[1] and best[2] < original_score[2]-1e-6
                examples.append({"trip":d["trip_id"],"pool":pool,"quantities":{t:tasks[t].quantity for t in pool},
                                 "old_task_ids":d["task_ids"],"old_score":original_score,"better_score":best,
                                 "better_stops":[[s.location_id,list(s.task_ids)] for s in best_stops]})
        print(json.dumps({"workload":len(scenario.tasks),"multi_task_pools_exhaustively_inspected":inspected,
                          "pools_over_6_not_searched":skipped_large,"audit_schedules_evaluated":evaluated,
                          "better_U_candidates":u_improvements,"same_U_L_better_T_candidates":t_improvements,"examples":examples}),flush=True)


if __name__ == "__main__":
    main()
