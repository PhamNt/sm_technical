"""Read-only Phase 6 audit. Original algorithms, scenarios and outputs untouched."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np

from backend.routing.service import RoutingService
from ml.preprocess import ROOT
from simulation.domain import StopPlan, utc_time
from simulation.scenarios import load_scenarios


def stamp(text):
    return datetime.fromisoformat(text).timestamp()


def quant(values):
    return dict(zip(("min", "p10", "median", "p90", "max"), np.quantile(values, [0, .1, .5, .9, 1]).tolist()))


def schedule(stops, tasks, now, service, horizon, cost):
    # Independent forward scheduler, not Greedy.estimate.
    time, origin, late, travel = now, "depot", 0., 0.
    quantity = 0
    for stop in stops:
        seconds = cost(origin, stop.location_id)
        arrival = time + timedelta(seconds=seconds)
        group = [tasks[i] for i in stop.task_ids]
        time = max(arrival, max(t.ready_time for t in group)) + timedelta(seconds=service.pickup(sum(t.quantity for t in group)))
        late += sum(max(0., (time - t.deadline).total_seconds()) for t in group)
        quantity += sum(t.quantity for t in group)
        travel += seconds
        origin = stop.location_id
    travel += cost(origin, "depot")
    end = time + timedelta(seconds=cost(origin, "depot") + service.unload(quantity))
    return end <= horizon, late, travel, quantity


def audit():
    routing = RoutingService.from_artifacts()
    results = []
    for scenario in load_scenarios():
        count = len(scenario.tasks)
        doc = json.loads((ROOT / f"data/simulation/greedy/load_{count}_v2.json").read_text())
        sim, decisions = doc["simulation"], doc["decisions"]
        tasks = {t.task_id: t for t in scenario.tasks}
        base, horizon = scenario.start_time.timestamp(), scenario.horizon.timestamp()
        release_end = base + 21600
        horizon_duration = horizon - base
        fleet_seconds = len(scenario.shippers) * horizon_duration
        assigned = {tid: stamp(d["now"]) for d in decisions for tid in d["task_ids"]}
        completions = {t["task_id"]: stamp(t["pickup_completed_at"]) for t in sim["state"]["tasks"]}
        transitions = {s.shipper_id: [(base, "idle")] for s in scenario.shippers}
        statuses = {"SHIPPER_DEPARTED": "travel", "SHIPPER_ARRIVED": "wait", "PICKUP_STARTED": "pickup",
                    "DEPOT_ARRIVED": "unload", "UNLOAD_COMPLETED": "idle"}
        for event in sim["events"]:
            if event["event"] in statuses:
                transitions[event["shipper_id"]].append((stamp(event["time"]), statuses[event["event"]]))
        durations, first_six, per_shipper = Counter(), Counter(), {}
        for shipper, items in transitions.items():
            items.append((horizon, "end"))
            local = Counter()
            for (left, status), (right, _) in zip(items, items[1:]):
                local[status] += right - left
                first_six[status] += max(0., min(right, release_end) - max(left, base))
            durations.update(local)
            per_shipper[shipper] = 100 * (1 - local["idle"] / horizon_duration)
        assert abs(sum(durations.values()) - fleet_seconds) < 1e-4
        assert abs(durations["travel"] - sim["kpi"]["total_simulated_actual_travel_seconds"]) < 1e-4
        # Queue is RELEASED, UNASSIGNED. Assigned/waiting-for-ready tasks are separate.
        changes = defaultdict(int)
        for tid, task in tasks.items():
            changes[task.release_time.timestamp()] += 1
            changes[assigned[tid]] -= 1
        q, previous, area, area_six, maxq = 0, base, 0., 0., 0
        queue_hist = Counter()
        queue_hours = [0.] * 9
        for when, delta in sorted(changes.items()):
            span = when - previous
            area += q * span
            area_six += q * max(0., min(when, release_end) - previous)
            queue_hist[q] += span
            for hour in range(9):
                queue_hours[hour] += q * max(0., min(when, base+(hour+1)*3600) - max(previous, base+hour*3600)) / 3600
            q += delta
            maxq = max(maxq, q)
            previous = when
        queue_hist[q] += horizon - previous
        delays = [assigned[t.task_id] - t.release_time.timestamp() for t in scenario.tasks]
        decision_queues = [len(d["visible_pending_task_ids"]) for d in decisions]
        singleton_multi = [d for d in decisions if len(d["task_ids"]) == 1 and len(d["visible_pending_task_ids"]) > 1]
        release_times = {t.release_time.timestamp() for t in scenario.tasks}
        windows = []
        ready_not_picked = []
        busy = []
        for t in scenario.tasks:
            windows.extend([(t.ready_time.timestamp(), 1), (t.deadline.timestamp(), -1)])
            ready_not_picked.extend([(t.ready_time.timestamp(), 1), (completions[t.task_id], -1)])
        for trip in sim["trips"]:
            busy.extend([(stamp(trip["started_at"]), 1), (stamp(trip["completed_at"]), -1)])
        def overlap(events):
            groups = defaultdict(int)
            for time, delta in events:
                groups[time] += delta
            current, maximum, all_four, last = 0, 0, 0., base
            for when, delta in sorted(groups.items()):
                if current == 4:
                    all_four += max(0., min(when, release_end) - max(last, base))
                current += delta
                maximum = max(maximum, current)
                last = when
            return maximum, all_four
        margins, ratios, ready_slacks, solo_busy = [], [], [], []
        for task in scenario.tasks:
            out = routing.route("depot", task.shop_id, task.release_time)["predicted_travel_time_seconds"]
            back = routing.route(task.shop_id, "depot", task.release_time)["predicted_travel_time_seconds"]
            pickup = scenario.service.pickup(task.quantity)
            completion = max(task.release_time + timedelta(seconds=out), task.ready_time) + timedelta(seconds=pickup)
            margins.append((task.deadline - completion).total_seconds())
            ready_slacks.append((task.deadline - task.ready_time).total_seconds())
            ratios.append(ready_slacks[-1] / (out + pickup))
            solo_busy.append((completion - task.release_time).total_seconds() + back + scenario.service.unload(task.quantity))
        # Inspect every omitted pending task for a feasible single insertion into
        # the FINAL chosen trip, using an independent scheduler and real routing.
        skipped_insertions, examined, examples = 0, 0, []
        for d in decisions:
            now = utc_time(d["now"])
            stops = tuple(StopPlan(s["location_id"], tuple(s["task_ids"])) for s in d["stops"])
            cache = {}
            def cost(a, b):
                if (a,b) not in cache:
                    cache[a,b] = routing.route(a,b,now)["predicted_travel_time_seconds"]
                return cache[a,b]
            for tid in sorted(set(d["visible_pending_task_ids"]) - set(d["task_ids"])):
                options = []
                for index in range(len(stops) + 1):
                    options.append(stops[:index] + (StopPlan(tasks[tid].shop_id, (tid,)),) + stops[index:])
                for index, stop in enumerate(stops):
                    if stop.location_id == tasks[tid].shop_id:
                        options.append(stops[:index] + (StopPlan(stop.location_id, stop.task_ids + (tid,)),) + stops[index+1:])
                examined += 1
                if any(sum(tasks[t].quantity for s in ss for t in s.task_ids) <= 10 and schedule(ss, tasks, now, scenario.service, scenario.horizon, cost)[0] for ss in options):
                    skipped_insertions += 1
                    examples.append([d["trip_id"],tid])
        tripsizes = Counter(len(d["task_ids"]) for d in decisions)
        result = {"tasks": count, "parcels": sum(t.quantity for t in scenario.tasks), "trips": len(decisions),
                  "tasks_per_trip": count / len(decisions), "trip_size_counts": dict(tripsizes),
                  "mean_capacity_fill_percent": 100 * sum(t.quantity for t in scenario.tasks) / (10 * len(decisions)),
                  "fleet_time_percent": {k: 100 * v / fleet_seconds for k,v in durations.items()},
                  "first_6h_fleet_time_percent": {k: 100 * v / (4*21600) for k,v in first_six.items()},
                  "per_shipper_busy_percent": per_shipper,
                  "instant_assignment_tasks": sum(delay == 0 for delay in delays),
                  "dispatch_at_release": sum(stamp(d["now"]) in release_times for d in decisions),
                  "queue_mean_9h": area / horizon_duration, "queue_mean_6h": area_six / 21600,
                  "hourly_mean_queue_08_to_16": queue_hours,
                  "queue_max_sustained": maxq, "queue_max_before_dispatch": max(decision_queues),
                  "queue_delay_seconds": quant(delays), "queue_zero_time_percent": 100 * queue_hist[0] / horizon_duration,
                  "single_task_with_multiple_available": len(singleton_multi),
                  "omitted_pending_task_cases_examined": examined, "feasible_direct_insertions_skipped": skipped_insertions,
                  "release_counts_08_to_13": [sum(int((t.release_time.timestamp()-base)//3600) == hour for t in scenario.tasks) for hour in range(6)],
                  "ready_to_deadline_minutes": {k:v/60 for k,v in quant(ready_slacks).items()},
                  "deadline_margin_solo_pred_minutes": {k:v/60 for k,v in quant(margins).items()},
                  "slack_over_outbound_plus_pickup": quant(ratios),
                  "solo_no_batching_pred_fleet_load_6h_percent": 100 * sum(solo_busy) / (4*21600),
                  "max_simultaneous_ready_deadline_windows": overlap(windows)[0],
                  "max_ready_unpicked_tasks": overlap(ready_not_picked)[0],
                  "max_busy_shippers": overlap(busy)[0], "all_4_busy_percent_first6h": 100*overlap(busy)[1]/21600,
                  "actual_completion_deadline_margin_minutes": {k:v/60 for k,v in quant([(t.deadline.timestamp() - completions[t.task_id]) for t in scenario.tasks]).items()},
                  "tasks_with_actual_deadline_margin_under_5min": sum(t.deadline.timestamp() - completions[t.task_id] < 300 for t in scenario.tasks),
                  "last_unload_local": max(t["completed_at"] for t in sim["trips"])}
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


if __name__ == "__main__":
    audit()
