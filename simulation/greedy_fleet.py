"""greedy_fleet_v2: two deterministic insertion constructions, scored as fleets.

Fixed bounds: two task orderings, one insertion pass each, no permutations,
destroy/repair, KPI-based parameter selection or reconsidering submitted trips.
All observed pending tasks are considered, including tentative later depot trips.
"""

import time

from simulation.domain import StopPlan, TripPlan
from simulation.solution import SolutionEvaluator

BASELINE_VERSION = "greedy_fleet_v2"


class FleetGreedyDispatcher:
    def __init__(self, planner, depot_id, service):
        self.api, self.depot_id = planner, depot_id
        self.evaluator = SolutionEvaluator(planner, depot_id, service)
        self.planning_calls = self.candidate_evaluations = self.invalid_plan_submissions = 0
        self.runtime_seconds = 0.
        self.decisions, self.solution_history = [], []

    @property
    def route_queries(self):
        return self.evaluator.route_queries

    def observe(self):
        return self.api.state()

    @staticmethod
    def trigger_key(state):
        return (tuple(sorted(t["task_id"] for t in state["tasks"] if t["status"] == "PENDING" and not t["assigned_trip"])),
                tuple(sorted(s["shipper_id"] for s in state["shippers"] if s["state"] == "IDLE" and s["active_trip"] is None)))

    @staticmethod
    def plan_key(plans):
        return tuple((p.shipper_id, tuple((s.location_id, s.task_ids) for s in p.stops)) for p in plans)

    @staticmethod
    def insertions(stops, tid, shop):
        options = set()
        for index in range(len(stops) + 1):
            options.add(stops[:index] + (StopPlan(shop, (tid,)),) + stops[index:])
        for index, stop in enumerate(stops):
            if stop.location_id == shop:
                options.add(stops[:index] + (StopPlan(shop, tuple(sorted((*stop.task_ids, tid)))),) + stops[index+1:])
        return sorted(options, key=lambda ss: (len(ss), tuple((s.location_id, s.task_ids) for s in ss)))

    def construct(self, ctx, ordering):
        plans = ()
        current = self.evaluator.evaluate(ctx)
        for tid in ordering:
            task = ctx.tasks[tid]
            options = []
            for index, plan in enumerate(plans):
                if sum(ctx.tasks[t]["quantity"] for s in plan.stops for t in s.task_ids) + task["quantity"] > ctx.shippers[plan.shipper_id]["capacity"]:
                    continue
                for stops in self.insertions(plan.stops, tid, task["shop_id"]):
                    options.append(plans[:index] + (TripPlan(plan.shipper_id, stops),) + plans[index+1:])
            # A new trip may be parallel on another idle shipper OR later on any
            # shipper after its predicted commitment/previous tentative unload.
            for sid in sorted(ctx.shippers):
                if task["quantity"] <= ctx.shippers[sid]["capacity"]:
                    options.append(plans + (TripPlan(sid, (StopPlan(task["shop_id"], (tid,)),)),))
            candidates = []
            for option in options:
                self.candidate_evaluations += 1
                result = self.evaluator.evaluate(ctx, option)
                if result is None:
                    continue
                # U is intentionally absent from this LOCAL construction key.
                # Every option places the same additional task. Future tasks in
                # this ordering are NOT labeled globally impossible to serve.
                local = (result.objective[1] - current.objective[1], result.objective[2] - current.objective[2])
                tie = (sum((at-ctx.now).total_seconds() for s in result.schedules for _,at in s.pickups),
                       sum(len(p.stops) for p in option), self.plan_key(option))
                candidates.append((local, tie, option, result))
            if candidates:
                _, _, plans, current = min(candidates, key=lambda item: (item[0], item[1]))
        return plans, current

    def propose(self, ctx):
        pending = [tid for tid, t in ctx.tasks.items() if t["status"] == "PENDING" and not t["assigned_trip"]]
        orders = [tuple(sorted(pending, key=lambda tid: (ctx.tasks[tid]["deadline"], ctx.tasks[tid]["quantity"], tid))),
                  tuple(sorted(pending, key=lambda tid: (ctx.tasks[tid]["quantity"], ctx.tasks[tid]["deadline"], tid)))]
        alternatives = [self.construct(ctx, order) for order in dict.fromkeys(orders)]
        return min(alternatives, key=lambda item: (item[1].objective,
                   sum((at-ctx.now).total_seconds() for s in item[1].schedules for _,at in s.pickups), self.plan_key(item[0])))

    def dispatch(self):
        started = time.perf_counter()
        self.planning_calls += 1
        try:
            observation = self.observe()
            if observation["finished"]:
                return []
            # No decision is executable until at least one shipper is idle.
            if not any(s["state"] == "IDLE" for s in observation["shippers"]):
                return []
            ctx = self.evaluator.context(observation)
            plans, result = self.propose(ctx)
            self.solution_history.append({"now": observation["now"], "released_task_ids": sorted(ctx.tasks),
                                          "estimated_solution_score_U_L_T": list(result.objective),
                                          "unserved_in_this_solution": list(result.unserved_task_ids),
                                          "tentative_trips": [{"shipper_id": s.plan.shipper_id, "start": s.start.isoformat(),
                                                               "task_ids": [t for stop in s.plan.stops for t in stop.task_ids],
                                                               "unloaded": s.unloaded.isoformat()} for s in result.schedules]})
            accepted, submitted_shippers = [], set()
            for scheduled in result.schedules:
                sid = scheduled.plan.shipper_id
                if sid in submitted_shippers or scheduled.start != ctx.now or ctx.shippers[sid]["state"] != "IDLE":
                    continue
                try:
                    trip_id = self.evaluator.submit(ctx, scheduled)
                except Exception:
                    self.invalid_plan_submissions += 1
                    raise
                ids = [tid for stop in scheduled.plan.stops for tid in stop.task_ids]
                self.decisions.append({"now": observation["now"], "trip_id": trip_id, "shipper_id": sid,
                                       "visible_pending_task_ids": sorted(tid for tid,t in ctx.tasks.items() if t["status"] == "PENDING"),
                                       "task_ids": ids, "quantity": scheduled.quantity,
                                       "stops": [{"location_id": s.location_id, "task_ids": list(s.task_ids)} for s in scheduled.plan.stops],
                                       "predicted_pickup_completions": {tid:at.isoformat() for tid,at in scheduled.pickups},
                                       "predicted_return_at": scheduled.returned.isoformat(), "predicted_unloaded_at": scheduled.unloaded.isoformat(),
                                       "predicted_waiting_seconds": scheduled.waiting, "predicted_lateness_seconds": scheduled.lateness,
                                       "predicted_travel_seconds": scheduled.travel,
                                       "selected_solution_score_U_L_T": list(result.objective),
                                       "cost_basis": "Shared released-fleet-v1 evaluator; current-dispatch predicted snapshot; original full-trip committed prediction budgets"})
                accepted.append(trip_id)
                submitted_shippers.add(sid)
            return accepted
        finally:
            self.runtime_seconds += time.perf_counter() - started

    def estimated_objective(self):
        ctx = self.evaluator.context()
        if ctx.observation["finished"]:
            return list(self.evaluator.evaluate(ctx).objective)
        return list(self.propose(ctx)[1].objective)
