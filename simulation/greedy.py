"""Online insertion baseline. Its only dynamic input is the planning facade.

One frozen departure snapshot at each dispatch epoch supplies all candidate leg
costs. Waiting/service are scheduled forward from those costs. This deliberately
does not claim time-dependent routing or accuracy of the synthetic world.
"""

import math
import time
from dataclasses import dataclass
from datetime import timedelta

from simulation.domain import StopPlan, TripPlan, utc_time


@dataclass(frozen=True)
class TripEstimate:
    stops: tuple[StopPlan, ...]
    task_ids: tuple[str, ...]
    pickup_completions: tuple[tuple[str, str], ...]
    return_at: str
    unloaded_at: str
    waiting_seconds: float
    lateness_seconds: float
    predicted_travel_seconds: float
    quantity: int


class GreedyDispatcher:
    def __init__(self, planner, depot_id, service):
        # No Engine, Scenario, Traffic or unreleased task catalogue is passed in.
        self.api, self.depot_id, self.service = planner, depot_id, service
        self.planning_calls = self.candidate_evaluations = self.route_queries = 0
        self.invalid_plan_submissions = 0
        self.runtime_seconds = 0.
        self.decisions = []
        self._committed = {}
        self._committed_lateness = self._committed_travel = 0.

    def observe(self):
        state = self.api.state()
        tasks = [t for t in state["tasks"] if t["status"] == "PENDING" and not t["assigned_trip"]]
        return {"now": state["now"], "horizon": state["horizon"], "finished": state["finished"],
                "tasks": sorted(tasks, key=lambda t: t["task_id"]),
                "shippers": sorted(state["shippers"], key=lambda s: s["shipper_id"])}

    @staticmethod
    def trigger_key(observation):
        return (tuple(t["task_id"] for t in observation["tasks"]),
                tuple(s["shipper_id"] for s in observation["shippers"] if s["state"] == "IDLE" and s["active_trip"] is None))

    def estimate(self, stops, tasks, capacity, now, horizon, route_seconds):
        """Forward schedule; late tasks allowed, full return AND unload required."""
        self.candidate_evaluations += 1
        ids = tuple(tid for stop in stops for tid in stop.task_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate task in candidate")
        quantity = sum(tasks[tid]["quantity"] for tid in ids)
        if quantity > capacity or not ids:
            return None
        clock, origin, waiting, travel, lateness = now, self.depot_id, 0., 0., 0.
        completions = []
        for stop in stops:
            selected = [tasks[tid] for tid in stop.task_ids]
            if any(t["shop_id"] != stop.location_id for t in selected):
                raise ValueError("Candidate stop/task location mismatch")
            seconds = route_seconds(origin, stop.location_id)
            arrival = clock + timedelta(seconds=seconds)
            ready = max(utc_time(t["ready_time"]) for t in selected)
            start = max(arrival, ready)
            waiting += (start - arrival).total_seconds()
            clock = start + timedelta(seconds=self.service.pickup(sum(t["quantity"] for t in selected)))
            if clock > horizon:
                return None
            completions.extend((t["task_id"], clock.isoformat()) for t in selected)
            lateness += sum(max(0., (clock - utc_time(t["deadline"])).total_seconds()) for t in selected)
            travel += seconds
            origin = stop.location_id
        seconds = route_seconds(origin, self.depot_id)
        returned = clock + timedelta(seconds=seconds)
        unloaded = returned + timedelta(seconds=self.service.unload(quantity))
        if unloaded > horizon:
            return None
        return TripEstimate(tuple(stops), ids, tuple(completions), returned.isoformat(), unloaded.isoformat(),
                            waiting, lateness, travel + seconds, quantity)

    def _objective(self, estimate, pending_count):
        # Previously submitted estimates are constants across this candidate set.
        # Every candidate task has a predicted pickup by horizon, not just a
        # completion already observed at planning time. No realized travel used.
        return (pending_count - len(estimate.task_ids),
                self._committed_lateness + estimate.lateness_seconds,
                self._committed_travel + estimate.predicted_travel_seconds)

    def _construct(self, tasks, capacity, now, horizon, route_seconds):
        stops, selected, best = (), set(), None
        pending_count = len(tasks)
        while True:
            candidates = []
            for tid in sorted(tasks, key=lambda k: (tasks[k]["deadline"], k)):
                if tid in selected or tasks[tid]["quantity"] + (best.quantity if best else 0) > capacity:
                    continue
                task = tasks[tid]
                options = set()
                # Merge at an existing shop, or insert a separate visit. Separate
                # visits permit different ready windows without forced waiting.
                for index, stop in enumerate(stops):
                    if stop.location_id == task["shop_id"]:
                        merged = StopPlan(stop.location_id, tuple(sorted((*stop.task_ids, tid))))
                        options.add(stops[:index] + (merged,) + stops[index + 1:])
                new = StopPlan(task["shop_id"], (tid,))
                for index in range(len(stops) + 1):
                    options.add(stops[:index] + (new,) + stops[index:])
                for option in sorted(options, key=lambda ss: tuple((s.location_id, s.task_ids) for s in ss)):
                    estimate = self.estimate(option, tasks, capacity, now, horizon, route_seconds)
                    if estimate is not None:
                        tie = (len(option), task["deadline"], tid, tuple((s.location_id, s.task_ids) for s in option))
                        candidates.append((self._objective(estimate, pending_count), tie, estimate))
            if not candidates:
                return best
            _, _, best = min(candidates, key=lambda c: (c[0], c[1]))
            stops, selected = best.stops, set(best.task_ids)

    def dispatch(self):
        started = time.perf_counter()
        self.planning_calls += 1
        try:
            observation = self.observe()
            if observation["finished"]:
                return []
            now, horizon = utc_time(observation["now"]), utc_time(observation["horizon"])
            tasks = {t["task_id"]: t for t in observation["tasks"]}
            idle = [s for s in observation["shippers"] if s["state"] == "IDLE" and s["active_trip"] is None
                    and s["current_load"] == 0 and s["current_location"] == self.depot_id]
            route_cache = {}
            def route_seconds(origin, destination):
                key = (origin, destination)
                if key not in route_cache:
                    route = self.api.estimate_route(origin, destination, now)
                    seconds = float(route["predicted_travel_time_seconds"])
                    if not math.isfinite(seconds) or seconds < 0:
                        raise ValueError("Invalid predicted route time")
                    route_cache[key] = seconds
                    self.route_queries += 1
                return route_cache[key]
            accepted = []
            while tasks and idle:
                # Identical idle capacities at the depot share construction work.
                # Shipper ID breaks ties deterministically after objective ranking.
                by_capacity = {}
                for shipper in idle:
                    capacity = shipper["capacity"]
                    if capacity not in by_capacity:
                        by_capacity[capacity] = self._construct(tasks, capacity, now, horizon, route_seconds)
                choices = [(self._objective(by_capacity[s["capacity"]], len(tasks)), s["shipper_id"], s, by_capacity[s["capacity"]])
                           for s in idle if by_capacity[s["capacity"]] is not None]
                if not choices:
                    break
                objective, _, shipper, estimate = min(choices, key=lambda c: (c[0], c[1]))
                plan = TripPlan(shipper["shipper_id"], estimate.stops)
                try:
                    trip_id = self.api.submit_trip(plan)
                except Exception:
                    # Fail visibly; never reserve twice or retry a rejected plan
                    # forever, and never substitute another traffic world.
                    self.invalid_plan_submissions += 1
                    raise
                decision = {"now": observation["now"], "trip_id": trip_id, "shipper_id": plan.shipper_id,
                            "visible_pending_task_ids": sorted(tasks), "task_ids": list(estimate.task_ids),
                            "stops": [{"location_id": s.location_id, "task_ids": list(s.task_ids)} for s in plan.stops],
                            "estimated_objective_U_L_T": list(objective),
                            "predicted_pickup_completions": dict(estimate.pickup_completions),
                            "predicted_return_at": estimate.return_at, "predicted_unloaded_at": estimate.unloaded_at,
                            "predicted_waiting_seconds": estimate.waiting_seconds,
                            "predicted_lateness_seconds": estimate.lateness_seconds,
                            "predicted_travel_seconds": estimate.predicted_travel_seconds, "quantity": estimate.quantity,
                            "cost_basis": "Frozen current-dispatch LightGBM/A* snapshot for every leg; includes ready waits, pickup service, return and unload"}
                self.decisions.append(decision)
                self._committed.update(dict(estimate.pickup_completions))
                self._committed_lateness += estimate.lateness_seconds
                self._committed_travel += estimate.predicted_travel_seconds
                for tid in estimate.task_ids:
                    del tasks[tid]
                idle.remove(shipper)
                accepted.append(trip_id)
            return accepted
        finally:
            self.runtime_seconds += time.perf_counter() - started

    def estimated_objective(self):
        pending = self.observe()["tasks"]
        return [len(pending), self._committed_lateness, self._committed_travel]
