"""Shared dispatch objective/validation contract, independent of search strategy.

Released tasks form a closed evaluation universe at the observation cutoff.
Unscheduled means not served by THIS solution, never a proof of infeasibility.
Submitted trips are immutable. Unsubmitted future trips are tentative and may be
replaced. Only the first due-now trip of an idle shipper can be submitted.

T_hat is a full-trip prediction budget: fixed original predictions for every
submitted trip (including finished/truncated trips), plus tentative predictions.
It never substitutes simulated actual travel. At horizon U_hat/L_hat use known
pickup outcomes; T_hat remains a prediction budget, unlike Engine realized T.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

from simulation.domain import StopPlan, TripPlan, utc_time as _utc_time

utc_time = lru_cache(maxsize=8192)(_utc_time)

CONTRACT_VERSION = "released-fleet-v1"


class InvalidSolution(ValueError):
    pass


@dataclass(frozen=True)
class ScheduledTrip:
    plan: TripPlan
    start: datetime
    returned: datetime
    unloaded: datetime
    pickups: tuple
    legs: tuple
    quantity: int
    waiting: float
    lateness: float

    @property
    def travel(self):
        return math.fsum(self.legs)


@dataclass
class EvaluationContext:
    observation: dict
    tasks: dict
    shippers: dict
    now: datetime
    horizon: datetime
    available_at: dict
    completions: dict
    committed_travel: float
    route_cache: dict


@dataclass(frozen=True)
class SolutionScore:
    objective: tuple
    schedules: tuple
    completions: dict
    unserved_task_ids: tuple


class SolutionEvaluator:
    def __init__(self, planner, depot_id, service):
        self.api, self.depot_id, self.service = planner, depot_id, service
        self._commitments = {}  # TripPlan and original prediction budget; never edited.
        self.route_queries = self.evaluations = 0

    def context(self, observation=None):
        state = self.api.state() if observation is None else observation
        now, horizon = utc_time(state["now"]), utc_time(state["horizon"])
        tasks = {t["task_id"]: t for t in state["tasks"]}
        if len(tasks) != len(state["tasks"]) or any(utc_time(t["release_time"]) > now or t["status"] == "UNRELEASED" for t in tasks.values()):
            raise InvalidSolution("Observation must contain unique released tasks only")
        shippers = {s["shipper_id"]: s for s in state["shippers"]}
        completions = {tid: utc_time(t["pickup_completed_at"]) for tid, t in tasks.items() if t["status"] == "COMPLETED"}
        unavailable = horizon + timedelta(seconds=1)
        available = {}
        for sid, shipper in shippers.items():
            if shipper["state"] == "IDLE" and shipper["active_trip"] is None and shipper["current_load"] == 0 and shipper["current_location"] == self.depot_id:
                available[sid] = now
                continue
            active = self._commitments.get(shipper["active_trip"])
            if shipper["active_trip"] is not None and active is None:
                raise InvalidSolution("Unknown commitment: all algorithms must submit through the shared evaluator")
            if active is None or now >= horizon:
                # Unknown external commitment is never silently treated as free.
                available[sid] = unavailable
                continue
            clock = now
            remaining = [i for i, stop in enumerate(active.plan.stops) if any(tasks[tid]["status"] != "COMPLETED" for tid in stop.task_ids)]
            for position, index in enumerate(remaining):
                stop = active.plan.stops[index]
                group = [tasks[tid] for tid in stop.task_ids if tasks[tid]["status"] != "COMPLETED"]
                # Facade has no live edge-progress/service-start timestamp. Use a
                # conservative FULL remaining current leg/service from now, then
                # fixed original leg predictions. No hidden traffic/event access.
                at_stop = position == 0 and shipper["current_location"] == stop.location_id and shipper["state"] in ("WAITING", "PICKING")
                if not at_stop:
                    clock += timedelta(seconds=active.legs[index])
                clock = max(clock, max(utc_time(t["ready_time"]) for t in group))
                clock += timedelta(seconds=self.service.pickup(sum(t["quantity"] for t in group)))
                for t in group:
                    completions[t["task_id"]] = clock
            if shipper["state"] != "UNLOADING":
                clock += timedelta(seconds=active.legs[-1])
            clock += timedelta(seconds=self.service.unload(active.quantity))
            available[sid] = clock
        return EvaluationContext(state, tasks, shippers, now, horizon, available, completions,
                                 math.fsum(s.travel for s in self._commitments.values()), {})

    def route_seconds(self, ctx, origin, destination):
        key = (origin, destination)
        if key not in ctx.route_cache:
            route = self.api.estimate_route(origin, destination, ctx.now)
            seconds = float(route["predicted_travel_time_seconds"])
            if not math.isfinite(seconds) or seconds < 0:
                raise InvalidSolution("Invalid predicted route time")
            ctx.route_cache[key] = seconds
            self.route_queries += 1
        return ctx.route_cache[key]

    def schedule(self, ctx, plan, start):
        clock, origin, legs, pickups, waiting, lateness = start, self.depot_id, [], [], 0., 0.
        quantity = 0
        for stop in plan.stops:
            group = [ctx.tasks[tid] for tid in stop.task_ids]
            seconds = self.route_seconds(ctx, origin, stop.location_id)
            legs.append(seconds)
            arrival = clock + timedelta(seconds=seconds)
            clock = max(arrival, max(utc_time(t["ready_time"]) for t in group))
            waiting += (clock - arrival).total_seconds()
            q = sum(t["quantity"] for t in group)
            clock += timedelta(seconds=self.service.pickup(q))
            pickups.extend((t["task_id"], clock) for t in group)
            lateness += sum(max(0., (clock - utc_time(t["deadline"])).total_seconds()) for t in group)
            quantity += q
            origin = stop.location_id
        legs.append(self.route_seconds(ctx, origin, self.depot_id))
        returned = clock + timedelta(seconds=legs[-1])
        unloaded = returned + timedelta(seconds=self.service.unload(quantity))
        if unloaded > ctx.horizon:
            return None
        return ScheduledTrip(plan, start, returned, unloaded, tuple(pickups), tuple(legs), quantity, waiting, lateness)

    def evaluate(self, ctx, plans=()):
        """Validate and evaluate a complete proposed solution, possibly unserved.

        Plans are ordered per shipper, including all intended future trips. No
        implicit completion by another shipper is assumed; planners must supply
        that shipper's proposed trip. None means a valid shape misses horizon.
        """
        self.evaluations += 1
        if plans and ctx.observation["finished"]:
            raise InvalidSolution("Cannot propose new trips after the fixed horizon")
        seen, available, completions, schedules = set(), dict(ctx.available_at), dict(ctx.completions), []
        for plan in plans:
            if not isinstance(plan, TripPlan) or not plan.return_to_depot or not plan.stops or plan.shipper_id not in ctx.shippers:
                raise InvalidSolution("Nonempty depot-return TripPlan and known shipper required")
            quantity = 0
            for stop in plan.stops:
                if not isinstance(stop, StopPlan) or not isinstance(stop.task_ids, (tuple,list)) or not stop.task_ids or stop.location_id == self.depot_id:
                    raise InvalidSolution("Pickup stop must contain shop tasks")
                for tid in stop.task_ids:
                    task = ctx.tasks.get(tid)
                    if tid in seen or task is None or task["status"] != "PENDING" or task["assigned_trip"] or task["shop_id"] != stop.location_id:
                        raise InvalidSolution("Duplicate/unknown/nonpending task or location mismatch; commitments are immutable")
                    seen.add(tid)
                    quantity += task["quantity"]
            if quantity > ctx.shippers[plan.shipper_id]["capacity"]:
                raise InvalidSolution("Whole trip exceeds shipper capacity")
            scheduled = self.schedule(ctx, plan, available[plan.shipper_id])
            if scheduled is None:
                return None
            available[plan.shipper_id] = scheduled.unloaded
            completions.update(dict(scheduled.pickups))
            schedules.append(scheduled)
        served = {tid: at for tid, at in completions.items() if at <= ctx.horizon}
        unserved = tuple(sorted(set(ctx.tasks) - set(served)))
        late = math.fsum(max(0., (at - utc_time(ctx.tasks[tid]["deadline"])).total_seconds()) for tid, at in served.items())
        travel = ctx.committed_travel + math.fsum(s.travel for s in schedules)
        return SolutionScore((len(unserved), late, travel), tuple(schedules), completions, unserved)

    def submit(self, ctx, scheduled):
        """Use the shared evaluator plus the existing Engine submission validator."""
        sid = scheduled.plan.shipper_id
        shipper = ctx.shippers[sid]
        if scheduled.start != ctx.now or shipper["state"] != "IDLE" or shipper["active_trip"] is not None:
            raise InvalidSolution("Only a due-now idle shipper trip may be committed")
        # Revalidate against a FRESH facade observation to reject stale/duplicate
        # reservations even when a caller retained an older evaluation context.
        fresh = self.context()
        validated = self.evaluate(fresh, (scheduled.plan,))
        if validated is None or validated.schedules[0] != scheduled:
            raise InvalidSolution("Stale or infeasible schedule")
        trip_id = self.api.submit_trip(scheduled.plan)
        self._commitments[trip_id] = scheduled
        return trip_id
