"""Seeded ALNS on immutable tuples of whole-task tentative TripPlans.

No Engine/Traffic/Scenario input. All feasibility and primary scoring belong to
the shared evaluator; auxiliary regret/contribution keys never replace (U,L,T).
"""
import hashlib
import json
import math
import random
from dataclasses import dataclass

from simulation.domain import StopPlan, TripPlan
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.solution import utc_time

DESTROY = ("random", "worst_contribution", "related")
REPAIR = ("greedy", "regret2")


class EvaluationLimit(Exception):
    pass


def task_ids(plans):
    return tuple(t for p in plans for s in p.stops for t in s.task_ids)


def remove_tasks(plans, removed):
    """Rebuild values; never mutate original stops, trips or commitments."""
    result = []
    for plan in plans:
        stops = tuple(type(s)(s.location_id, tuple(t for t in s.task_ids if t not in removed))
                      for s in plan.stops if any(t not in removed for t in s.task_ids))
        if stops:
            result.append(TripPlan(plan.shipper_id, stops))
    return tuple(result)


def observation_seed(seed, ctx):
    payload = [seed, ctx.now.isoformat(), sorted(t for t,v in ctx.tasks.items() if v["status"] == "PENDING"),
               sorted((sid,s["active_trip"]) for sid,s in ctx.shippers.items())]
    return int.from_bytes(hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).digest()[:8],"big")


@dataclass(frozen=True)
class SearchResult:
    plans: tuple
    evaluation: object
    statistics: dict


class ALNSSearch:
    def __init__(self, evaluator, context, configuration, seed):
        self.evaluator, self.ctx, self.config = evaluator, context, dict(configuration)
        self.rng = random.Random(seed)
        for name in ("max_iterations","no_improvement_limit","max_evaluation_requests","max_removed_tasks"):
            if not isinstance(self.config[name],int) or self.config[name] < 1:
                raise ValueError(f"Positive integer ALNS budget required: {name}")
        for name in ("removal_fraction","reaction","worse_acceptance_probability"):
            if not math.isfinite(self.config[name]) or not 0 <= self.config[name] <= 1:
                raise ValueError(f"Invalid ALNS fraction: {name}")
        if self.config["minimum_operator_weight"] <= 0 or not math.isfinite(self.config["minimum_operator_weight"]):
            raise ValueError("Need finite positive operator floor")
        if any(not math.isfinite(v) or v < 0 for v in self.config["rewards"].values()):
            raise ValueError("Invalid operator rewards")
        self.pending = {t for t,v in context.tasks.items() if v["status"] == "PENDING" and not v["assigned_trip"]}
        self.requests = self.shared_evaluations = self.cache_hits = 0
        self.cache = {}

    def evaluate(self, plans):
        if self.requests >= self.config["max_evaluation_requests"]:
            raise EvaluationLimit
        self.requests += 1
        key = tuple((p.shipper_id,bool(p.return_to_depot),tuple((s.location_id,tuple(s.task_ids)) for s in p.stops)) for p in plans)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        result = self.evaluator.evaluate(self.ctx, plans)
        self.shared_evaluations += 1
        self.cache[key] = result
        return result

    def destroy(self, name, plans, amount):
        ids = sorted(task_ids(plans))
        if not set(ids) <= self.pending:
            raise ValueError("Destroy may only touch observed uncommitted pending tasks")
        amount = min(max(0,amount),len(ids))
        if not amount:
            return plans, ()
        if name == "random":
            removed = self.rng.sample(ids,amount)
        elif name == "worst_contribution":
            base = self.evaluate(plans)
            contributions = []
            for tid in ids:
                reduced = self.evaluate(remove_tasks(plans,{tid}))
                if reduced is not None:
                    # Auxiliary marginal cost only: dropping a task increases U,
                    # so U is intentionally excluded from removal contribution.
                    contributions.append((-(base.objective[1]-reduced.objective[1]),
                                          -(base.objective[2]-reduced.objective[2]),tid))
            removed = [row[-1] for row in sorted(contributions)[:amount]]
        elif name == "related":
            anchor = self.rng.choice(ids)
            task = self.ctx.tasks[anchor]
            shop = task["shop_id"]
            def related(tid):
                other = self.ctx.tasks[tid]
                same = other["shop_id"] == shop
                proximity = 0. if same else (self.evaluator.route_seconds(self.ctx,shop,other["shop_id"]) + self.evaluator.route_seconds(self.ctx,other["shop_id"],shop))/2
                return (not same,proximity,abs((utc_time(task["deadline"])-utc_time(other["deadline"])).total_seconds()),tid)
            removed = [anchor,*sorted((t for t in ids if t != anchor),key=related)[:amount-1]]
        else:
            raise ValueError(f"Unknown destroy {name}")
        return remove_tasks(plans,set(removed)),tuple(sorted(removed))

    def insertion_options(self, plans, tid):
        task = self.ctx.tasks[tid]
        seen = set()
        def unique(option):
            key = FleetGreedyDispatcher.plan_key(option)
            if key not in seen:
                seen.add(key)
                return True
            return False
        for index, plan in enumerate(plans):
            quantity = sum(self.ctx.tasks[t]["quantity"] for s in plan.stops for t in s.task_ids)
            if quantity + task["quantity"] > self.ctx.shippers[plan.shipper_id]["capacity"]:
                continue
            for stops in FleetGreedyDispatcher.insertions(plan.stops,tid,task["shop_id"]):
                option = plans[:index]+(TripPlan(plan.shipper_id,stops),)+plans[index+1:]
                if unique(option):
                    yield option
        for sid in sorted(self.ctx.shippers):
            if task["quantity"] > self.ctx.shippers[sid]["capacity"]:
                continue
            new = TripPlan(sid,(StopPlan(task["shop_id"],(tid,)),))
            # Before each same-shipper tentative trip OR after its last trip.
            # This also permits fleet reassignment and multiple depot trips.
            positions = [i for i,p in enumerate(plans) if p.shipper_id == sid]+[len(plans)]
            for index in positions:
                option = plans[:index]+(new,)+plans[index:]
                if unique(option):
                    yield option

    def repair(self, name, plans):
        if name not in REPAIR:
            raise ValueError(f"Unknown repair {name}")
        pool = self.pending-set(task_ids(plans))
        while pool:
            choices = []
            for tid in sorted(pool):
                feasible = []
                for option in self.insertion_options(plans,tid):
                    result = self.evaluate(option)
                    if result is not None:
                        feasible.append((result.objective,FleetGreedyDispatcher.plan_key(option),option))
                if not feasible:
                    continue
                feasible.sort(key=lambda row:(row[0],row[1]))
                best = feasible[0]
                if name == "greedy":
                    priority = (*best[0],self.ctx.tasks[tid]["deadline"],tid)
                else:
                    single = len(feasible) == 1
                    regret = (0.,0.,0.) if single else tuple(b-a for a,b in zip(best[0],feasible[1][0]))
                    # Auxiliary lexicographic regret-2; a unique feasible position
                    # gets first priority. No arbitrary scalar U/L/T conversion.
                    priority = (-int(single),*(-v for v in regret),self.ctx.tasks[tid]["deadline"],tid)
                choices.append((priority,tid,best[2]))
            if not choices:
                break  # Uninsertable released tasks remain explicitly unplanned.
            _,tid,plans = min(choices,key=lambda row:row[0])
            pool.remove(tid)
        return plans

    def run(self, initial):
        initial = tuple(initial)
        initial_eval = self.evaluate(initial)
        if initial_eval is None:
            raise ValueError("ALNS needs a feasible initial solution")
        current,best = initial,initial
        current_eval,best_eval = initial_eval,initial_eval
        weights = {"destroy":{name:1. for name in DESTROY},"repair":{name:1. for name in REPAIR}}
        usage = {kind:{name:0 for name in group} for kind,group in weights.items()}
        trace,accepted,improved,stale,attempted = [],0,0,0,0
        reason = "iteration_limit"
        if len(self.pending) < 2 or not task_ids(initial):
            reason = "trivial_neighborhood"
        else:
            for iteration in range(self.config["max_iterations"]):
                attempted += 1
                probabilities = {kind:{name:v/sum(group.values()) for name,v in group.items()} for kind,group in weights.items()}
                destroy = self.rng.choices(DESTROY,weights=list(weights["destroy"].values()),k=1)[0]
                repair = self.rng.choices(REPAIR,weights=list(weights["repair"].values()),k=1)[0]
                ids = task_ids(current)
                if not ids:
                    reason = "no_mutable_tasks"
                    break
                maximum = min(len(ids),self.config["max_removed_tasks"],max(1,math.ceil(len(ids)*self.config["removal_fraction"])))
                amount = self.rng.randint(1,maximum)
                try:
                    usage["destroy"][destroy] += 1
                    destroyed,removed = self.destroy(destroy,current,amount)
                    changed = destroyed != current
                    usage["repair"][repair] += 1
                    candidate = self.repair(repair,destroyed)
                    candidate_eval = self.evaluate(candidate)
                except EvaluationLimit:
                    reason = "evaluation_request_limit"
                    break
                if candidate_eval is None:
                    raise ValueError("Repair emitted infeasible plan")
                new_best = candidate_eval.objective < best_eval.objective
                better = candidate_eval.objective < current_eval.objective
                equal = candidate_eval.objective == current_eval.objective
                diversify = not better and not equal and candidate_eval.objective[0] == current_eval.objective[0] and self.rng.random() < self.config["worse_acceptance_probability"]
                take = better or diversify or (equal and FleetGreedyDispatcher.plan_key(candidate) <= FleetGreedyDispatcher.plan_key(current))
                if new_best:
                    best,best_eval = candidate,candidate_eval
                    stale = 0
                    reward = self.config["rewards"]["new_best"]
                else:
                    stale += 1
                    reward = self.config["rewards"]["current_improvement" if better else "accepted" if take else "rejected"]
                previous = current_eval.objective
                if take:
                    current,current_eval = candidate,candidate_eval
                    accepted += 1
                improved += int(better)
                for kind,name in (("destroy",destroy),("repair",repair)):
                    weights[kind][name] = max(self.config["minimum_operator_weight"],(1-self.config["reaction"])*weights[kind][name]+self.config["reaction"]*reward)
                trace.append({"iteration":iteration+1,"destroy":destroy,"repair":repair,"removed_task_ids":list(removed),
                              "destroy_changed_plan":changed,
                              "probabilities":probabilities,"candidate_score":list(candidate_eval.objective),"previous_current_score":list(previous),
                              "accepted":take,"diversification":diversify,"new_best":new_best,"reward":reward,
                              "best_score":list(best_eval.objective),"weights_after":{kind:dict(group) for kind,group in weights.items()}})
                if stale >= self.config["no_improvement_limit"]:
                    reason = "no_improvement_limit"
                    break
        assert best_eval.objective <= initial_eval.objective
        statistics = {"initial_score":list(initial_eval.objective),"best_score":list(best_eval.objective),"best_not_worse":True,
                      "iterations":len(trace),"attempted_iterations":attempted,"evaluation_requests":self.requests,
                      "shared_evaluations":self.shared_evaluations,"evaluation_cache_hits":self.cache_hits,
                      "accepted":accepted,"current_improvements":improved,"best_improvements":sum(t["new_best"] for t in trace),
                      "operator_usage":usage,"final_weights":weights,"stop_reason":reason,"trace":trace}
        return SearchResult(best,best_eval,statistics)


class ALNSOnlineDispatcher(FleetGreedyDispatcher):
    """Reuse Greedy's facade, commitment submission and online trigger contract."""
    def __init__(self, planner, depot_id, service, configuration):
        super().__init__(planner,depot_id,service)
        self.configuration = dict(configuration)
        self.search_history = []
        self.initial_construction_seconds = self.search_seconds = 0.

    def propose(self, ctx):
        import time
        start = time.perf_counter()
        initial,initial_eval = super().propose(ctx)
        self.initial_construction_seconds += time.perf_counter()-start
        start = time.perf_counter()
        seed = observation_seed(self.configuration["search_seed"],ctx)
        search = ALNSSearch(self.evaluator,ctx,self.configuration,seed)
        result = search.run(initial)
        self.search_seconds += time.perf_counter()-start
        assert result.evaluation.objective <= initial_eval.objective
        self.candidate_evaluations += search.shared_evaluations
        self.search_history.append({"now":ctx.observation["now"],"seed":seed,**result.statistics})
        return result.plans,result.evaluation
