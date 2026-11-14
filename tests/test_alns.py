import copy
import itertools
import json
import math
from dataclasses import replace
from datetime import timedelta

import pytest

from cache.test_phase6_final_audit import START, Router, World, plan, setup, task
from ml.preprocess import ROOT, sha256
from simulation.alns import ALNSOnlineDispatcher, ALNSSearch, DESTROY, REPAIR, remove_tasks, task_ids
from simulation.checks import replay_digest
from simulation.domain import Scenario, ServiceDurations, Shipper, TripPlan
from simulation.engine import PlanRejected, SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_alns import CONFIG, pilot_scenarios, summarize_pairs
from simulation.run_greedy import drive, validate_invariants
from simulation.solution import InvalidSolution


@pytest.fixture
def configuration():
    return json.loads(CONFIG.read_text())


class MetricRouter(Router):
    def length(self, edge):
        nodes = {self.nodes[name]:point for name,point in self.positions.items()}
        return math.dist(nodes[edge[0]],nodes[edge[1]])


def metric_fixture(configuration):
    # Controlled cheapest-insertion counterexample, not a replacement dataset.
    points = {"depot":(0,0),"a":(-17,-15),"b":(-15,3),"c":(-10,-1),"d":(-4,18),"e":(-7,18),"f":(-18,17)}
    router = MetricRouter(points)
    scenario = Scenario("unit",START,START+timedelta(seconds=1000),tuple(task(chr(65+i),chr(97+i),1,1000) for i in range(6)),
                        (Shipper("s1",6),),ServiceDurations(0,0,0,0))
    engine = SimulationEngine(scenario,router,World(router))
    greedy = FleetGreedyDispatcher(engine.planner(),"depot",scenario.service)
    ctx = greedy.evaluator.context()
    initial,score = greedy.propose(ctx)
    return engine,greedy,ctx,initial,score,router


def capacity_fixture():
    router = Router({"depot":0,"a":1,"b":10})
    scenario = Scenario("unit",START,START+timedelta(seconds=20),(task("A","a",1),task("B","b",2)),
                        (Shipper("s1",2),Shipper("s2",1)),ServiceDurations(0,0,0,0))
    engine = SimulationEngine(scenario,router,World(router))
    greedy = FleetGreedyDispatcher(engine.planner(),"depot",scenario.service)
    return engine,greedy


@pytest.mark.parametrize("operator",DESTROY)
def test_destroy_really_removes_only_tentative_whole_tasks(operator,configuration):
    _,greedy,ctx,initial,_,_ = metric_fixture(configuration)
    original = copy.deepcopy(initial)
    search = ALNSSearch(greedy.evaluator,ctx,configuration,9101)
    changed,removed = search.destroy(operator,initial,2)
    assert len(removed) == 2 and changed != initial
    assert set(task_ids(changed)) == set(task_ids(initial))-set(removed)
    assert initial == original
    assert greedy.evaluator.evaluate(ctx,changed) is not None


def test_destroy_operators_have_distinct_effects_on_controlled_fixture(configuration):
    _,greedy,ctx,initial,_,_ = metric_fixture(configuration)
    removals = [ALNSSearch(greedy.evaluator,ctx,configuration,9101).destroy(name,initial,2)[1] for name in DESTROY]
    assert len(set(removals)) >= 2


@pytest.mark.parametrize("operator",REPAIR)
def test_repair_validates_ready_service_capacity_horizon_and_unique_tasks(operator,configuration):
    _,greedy,ctx,initial,_,_ = metric_fixture(configuration)
    partial = remove_tasks(initial,{"A","C","E"})
    repaired = ALNSSearch(greedy.evaluator,ctx,configuration,9101).repair(operator,partial)
    result = greedy.evaluator.evaluate(ctx,repaired)
    ids = task_ids(repaired)
    assert result is not None and len(ids) == len(set(ids)) == 6
    assert all(s.quantity <= ctx.shippers[s.plan.shipper_id]["capacity"] and s.unloaded <= ctx.horizon for s in result.schedules)


def test_regret2_prioritizes_a_unique_feasible_shipper(configuration):
    _,greedy = capacity_fixture()
    ctx = greedy.evaluator.context()
    simple = ALNSSearch(greedy.evaluator,ctx,configuration,9101).repair("greedy",())
    regret = ALNSSearch(greedy.evaluator,ctx,configuration,9101).repair("regret2",())
    assert greedy.evaluator.evaluate(ctx,simple).objective == (1,0.,2.)
    assert greedy.evaluator.evaluate(ctx,regret).objective == (0,0.,22.)


def test_real_search_improves_initial_greedy_U_and_preserves_best(configuration):
    _,greedy = capacity_fixture()
    ctx = greedy.evaluator.context()
    initial,score = greedy.propose(ctx)
    assert score.objective == (1,0.,2.)
    result = ALNSSearch(greedy.evaluator,ctx,configuration,9101).run(initial)
    assert result.evaluation.objective == (0,0.,22.)
    assert result.statistics["best_improvements"] >= 1


def test_real_search_improves_route_and_has_independent_small_oracle(configuration):
    _,greedy,ctx,initial,score,router = metric_fixture(configuration)
    result = ALNSSearch(greedy.evaluator,ctx,configuration,9101).run(initial)
    assert score.objective[2] == pytest.approx(99.36762814658219)
    assert result.evaluation.objective[2] == pytest.approx(90.61539273494364)
    # Enumeration is only a six-task test oracle; ALNS never calls it.
    points = router.positions
    optimum = min(sum(math.dist(points[a],points[b]) for a,b in zip(("depot",*order),(*order,"depot"))) for order in itertools.permutations("abcdef"))
    assert result.evaluation.objective[2] == pytest.approx(optimum)
    assert result.evaluation.objective < score.objective
    assert all(tuple(t["best_score"]) <= score.objective for t in result.statistics["trace"])


def test_adaptation_changes_weights_and_next_selection_probabilities(configuration):
    _,greedy,ctx,initial,_,_ = metric_fixture(configuration)
    stats = ALNSSearch(greedy.evaluator,ctx,configuration,9101).run(initial).statistics
    weights = {"destroy":dict.fromkeys(DESTROY,1.),"repair":dict.fromkeys(REPAIR,1.)}
    assert stats["best_improvements"] > 0
    for step in stats["trace"]:
        for kind in weights:
            expected = {n:w/sum(weights[kind].values()) for n,w in weights[kind].items()}
            assert step["probabilities"][kind] == pytest.approx(expected)
            name = step[kind]
            weights[kind][name] = max(configuration["minimum_operator_weight"],(1-configuration["reaction"])*weights[kind][name]+configuration["reaction"]*step["reward"])
        assert step["weights_after"] == weights
        assert step["destroy_changed_plan"]
    assert weights == stats["final_weights"]
    assert any(v != 1. for group in weights.values() for v in group.values())
    assert any(len(set(t["probabilities"]["destroy"].values())) > 1 for t in stats["trace"][1:])
    assert all(stats["operator_usage"]["destroy"][name] > 0 for name in DESTROY)
    assert all(stats["operator_usage"]["repair"][name] > 0 for name in REPAIR)


def test_search_is_deterministic_at_same_snapshot_and_uses_shared_objective(configuration):
    _,greedy,ctx,initial,score,_ = metric_fixture(configuration)
    first = ALNSSearch(greedy.evaluator,ctx,configuration,9101).run(initial)
    second = ALNSSearch(greedy.evaluator,ctx,configuration,9101).run(initial)
    assert first == second
    assert first.evaluation.objective == greedy.evaluator.evaluate(ctx,first.plans).objective
    assert first.evaluation.objective <= score.objective


def test_diversification_never_discards_best_or_accepts_worse_U(configuration,monkeypatch):
    engine,old = setup([task("A","a",1,10),task("B","b",1,10)],{"depot":0,"a":10,"b":-10},50,2,2)
    greedy = FleetGreedyDispatcher(engine.planner(),"depot",old.service)
    ctx = greedy.evaluator.context()
    initial = (plan("s1",("a",["A"])),plan("s2",("b",["B"])))
    for worse,should_accept in (((plan("s1",("a",["A"]),("b",["B"])),),True),((plan("s1",("a",["A"])),),False)):
        cfg = {**configuration,"worse_acceptance_probability":1.,"max_iterations":2,"no_improvement_limit":2}
        search = ALNSSearch(greedy.evaluator,ctx,cfg,9101)
        monkeypatch.setattr(search,"destroy",lambda name,plans,amount:(remove_tasks(plans,{"A"}),("A",)))
        monkeypatch.setattr(search,"repair",lambda name,plans:worse)
        result = search.run(initial)
        assert result.plans == initial and result.evaluation.objective == (0,0.,40.)
        assert result.statistics["trace"][0]["accepted"] == should_accept
        assert result.statistics["trace"][0]["diversification"] == should_accept


def test_request_budget_and_no_improvement_stop_are_finite(configuration):
    _,greedy,ctx,initial,_,_ = metric_fixture(configuration)
    result = ALNSSearch(greedy.evaluator,ctx,{**configuration,"max_evaluation_requests":2},9101).run(initial)
    assert result.statistics["evaluation_requests"] <= 2
    assert result.statistics["stop_reason"] == "evaluation_request_limit"
    assert result.evaluation.objective <= greedy.evaluator.evaluate(ctx,initial).objective
    assert result.statistics["iterations"] <= configuration["max_iterations"]


def test_cache_does_not_bypass_return_to_depot_validator(configuration):
    _,greedy,ctx,initial,_,_ = metric_fixture(configuration)
    search = ALNSSearch(greedy.evaluator,ctx,configuration,9101)
    assert search.evaluate(initial) is not None
    invalid = (replace(initial[0],return_to_depot=False),*initial[1:])
    with pytest.raises(InvalidSolution,match="depot-return"):
        search.evaluate(invalid)


def test_online_planner_cannot_read_hidden_future_or_actual_traffic(configuration):
    observations = []
    for future in ([],[task("hidden","a",1,1000)]):
        if future:
            future[0].release_time = future[0].ready_time = START+timedelta(seconds=200)
        engine,old = setup([task("A","a",1),task("B","b",1),*future],{"depot":0,"a":10,"b":-10},100,2,2)
        planner = ALNSOnlineDispatcher(engine.planner(),"depot",old.service,configuration)
        def forbidden(*args):
            raise AssertionError("Planner read execution traffic")
        engine._traffic.traverse_seconds = engine._traffic.distance_during = forbidden
        now = engine.now
        planner.dispatch()
        assert engine.now == now
        assert planner.solution_history[0]["released_task_ids"] == ["A","B"]
        observations.append((planner.decisions,planner.search_history))
    assert observations[0] == observations[1]


def test_assigned_horizon_commitments_and_invalid_submission_rules(configuration):
    engine,old = setup([task("A","a",1,20),task("B","b",1)],{"depot":0,"a":10,"b":-10},50,2,speed=.01)
    planner = ALNSOnlineDispatcher(engine.planner(),"depot",old.service,configuration)
    planner.dispatch()
    commitments = copy.deepcopy(planner.evaluator._commitments)
    ctx = planner.evaluator.context()
    assert ctx.tasks["A"]["status"] == "ASSIGNED"
    assert ctx.tasks["B"]["status"] == "PENDING"  # Later trip remains tentative.
    tentative,_ = planner.propose(ctx)
    assert set(task_ids(tentative)) <= {"B"}
    with pytest.raises(InvalidSolution):
        planner.evaluator.evaluate(ctx,(plan("s1",("a",["A"])),))
    with pytest.raises(PlanRejected):
        engine.planner().submit_trip(plan("s1",("a",["A"])))
    engine.run()
    assert planner.estimated_objective()[0] == engine.objective()[0] == 2
    assert planner.evaluator._commitments == commitments


def test_online_multiple_trips_ready_service_unload_and_lateness(configuration):
    router = Router({"depot":0,"a":10})
    first,second = task("A","a",2,35),task("B","a",2,100)
    first.ready_time = START+timedelta(seconds=30)
    service = ServiceDurations(3,2,5,1)
    scenario = Scenario("unit",START,START+timedelta(seconds=100),(first,second),(Shipper("s1",2),),service)
    engine = SimulationEngine(scenario,router,World(router))
    planner = ALNSOnlineDispatcher(engine.planner(),"depot",service,configuration)
    drive(engine,planner)
    kpi = engine.kpis()
    assert kpi["completed_trips"] == 2 and kpi["completed_tasks"] == 2
    assert kpi["total_lateness_seconds"] == 2
    assert kpi["picked_quantity"] == kpi["delivered_quantity"] == 4
    assert kpi["onboard_quantity"] == 0
    assert all(d["quantity"] <= 2 for d in planner.decisions)


def test_no_feasible_tasks_online_loop_terminates(configuration):
    engine,old = setup([task("large","a",10)],{"depot":0,"a":10},50,1)
    planner = ALNSOnlineDispatcher(engine.planner(),"depot",old.service,configuration)
    stats = drive(engine,planner)
    assert engine.finished and engine.objective()[0] == 1
    assert stats["event_advance_calls"] == 1
    assert all(h["iterations"] == 0 for h in planner.search_history)


def test_pilot_selection_is_fixed_and_does_not_mutate_original_scenarios(configuration):
    cases = pilot_scenarios(configuration)
    assert [len(s.tasks) for s in cases] == [30,60,100,60,140]
    assert [int((cases[i].tasks[0].deadline-cases[i].tasks[0].ready_time).total_seconds()) for i in (3,4)] == [900,1800]
    assert [len(s.tasks) for s in pilot_scenarios(configuration,True)] == [30,60,100]


@pytest.mark.parametrize("scenario_id",["load_30","load_60","load_100","pilot_n60_d15_g11001_t7301","pilot_n140_d30_g11001_t7301"])
def test_pilot_end_to_end_replay_and_protected_inputs(scenario_id):
    doc = json.loads((ROOT/f"data/simulation/alns_online_v1/{scenario_id}.json").read_text())
    alns,greedy = doc["alns"],doc["greedy"]
    assert alns["traffic"]["realization_id"] == greedy["traffic"]["realization_id"]
    assert alns["traffic"]["traffic_version"] == "v2"
    assert alns["replay"]["verified"] and len(set(alns["replay"]["digests"])) == 1
    assert not alns["search_totals"]["initial_not_worse_violations"]
    assert alns["counts"]["invalid_plan_submissions"] == 0
    for p,digest in {**doc["input_sha256"],**doc["code_sha256"]}.items():
        assert sha256(ROOT/p) == digest
    keys = ("algorithm","objective_contract","configuration","simulation","decisions","solution_history","search_history","search_totals","estimated_solution_score_U_L_T","traffic","invariants","counts")
    assert replay_digest({k:alns[k] for k in keys}) == alns["replay_sha256"]
    validate_invariants(alns["simulation"],alns["decisions"])
    assert all(tuple(h["best_score"]) <= tuple(h["initial_score"]) for h in alns["search_history"])
