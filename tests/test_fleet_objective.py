"""Corrected contract regressions alongside unchanged historical counterexamples."""
import copy
import json
from datetime import timedelta

import pytest

from cache.test_phase6_final_audit import START, Router, World, plan, setup, task
from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import Scenario, ServiceDurations, Shipper, StopPlan, TripPlan
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import drive, validate_invariants
from simulation.solution import InvalidSolution


def corrected(*args, **kwargs):
    engine, old = setup(*args, **kwargs)
    return engine, FleetGreedyDispatcher(engine.planner(), "depot", old.service)


def test_parallel_solution_scores_full_fleet_and_dispatches_both_idle_shippers():
    tasks = [task("A","a",1,10),task("B","b",1,10)]
    engine, greedy = corrected(tasks,{"depot":0,"a":10,"b":-10},50,2,2)
    ctx = greedy.evaluator.context()
    merged = greedy.evaluator.evaluate(ctx,(plan("s1",("a",["A"]),("b",["B"])),))
    parallel = greedy.evaluator.evaluate(ctx,(plan("s1",("a",["A"])),plan("s2",("b",["B"]))))
    partial = greedy.evaluator.evaluate(ctx,(plan("s1",("a",["A"])),))
    assert partial.objective[0] == 1  # Not scheduled in this solution; not claimed impossible.
    assert merged.objective == (0,20.,40.)
    assert parallel.objective == (0,0.,40.)
    assert parallel.objective < merged.objective
    drive(engine,greedy)
    assert len(greedy.decisions) == 2
    assert engine.objective() == parallel.objective


def test_two_fixed_orders_avoid_capacity_seed_counterexample():
    engine, greedy = corrected([task("A","a",10),task("B","b",5),task("C","b",5)],{"depot":0,"a":2,"b":3},6,10)
    drive(engine,greedy)
    assert set(greedy.decisions[0]["task_ids"]) == {"B","C"}
    assert engine.objective() == (1,0.,6.)
    assert greedy.estimated_objective() == [1,0.,6.]
    assert "estimated_objective_U_L_T" not in greedy.decisions[0]  # Legacy local score label is absent.


def test_deadline_completion_and_future_trip_lookahead():
    engine, greedy = corrected([task("urgent","a",1,5),task("later","b",1,100)],{"depot":0,"a":10,"b":-10},50,1)
    greedy.dispatch()
    assert greedy.decisions[0]["task_ids"] == ["urgent"]
    history = greedy.solution_history[0]
    assert history["estimated_solution_score_U_L_T"] == [0,5.,40.]
    assert len(history["tentative_trips"]) == 2
    assert len(greedy.decisions) == 1  # Later trip is not reserved or submitted.
    assert engine.planning_state()["tasks"][1]["status"] == "PENDING"
    drive(engine,greedy)
    assert engine.objective() == (0,5.,40.)


def test_unfinished_assigned_is_counted_at_horizon_without_using_actual_travel():
    engine, greedy = corrected([task("A","a",1,20)],{"depot":0,"a":10},50,1,speed=.01)
    greedy.dispatch()
    initial = greedy.estimated_objective()
    assert initial == [0,0.,20.]
    engine.advance(START+timedelta(seconds=45))
    assert greedy.estimated_objective() == [1,0.,20.]  # Restart-full-leg forecast cannot finish by horizon.
    engine.run()
    assert greedy.estimated_objective() == [1,0.,20.]
    assert engine.objective() == (1,0.,50.)  # Predicted budget T != actual elapsed T.


def test_no_unreleased_or_actual_traffic_access_during_planning():
    decisions = []
    for extra in ([],[task("hidden","a",1,1000)]):
        if extra:
            extra[0].release_time = extra[0].ready_time = START+timedelta(seconds=100)
        engine, greedy = corrected([task("A","a",1),*extra],{"depot":0,"a":10},50,2)
        def forbidden(*args):
            raise AssertionError("Planning read actual traffic")
        engine._traffic.traverse_seconds = engine._traffic.distance_during = forbidden
        greedy.dispatch()
        decisions.append(greedy.decisions)
        assert greedy.solution_history[0]["released_task_ids"] == ["A"]
    assert decisions[0] == decisions[1]


def test_future_actual_variation_does_not_change_proposal():
    proposals = []
    for speed in (.01,100.):
        engine, greedy = corrected([task("A","a",1)],{"depot":0,"a":10},50,1,speed=speed)
        greedy.dispatch()
        proposals.append((greedy.decisions,greedy.solution_history))
    assert proposals[0] == proposals[1]


def test_commitments_cannot_be_edited_or_submitted_twice():
    engine, greedy = corrected([task("A","a",1),task("B","b",1)],{"depot":0,"a":10,"b":-10},100,2)
    evaluator = greedy.evaluator
    ctx = evaluator.context()
    trip = evaluator.evaluate(ctx,(plan("s1",("a",["A"])),)).schedules[0]
    evaluator.submit(ctx,trip)
    immutable = copy.deepcopy(evaluator._commitments)
    with pytest.raises(InvalidSolution):
        evaluator.evaluate(evaluator.context(),(plan("s1",("a",["A"]),("b",["B"])),))
    with pytest.raises(InvalidSolution):
        evaluator.submit(ctx,trip)
    assert evaluator._commitments == immutable
    assert [t["status"] for t in engine.planning_state()["tasks"]] == ["ASSIGNED","PENDING"]


def test_shared_validator_duplicate_capacity_and_invalid_location():
    engine, greedy = corrected([task("A","a",1),task("B","b",1)],{"depot":0,"a":10,"b":-10},100,1)
    ev,ctx = greedy.evaluator,greedy.evaluator.context()
    for candidate in ((plan("s1",("a",["A","A"])),),
                      (plan("s1",("a",["A"]),("b",["B"])),),
                      (plan("s1",("b",["A"])),)):
        with pytest.raises(InvalidSolution):
            ev.evaluate(ctx,candidate)


def test_known_completed_lateness_updates_but_travel_budget_stays_predicted():
    engine, greedy = corrected([task("A","a",1,20)],{"depot":0,"a":10},100,1,speed=.25)
    drive(engine,greedy)
    assert engine.objective() == (0,20.,80.)
    assert greedy.estimated_objective() == [0,20.,20.]


def test_return_unload_and_vehicle_sequencing_are_shared_constraints():
    engine, greedy = corrected([task("A","a",1),task("B","b",1)],{"depot":0,"a":10,"b":-10},30,1)
    ctx = greedy.evaluator.context()
    assert greedy.evaluator.evaluate(ctx,(plan("s1",("a",["A"])),plan("s1",("b",["B"])))) is None
    assert greedy.evaluator.evaluate(ctx,(plan("s1",("a",["A"])),)).objective[0] == 1


def test_reordered_tasks_have_deterministic_ties():
    decisions = []
    tasks = [task("B","b",1),task("A","a",1)]
    for order in (tasks,tasks[::-1]):
        engine,greedy = corrected(order,{"depot":0,"a":10,"b":-10},100,2,2)
        drive(engine,greedy)
        decisions.append(greedy.decisions)
    assert decisions[0] == decisions[1]


def test_finished_observation_cannot_schedule_new_tasks():
    engine, greedy = corrected([task("A","a",1)],{"depot":0,"a":10},50,1)
    engine.run()  # Pending, no pickup was ever submitted.
    assert greedy.estimated_objective() == [1,0.,0.]
    with pytest.raises(InvalidSolution,match="after the fixed horizon"):
        greedy.evaluator.evaluate(greedy.evaluator.context(),(plan("s1",("a",["A"])),))


@pytest.mark.parametrize("horizon,feasible",[(29,False),(30,True)])
def test_unload_included_and_horizon_boundary_matches_engine(horizon,feasible):
    router = Router({"depot":0,"a":10})
    service = ServiceDurations(0,0,10,0)
    scenario = Scenario("unit",START,START+timedelta(seconds=horizon),(task("A","a",1),),(Shipper("s1",1),),service)
    engine = SimulationEngine(scenario,router,World(router))
    greedy = FleetGreedyDispatcher(engine.planner(),"depot",service)
    result = greedy.evaluator.evaluate(greedy.evaluator.context(),(plan("s1",("a",["A"])),))
    assert (result is not None) == feasible
    drive(engine,greedy)
    assert engine.kpis()["completed_trips"] == int(feasible)


def test_unknown_external_commitment_must_not_receive_zero_prediction_budget():
    engine,greedy = corrected([task("A","a",1)],{"depot":0,"a":10},50,1)
    engine.planner().submit_trip(plan("s1",("a",["A"])))
    with pytest.raises(InvalidSolution,match="shared evaluator"):
        greedy.evaluator.context()


def test_shared_ready_wait_pickup_and_unload_match_engine():
    router = Router({"depot":0,"a":10})
    tasks = [task("A","a",1),task("B","a",1)]
    tasks[1].ready_time = START+timedelta(seconds=15)
    service = ServiceDurations(3,2,5,1)
    scenario = Scenario("unit",START,START+timedelta(seconds=100),tuple(tasks),(Shipper("s1",2),),service)
    engine = SimulationEngine(scenario,router,World(router))
    greedy = FleetGreedyDispatcher(engine.planner(),"depot",service)
    ctx = greedy.evaluator.context()
    result = greedy.evaluator.evaluate(ctx,(plan("s1",("a",["A","B"])),))
    scheduled = result.schedules[0]
    assert scheduled.waiting == 5
    assert {at for _,at in scheduled.pickups} == {START+timedelta(seconds=22)}
    assert scheduled.returned == START+timedelta(seconds=32)
    assert scheduled.unloaded == START+timedelta(seconds=39)
    greedy.evaluator.submit(ctx,scheduled)
    engine.run()
    actual = engine.result()["trips"][0]
    assert actual["stops"][0]["service_end_time"] == "2019-03-04T08:00:22-05:00"
    assert actual["completed_at"] == "2019-03-04T08:00:39-05:00"


@pytest.mark.parametrize("count",[30,60,100])
def test_corrected_workloads_v2_replay_and_unchanged_history(count):
    document = json.loads((ROOT/f"data/simulation/greedy_fleet_v2/load_{count}_v2.json").read_text())
    assert document["baseline_version"] == "greedy_fleet_v2"
    assert document["traffic"]["traffic_version"] == "v2" and document["traffic"]["seed"] == 7301
    assert document["counts"]["invalid_plan_submissions"] == 0
    assert len(set(document["replay"]["digests"])) == 1
    for p,digest in {**document["input_sha256"],**document["code_sha256"]}.items():
        assert sha256(ROOT/p) == digest
    deterministic = {k:document[k] for k in ("baseline_version","objective_contract","simulation","decisions","solution_history","estimated_solution_score_U_L_T","traffic","invariants","counts")}
    assert replay_digest(deterministic) == document["replay_sha256"]
    validate_invariants(document["simulation"],document["decisions"])
    assert document["estimated_solution_score_U_L_T"][:2] == document["simulation"]["kpi"]["objective_lex_U_L_T"][:2]
