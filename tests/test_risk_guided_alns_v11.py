import json
from datetime import timedelta

from ml.preprocess import ROOT
from research.risk_guided_alns_v11 import PartialRiskDispatcher, PartialRiskSearch
from simulation.alns import ALNSSearch, ALNSOnlineDispatcher
from simulation.domain import TripPlan, StopPlan
from simulation.engine import SimulationEngine
from simulation.run_greedy import drive, validate_invariants
from test_risk_guided_alns import fixture, scorer
from test_sandbox import GeometryRouter, World, tiny_scenario


def search(model, cap=24):
    _, evaluator, ctx, plans, config = fixture()
    guided = PartialRiskSearch(evaluator, ctx, config, 0, risk_enabled=True, scorer=model, inference_cap=cap)
    guided.evaluate(plans)
    return guided, plans


def test_supported_subset_scores_without_clipping_or_zero_for_outside_task():
    model = scorer(); model.ranges['stop_position'] = (1, 1)
    guided, plans = search(model)
    guided.destroy('related', plans, 1)
    cv = guided.metrics['coverage_trace'][-1]
    assert len(cv['scoped_task_ids']) == 2 and len(cv['valid_scores']) == 1
    assert cv['selected_anchor'] in cv['valid_scores']
    assert guided.metrics['partial_coverage_calls'] == 1
    assert guided.metrics['predict_proba_calls'] == 1
    assert any(t['probability'] is None and t['reason'].startswith('outside_train_range') for t in guided.metrics['new_score_trace'])


def test_one_supported_score_remains_usable_when_budget_exhausts():
    guided, plans = search(scorer(), cap=1)
    guided.destroy('related', plans, 1)
    guided.destroy('related', plans, 1)
    assert guided.metrics['risk_anchor_calls'] == guided.metrics['partial_coverage_calls'] == 2
    assert guided.metrics['scorer_calls'] == guided.metrics['predict_proba_calls'] == 1
    assert guided.metrics['risk_cache_hits'] == 1
    assert guided.metrics['coverage_trace'][0]['score_rejections'] == {'inference_budget': 1}


def test_no_valid_score_delegates_original_operator_and_rng():
    guided, plans = search(scorer(outside=True))
    native = ALNSSearch(guided.evaluator, guided.ctx, guided.config, 0)
    assert guided.destroy('related', plans, 1) == native.destroy('related', plans, 1)
    assert guided.rng.getstate() == native.rng.getstate()
    assert guided.metrics['fallback_reasons']['no_valid_scores'] == 1
    assert guided.metrics['predict_proba_calls'] == 0


def test_busy_shipper_task_is_skipped_while_idle_due_now_task_can_anchor():
    engine, evaluator, ctx, _, config = fixture()
    committed = TripPlan('s1', (StopPlan('a', ('A',)),))
    evaluator.submit(ctx, evaluator.evaluate(ctx, (committed,)).schedules[0])
    engine.advance(engine.now + timedelta(seconds=5))
    ctx = evaluator.context()
    plans = (TripPlan('s1', (StopPlan('b', ('D',)),)), TripPlan('s2', (StopPlan('b', ('B',)),)))
    guided = PartialRiskSearch(evaluator, ctx, config, 0, risk_enabled=True, scorer=scorer())
    guided.evaluate(plans)
    guided.destroy('related', plans, 1)
    assert guided.metrics['anchor_trace'][-1]['risk_anchor'] == 'B'
    assert guided.metrics['partial_scope_calls'] == 1
    assert guided.metrics['coverage_trace'][-1]['scoped_task_ids'] == ['B']
    assert engine._tasks['A'].assigned_trip is not None
    assert all(r['task_id'] == 'B' for r in guided.metrics['new_score_trace'])


def execute(cls, enabled):
    router = GeometryRouter(); scenario = tiny_scenario()
    engine = SimulationEngine(scenario, router, World(router))
    config = json.loads((ROOT / 'config/alns.json').read_text())
    planner = cls(engine.planner(), engine.depot.location_id, scenario.service, config,
                  **({'risk_enabled': enabled, 'scorer': scorer()} if cls is PartialRiskDispatcher else {}))
    drive(engine, planner)
    validate_invariants(engine.result(), planner.decisions)
    return engine.result(), planner.decisions, planner.solution_history, planner.search_history, planner.evaluator.evaluations


def test_off_parity_and_on_determinism_with_original_constraints():
    assert execute(ALNSOnlineDispatcher, False) == execute(PartialRiskDispatcher, False)
    assert execute(PartialRiskDispatcher, True) == execute(PartialRiskDispatcher, True)
