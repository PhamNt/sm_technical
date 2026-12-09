import json
from datetime import timedelta

import numpy as np
import pytest

from backend.app.late_risk import FEATURES, LateRiskScorer
from ml.preprocess import ROOT
from research.risk_guided_alns import RiskGuidedDispatcher, RiskGuidedSearch
from simulation.alns import ALNSSearch, ALNSOnlineDispatcher
from simulation.domain import StopPlan, TripPlan
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import drive, validate_invariants
from test_sandbox import GeometryRouter, World, tiny_scenario


class Model:
    def __init__(self, error=False):
        self.calls, self.error = 0, error
    def predict_proba(self, frame, **kwargs):
        self.calls += 1
        assert list(frame.columns) == list(FEATURES)
        assert kwargs == {'thread_count': 1}
        if self.error:
            raise ValueError('unit model error')
        return np.array([[.75, .25]])


def scorer(outside=False, error=False):
    result = LateRiskScorer.__new__(LateRiskScorer)
    result.version = 'unit:frozen-model'
    result.ranges = {k: (-1e9, 1e9) for k in FEATURES}
    if outside:
        result.ranges['predicted_slack_seconds'] = (1e8, 1e9)
    result.model = Model(error)
    return result


def fixture():
    router = GeometryRouter()
    scenario = tiny_scenario()
    engine = SimulationEngine(scenario, router, World(router))
    engine.advance(engine.now)
    config = json.loads((ROOT / 'config/alns.json').read_text())
    dispatcher = ALNSOnlineDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config)
    ctx = dispatcher.evaluator.context()
    plans, _ = FleetGreedyDispatcher.propose(dispatcher, ctx)
    return engine, dispatcher.evaluator, ctx, plans, config


def searches(model=None, cap=24, enabled=True):
    engine, evaluator, ctx, plans, config = fixture()
    native = ALNSSearch(evaluator, ctx, config, 0)
    guided = RiskGuidedSearch(evaluator, ctx, config, 0, scorer=model, risk_enabled=enabled, inference_cap=cap)
    native.evaluate(plans); guided.evaluate(plans)
    return native, guided, plans


def test_risk_anchor_ties_by_task_id_preserves_draw_and_no_extra_evaluation():
    native, guided, plans = searches(scorer())
    evaluated_before = guided.evaluator.evaluations
    old = native.destroy('related', plans, 1)
    new = guided.destroy('related', plans, 1)
    assert new[1] == ('A',) and old[1] != new[1]
    assert guided.metrics['anchor_changed'] == 1
    assert native.rng.getstate() == guided.rng.getstate()
    assert guided.evaluator.evaluations == evaluated_before
    assert guided.metrics['predict_proba_calls'] == guided.metrics['scorer_calls'] == 2


@pytest.mark.parametrize('reason,model,cap', [
    ('scorer_unavailable', None, 24),
    ('outside_train_range:predicted_slack_seconds', scorer(outside=True), 24),
    ('scorer_error:ValueError', scorer(error=True), 24),
    ('inference_budget', scorer(), 1),
])
def test_fallback_is_original_operator_and_rng(reason, model, cap):
    native, guided, plans = searches(model, cap)
    assert native.destroy('related', plans, 1) == guided.destroy('related', plans, 1)
    assert native.rng.getstate() == guided.rng.getstate()
    assert guided.metrics['fallback_reasons'][reason] == 1
    assert guided.metrics['predict_proba_calls'] <= guided.metrics['scorer_calls'] <= cap
    assert all(r['probability'] is None for r in guided.metrics['new_score_trace']) or reason == 'inference_budget'


def test_cache_hits_and_changed_observation_never_reuse_stale_scores():
    _, guided, plans = searches(scorer())
    guided.destroy('related', plans, 1)
    calls = guided.metrics['scorer_calls']
    guided.destroy('related', plans, 1)
    assert guided.metrics['scorer_calls'] == calls
    assert guided.metrics['risk_cache_hits'] == 2
    guided.ctx.tasks['A']['deadline'] = guided.ctx.now + timedelta(seconds=21)
    assert guided._risk_anchor(plans, sorted(['A', 'D'])) == (None, 'observation_changed')
    assert guided.metrics['scorer_calls'] == calls


def test_model_version_and_plan_signature_invalidate_cache():
    _, guided, plans = searches(scorer())
    guided.destroy('related', plans, 1)
    changed = tuple(TripPlan(p.shipper_id, tuple(reversed(p.stops))) for p in plans)
    if changed == plans:
        changed = tuple(TripPlan('s2' if p.shipper_id == 's1' else 's1', p.stops) for p in plans)
    guided.evaluate(changed)
    calls = guided.metrics['scorer_calls']
    guided.destroy('related', changed, 1)
    assert guided.metrics['scorer_calls'] > calls
    guided.scorer.version = 'changed'
    assert guided._risk_anchor(changed, ['A', 'D']) == (None, 'model_version_changed')


def test_future_tentative_trip_falls_back_without_touching_commitment():
    engine, evaluator, ctx, _, config = fixture()
    first = TripPlan('s1', (StopPlan('a', ('A',)),))
    schedule = evaluator.evaluate(ctx, (first,)).schedules[0]
    evaluator.submit(ctx, schedule)
    ctx = evaluator.context()
    future = (TripPlan('s1', (StopPlan('b', ('D',)),)),)
    guided = RiskGuidedSearch(evaluator, ctx, config, 0, scorer=scorer(), risk_enabled=True)
    native = ALNSSearch(evaluator, ctx, config, 0)
    guided.evaluate(future); native.evaluate(future)
    assert guided.destroy('related', future, 1) == native.destroy('related', future, 1)
    assert guided.metrics['fallback_reasons']['incomplete_scope_or_features'] == 1
    assert guided.metrics['predict_proba_calls'] == 0
    assert engine._tasks['A'].assigned_trip is not None
    with pytest.raises(ValueError, match='uncommitted pending'):
        guided.destroy('related', (first,), 1)


def execute(guided=False, enabled=False):
    router = GeometryRouter(); scenario = tiny_scenario()
    engine = SimulationEngine(scenario, router, World(router))
    config = json.loads((ROOT / 'config/alns.json').read_text())
    cls = RiskGuidedDispatcher if guided else ALNSOnlineDispatcher
    planner = cls(engine.planner(), engine.depot.location_id, scenario.service, config,
                  **({'risk_enabled': enabled, 'scorer': scorer()} if guided else {}))
    drive(engine, planner)
    result = engine.result()
    validate_invariants(result, planner.decisions)
    if guided:
        assert all(r['commitments_unchanged'] and r['scorer_calls'] <= 24 for r in planner.risk_history)
        assert all(t['task_id'] != 'hidden' and set(t['features']) == set(FEATURES)
                   for r in planner.risk_history for t in r['new_score_trace'])
    return result, planner.decisions, planner.solution_history, planner.search_history, planner.evaluator.evaluations


def test_risk_off_exact_parity_and_risk_on_determinism():
    assert execute() == execute(True, False)
    assert execute(True, True) == execute(True, True)


def test_search_policy_methods_are_inherited_unchanged():
    for name in ('run', 'repair', 'evaluate', 'insertion_options'):
        assert getattr(RiskGuidedSearch, name) is getattr(ALNSSearch, name)
