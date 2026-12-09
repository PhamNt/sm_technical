import copy
import json

from backend.app.late_risk import FEATURES, committed_features
from ml.preprocess import ROOT
from research import risk_aware_alns_shadow as pilot
from simulation.alns import ALNSOnlineDispatcher
from simulation.engine import SimulationEngine
from simulation.run_greedy import drive
from test_sandbox import GeometryRouter, World, tiny_scenario


class Scorer:
    def score(self, features):
        assert set(features) == set(FEATURES)
        return .25, None


class CheckingObserver(pilot.Observer):
    def capture(self, ctx, plans, result, depot):
        before = copy.deepcopy(result)
        if result is not None:
            for trip in result.schedules:
                decision = {'stops': [{'task_ids': s.task_ids} for s in trip.plan.stops],
                            'predicted_travel_seconds': trip.travel, 'predicted_waiting_seconds': trip.waiting}
                for position, stop in enumerate(trip.plan.stops, 1):
                    for tid in stop.task_ids:
                        feature = pilot.features_for(ctx, trip, position, tid)
                        assert feature == committed_features(decision, ctx.tasks[tid], trip.quantity, feature['predicted_slack_seconds'])
        super().capture(ctx, plans, result, depot)
        assert result == before


def execute(observer=None):
    routing = GeometryRouter()
    scenario = tiny_scenario()
    engine = SimulationEngine(scenario, routing, World(routing))
    config = json.loads((ROOT / 'config/alns.json').read_text())
    dispatcher = ALNSOnlineDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config)
    if observer is not None:
        dispatcher.evaluator = pilot.ShadowEvaluator(dispatcher.evaluator, observer)
    drive(engine, dispatcher)
    return {'simulation': engine.result(), 'decisions': dispatcher.decisions,
            'solutions': dispatcher.solution_history, 'search': dispatcher.search_history,
            'evaluations': dispatcher.evaluator.evaluations}


def test_genuine_search_capture_has_exact_features_and_operational_parity():
    observer = CheckingObserver(Scorer())
    assert execute() == execute(observer)
    assert observer.states and any(s['candidates'] for s in observer.states)
    assert len(observer.states) <= 10
    assert all(len(s['candidates']) <= 3 for s in observer.states)
    for state in observer.states:
        for candidate in state['candidates']:
            assert len(candidate['task_set']) == len(set(candidate['task_set']))
            assert 'hidden' not in candidate['task_set']


def test_strict_capture_limits_do_not_change_decisions(monkeypatch):
    monkeypatch.setattr(pilot, 'MAX_STATES', 1)
    monkeypatch.setattr(pilot, 'MAX_CANDIDATES', 1)
    observer = CheckingObserver(Scorer())
    assert execute() == execute(observer)
    assert len(observer.states) == 1
    assert len(observer.states[0]['candidates']) == 1


def test_non_search_evaluation_is_not_reported_as_alns_candidate():
    observer = pilot.Observer(Scorer())
    routing = GeometryRouter()
    engine = SimulationEngine(tiny_scenario(), routing, World(routing))
    config = json.loads((ROOT / 'config/alns.json').read_text())
    dispatcher = ALNSOnlineDispatcher(engine.planner(), engine.depot.location_id, tiny_scenario().service, config)
    wrapped = pilot.ShadowEvaluator(dispatcher.evaluator, observer)
    context = wrapped.context()
    result = wrapped.evaluate(context, ())
    assert result is not None
    assert not observer.states
