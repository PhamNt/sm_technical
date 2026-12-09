import json

from backend.app.late_risk import FEATURES
from ml.preprocess import ROOT
from research import risk_aware_alns_shadow2 as pilot
from simulation.alns import ALNSOnlineDispatcher
from simulation.engine import SimulationEngine
from simulation.run_greedy import drive
from test_sandbox import GeometryRouter, World, tiny_scenario


def execute(shadow=False, observer_class=pilot.ConditionalObserver):
    routing = GeometryRouter()
    scenario = tiny_scenario()
    engine = SimulationEngine(scenario, routing, World(routing))
    config = json.loads((ROOT / 'config/alns.json').read_text())
    observer = observer_class(None)
    cls = pilot.ShadowDispatcher if shadow else ALNSOnlineDispatcher
    dispatcher = cls(engine.planner(), engine.depot.location_id, scenario.service, config,
                     **({'observer': observer} if shadow else {}))
    class Scorer:
        def score(self, features):
            assert set(features) == set(FEATURES)
            assert len(dispatcher.decisions) == observer.commits_at_begin
            assert observer.inside_finish
            return .25, None
    observer.scorer = Scorer()
    drive(engine, dispatcher)
    return ({'simulation': engine.result(), 'decisions': dispatcher.decisions,
             'solutions': dispatcher.solution_history, 'search': dispatcher.search_history,
             'evaluations': dispatcher.evaluator.evaluations}, observer)


class CheckedObserver(pilot.ConditionalObserver):
    inside_finish = False
    def begin(self, ctx):
        self.commits_at_begin = len({t['assigned_trip'] for t in ctx.tasks.values() if t['assigned_trip']})
        super().begin(ctx)
    def finish(self):
        self.inside_finish = True
        super().finish()
        self.inside_finish = False


def test_conditional_real_candidates_score_before_commit_without_policy_changes():
    baseline, _ = execute()
    shadow, observer = execute(True, CheckedObserver)
    assert baseline == shadow
    assert observer.states
    for state in observer.states:
        assert state['pending_count'] >= 2
        assert 2 <= len(state['candidates']) <= 5
        assert len({c['candidate_id'] for c in state['candidates']}) == len(state['candidates'])
        assert all('hidden' not in c['task_set'] for c in state['candidates'])


def test_same_task_set_retention_preference_is_bounded_and_risk_independent():
    pool = []
    for i in range(5):
        pilot.retain(pool, {'task_set': (str(i),), 'id': i})
    pilot.retain(pool, {'task_set': ('0',), 'id': 'matching'})
    assert len(pool) == 5 and pilot.pair_count(pool) == 1
    ids = [p['id'] for p in pool]
    pilot.retain(pool, {'task_set': ('new',), 'id': 'unmatched'})
    assert [p['id'] for p in pool] == ids


def test_global_state_and_candidate_limits_preserve_parity(monkeypatch):
    monkeypatch.setattr(pilot, 'MAX_STATES', 1)
    monkeypatch.setattr(pilot, 'MAX_CANDIDATES', 2)
    baseline, _ = execute()
    shadow, observer = execute(True, CheckedObserver)
    assert baseline == shadow
    assert len(observer.states) == 1
    assert len(observer.states[0]['candidates']) == 2
    assert observer.statistics['states_fewer_than_two_pending'] > 0 or observer.statistics['states_after_sample_cap_not_screened'] > 0
