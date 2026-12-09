from backend.app.late_risk import FEATURES
from research.risk_guided_alns_v11 import PartialRiskSearch, PartialRiskDispatcher
from research.risk_guided_small_evaluation import slack_control
from test_risk_guided_alns import fixture, scorer
from test_risk_guided_alns_v11 import execute


def vector(slack):
    return dict(zip(FEATURES, [slack, 1, 2, 500., 0., 1, 2]))


def test_slack_control_is_monotonic_without_calling_catboost_or_changing_model():
    frozen = scorer(); frozen.ranges['predicted_slack_seconds'] = (-100., 100.)
    original_model = frozen.model
    control = slack_control(frozen)
    assert control.score(vector(-10))[0] > control.score(vector(10))[0]
    assert frozen.model is original_model and original_model.calls == 0
    assert control.ranges == frozen.ranges


def test_exact_same_strict_validation_and_abstention_as_catboost_pipeline():
    frozen = scorer(); frozen.ranges['predicted_slack_seconds'] = (-100., 100.)
    control = slack_control(frozen)
    for invalid in [vector(101), {**vector(0), 'task_quantity': 1.5}, {**vector(0), 'extra': 1}]:
        assert control.score(invalid) == frozen.score(invalid)
        assert control.score(invalid)[0] is None


def test_same_anchor_scope_and_inference_cap_using_unchanged_V11():
    _, evaluator, ctx, plans, config = fixture()
    frozen = scorer(); control = slack_control(frozen)
    search = PartialRiskSearch(evaluator, ctx, config, 0, risk_enabled=True, scorer=control)
    search.evaluate(plans)
    search.destroy('related', plans, 1)
    coverage = search.metrics['coverage_trace'][-1]
    values = {row['task_id']: row['features']['predicted_slack_seconds'] for row in search.metrics['new_score_trace']}
    assert coverage['selected_anchor'] == min(values, key=lambda tid: (values[tid], tid))
    assert search.metrics['scorer_calls'] <= 24
    assert frozen.model.calls == 0


def test_control_is_deterministic_under_original_constraints(monkeypatch):
    import test_risk_guided_alns_v11 as fixtures
    monkeypatch.setattr(fixtures, 'scorer', lambda: slack_control(scorer()))
    assert execute(PartialRiskDispatcher, True) == execute(PartialRiskDispatcher, True)
