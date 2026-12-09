import copy

import pytest

from research import risk_aware_alns_counterfactual as study
from research.risk_aware_alns_shadow import features_for
from backend.app.late_risk import FEATURES


def test_frozen_disagreements_have_exact_source_plan_identity_and_scope():
    _, state, candidates, pairs, _ = study.load_frozen()
    assert state['index'] == 7
    assert {(p['a'], p['b']) for p in pairs} == {
        ('0c5951f2e151c3e5', '21ac0dd2069129a1'),
        ('d7deb54b0a83f142', '21ac0dd2069129a1'),
    }
    assert {tuple(c['task_set']) for c in candidates.values()} == {('task_004', 'task_022', 'task_048')}
    assert {r['shipper_id'] for c in candidates.values() for r in c['task_rows']} == {'shipper_1'}
    assert all(set(r['features']) == set(FEATURES) for c in candidates.values() for r in c['task_rows'])


def test_changed_forecast_is_rejected_before_execution():
    _, _, candidates, _, _ = study.load_frozen()
    candidate = copy.deepcopy(next(iter(candidates.values())))
    class InvalidEvaluation:
        objective = tuple([candidate['objective_U_L_T'][0] + 1, *candidate['objective_U_L_T'][1:]])
    with pytest.raises(AssertionError, match='forecast objective differs'):
        study.validate_candidate(None, InvalidEvaluation(), candidate)


def test_missing_evaluation_cannot_be_executed_as_an_outcome():
    _, _, candidates, _, _ = study.load_frozen()
    with pytest.raises(AssertionError):
        study.validate_candidate(None, None, next(iter(candidates.values())))
