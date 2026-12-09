import json

import pytest

from ml.preprocess import ROOT
from research.risk_guided_alns import RiskGuidedDispatcher
from research.risk_guided_search_diagnostics import DiagnosticDispatcher, classify
from simulation.engine import SimulationEngine
from simulation.run_greedy import drive
from test_risk_guided_alns import scorer
from test_sandbox import GeometryRouter, World, tiny_scenario


def execute(cls, enabled):
    router = GeometryRouter(); scenario = tiny_scenario()
    engine = SimulationEngine(scenario, router, World(router))
    config = json.loads((ROOT / 'config/alns.json').read_text())
    planner = cls(engine.planner(), engine.depot.location_id, scenario.service, config,
                  risk_enabled=enabled, scorer=scorer())
    drive(engine, planner)
    return (engine.result(), planner.decisions, planner.solution_history,
            planner.search_history, planner.evaluator.evaluations), planner


@pytest.mark.parametrize('enabled', [False, True])
def test_passive_plan_hooks_preserve_v1_operational_trace_and_evaluation_budget(enabled):
    original, _ = execute(RiskGuidedDispatcher, enabled)
    observed, planner = execute(DiagnosticDispatcher, enabled)
    assert original == observed
    assert planner.diagnostic_history
    for state in planner.diagnostic_history:
        for i, trace in enumerate(state['core_trace']):
            assert state['moves'][i]['removed'] == trace['removed_task_ids']
            assert 'after_repair' in state['moves'][i]


@pytest.mark.parametrize('after_a,after_b,score_b,selected,category', [
    ('same', 'same', [0, 2, 10], 'same', 'A'),
    ('first', 'second', [0, 3, 10], 'first', 'B'),
    ('first', 'second', [0, 2, 10], 'first', 'C'),
    ('first', 'second', [0, 1, 10], 'other', 'D'),
    ('first', 'second', [0, 1, 10], 'second', 'E'),
])
def test_diagnosis_uses_plan_identity_instead_of_equating_equal_objectives(after_a, after_b, score_b, selected, category):
    a = {'before_destroy': {'sha256': 'current'}, 'after_repair': {'sha256': after_a}}
    b = {'before_destroy': {'sha256': 'current'}, 'after_repair': {'sha256': after_b}}
    assert classify(a, b, {'candidate_score': [0, 2, 10]}, {'candidate_score': score_b}, {'sha256': selected}) == category


def test_different_incoming_solutions_are_reported_as_other_cause():
    a = {'before_destroy': {'sha256': 'first'}}
    b = {'before_destroy': {'sha256': 'second'}}
    assert classify(a, b, {}, {}, {}) == 'E'
