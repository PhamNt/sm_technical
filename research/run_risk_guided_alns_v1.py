"""One preregistered scenario: original, OFF audit, ON, ON repeat. No tuning."""
import copy
import json
import time
import uuid
from collections import Counter
from datetime import datetime, timezone

import osmnx as ox

from backend.app.late_risk import LateRiskScorer
from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from research import risk_aware_alns_shadow as base
from research.late_risk_step3 import scenario_from_document
from research.risk_guided_alns import INFERENCE_CAP, RiskGuidedDispatcher
from simulation.checks import replay_digest
from simulation.engine import SimulationEngine
from simulation.run_alns import pilot_scenarios
from simulation.run_greedy import drive, make_traffic, validate_invariants
from simulation.scenarios import serialize_scenario

SCENARIO = 'pilot_n60_d15_g11001_t7301'


def run_research(scenario, graph, config, enabled, scorer):
    routing = RoutingService.from_artifacts()
    traffic, info = make_traffic(graph, 'v2', scenario.traffic_seed)
    engine = SimulationEngine(copy.deepcopy(scenario), routing, traffic)
    planner = RiskGuidedDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config,
                                  risk_enabled=enabled, scorer=scorer)
    started = time.perf_counter()
    drive(engine, planner)
    wall = time.perf_counter() - started
    simulation = engine.result()
    validate_invariants(simulation, planner.decisions)
    operational = {'simulation': simulation, 'decisions': planner.decisions, 'solution_history': planner.solution_history,
        'search_history': planner.search_history, 'traffic': info, 'estimated_objective': planner.estimated_objective(),
        'counts': {'evaluations': planner.evaluator.evaluations, 'route_queries': planner.route_queries,
                   'candidate_evaluations': planner.candidate_evaluations}}
    return operational, wall, planner.risk_history


def summary(operation, wall, risk):
    fallback, task_rejections = Counter(), Counter()
    for row in risk:
        fallback.update(row['fallback_reasons'])
        task_rejections.update(row['task_rejection_reasons'])
    names = ['related_calls', 'risk_anchor_calls', 'anchor_changed', 'task_rows_considered', 'scope_eligible_task_rows',
             'probability_available_task_rows', 'scorer_calls', 'risk_cache_hits', 'negative_cache_hits', 'predict_proba_calls']
    totals = {name: sum(row[name] for row in risk) for name in names}
    kpi = operation['simulation']['kpi']
    return {'actual_U_L_T': kpi['objective_lex_U_L_T'], 'actual_late_tasks': kpi['late_completed_tasks'],
        'decision_count': len(operation['decisions']), 'wall_seconds': wall, 'observations': len(operation['search_history']),
        'search_evaluation_requests': sum(s['evaluation_requests'] for s in operation['search_history']),
        'search_shared_evaluations': sum(s['shared_evaluations'] for s in operation['search_history']),
        'max_requests_per_observation': max((s['evaluation_requests'] for s in operation['search_history']), default=0),
        'total_solution_evaluations': operation['counts']['evaluations'], **totals,
        'max_scorer_calls_per_observation': max((r['scorer_calls'] for r in risk), default=0),
        'max_predict_proba_calls_per_observation': max((r['predict_proba_calls'] for r in risk), default=0),
        'unique_tasks_with_probability': len({t['task_id'] for r in risk for t in r['new_score_trace'] if t['probability'] is not None}),
        'scorer_latency_ms': base.quantiles([t for r in risk for t in r['scorer_ms']]),
        'native_predict_latency_ms': base.quantiles([t for r in risk for t in r['predict_proba_ms']]),
        'fallback_reasons': dict(fallback), 'task_rejection_reasons': dict(task_rejections)}


def deterministic_risk(history):
    return [{k: v for k, v in row.items() if k not in ('scorer_ms', 'predict_proba_ms')} for row in history]


def main():
    manifest = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    base.verify_protected(manifest)
    paths = ['research/risk_guided_alns.py', 'research/run_risk_guided_alns_v1.py', 'research/risk_aware_alns_shadow.py', 'tests/test_risk_guided_alns.py',
        'backend/app/late_risk.py', 'config/alns.json', 'config/simulation.json', 'simulation/alns.py',
        'simulation/solution.py', 'simulation/engine.py', 'data/late_risk/dashboard_model/model_bundle.joblib',
        'data/late_risk/dashboard_model/feature_schema.json', 'data/scenarios/logistics_scenarios.json']
    inputs = {name: sha256(ROOT / name) for name in paths}
    config = json.loads((ROOT / 'config/alns.json').read_text())
    scenario = next(s for s in pilot_scenarios(config) if s.scenario_id == SCENARIO)
    output = ROOT / 'data/late_risk' / ('risk_guided_v1_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    base.write_new(output / 'configuration.json', {'scenario': serialize_scenario(scenario), 'ALNS_config': config,
        'run_order': ['A_original', 'OFF_audit', 'B_risk_on', 'B_repeat'], 'input_sha256': inputs,
        'selection': 'One existing n60 deadline15 scenario fixed by workload/deadline; no winner selection or tuning.',
        'risk_policy': 'Only related anchor changes; require all planned tasks in due-now idle/empty/depot pre-deadline scope and all probabilities supported; otherwise delegate original related.',
        'inference_cap_per_observation': INFERENCE_CAP, 'cap_unit': 'scorer.score calls including validation/abstention; actual predict_proba calls counted independently and also <=24.',
        'cache_policy': 'Per-search observation + model version + full plan signature + task + exact 7 features. Changed context/version delegates original.',
        'RNG': 'OFF delegates all destroy calls unchanged. ON consumes the original anchor draw exactly once; later state/acceptance paths can change RNG trajectory.',
        'budget': 'Unchanged search configuration and evaluation request cap including cache hits. Actual used budget may differ due to unchanged stopping rules.',
        'latency': 'scorer latency includes validation/DataFrame/inference; native predictor timed separately; warm model load outside measured drive.',
        'comparison_scope': 'Full original Engine to horizon with normal dispatcher; paired fixed scenario/seeds/config; one case is not a general benefit estimate.'})
    started = time.perf_counter()
    scorer = LateRiskScorer()
    model_load_ms = (time.perf_counter() - started) * 1000
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    print('RUN A original ALNS', flush=True)
    original, a_wall = base.run_case(scenario, graph, config)
    base.write_new(output / 'A_original.json', original)
    print('RUN risk-OFF audit', flush=True)
    off, off_wall, off_risk = run_research(scenario, graph, config, False, scorer)
    parity = {k: replay_digest(original[k]) == replay_digest(off[k]) for k in original}
    assert all(parity.values()), f'OFF differs: {parity}'
    base.write_new(output / 'OFF_audit.json', {'operational': off, 'risk_history': off_risk})
    print('OFF parity PASS; RUN B risk ON', flush=True)
    on, b_wall, risk = run_research(scenario, graph, config, True, scorer)
    base.write_new(output / 'B_risk_on.json', {'operational': on, 'risk_history': risk})
    print('RUN B repeated determinism check', flush=True)
    repeat, repeat_wall, repeat_risk = run_research(scenario, graph, config, True, scorer)
    deterministic = {k: replay_digest(on[k]) == replay_digest(repeat[k]) for k in on}
    deterministic['risk_metrics_except_latency'] = replay_digest(deterministic_risk(risk)) == replay_digest(deterministic_risk(repeat_risk))
    assert all(deterministic.values()), f'ON is not deterministic: {deterministic}'
    base.write_new(output / 'B_repeat.json', {'operational': repeat, 'risk_history': repeat_risk})
    a_summary, b_summary = summary(original, a_wall, []), summary(on, b_wall, risk)
    first_difference = next((i for i, (a, b) in enumerate(zip(original['decisions'], on['decisions'])) if a != b), None)
    decisions_changed = replay_digest(original['decisions']) != replay_digest(on['decisions'])
    def rng_path(history):
        return [(r['search_seed'], r['destroy_rng_trace'], r['rng_final_sha256']) for r in history]
    result = {'A_original': a_summary, 'B_risk_on': b_summary, 'OFF_parity': parity, 'ON_determinism': deterministic,
        'dispatch_decisions_changed': decisions_changed, 'first_different_decision_index': first_difference,
        'RNG_trajectory_changed_vs_OFF': replay_digest(rng_path(risk)) != replay_digest(rng_path(off_risk)),
        'observation_trajectory_changed_vs_OFF': [r['observation_key'] for r in risk] != [r['observation_key'] for r in off_risk],
        'OFF_wall_seconds': off_wall, 'B_repeat_wall_seconds': repeat_wall, 'model_load_ms': model_load_ms,
        'model_version': scorer.version, 'limits': 'One scenario/seed pair; no statistical or broad deployment benefit claim. Coverage task rows repeat across related calls.'}
    base.verify_protected(manifest)
    assert all(sha256(ROOT / p) == h for p, h in inputs.items())
    assert b_summary['max_scorer_calls_per_observation'] <= INFERENCE_CAP
    assert b_summary['max_predict_proba_calls_per_observation'] <= INFERENCE_CAP
    base.write_new(output / 'summary.json', result)
    base.write_new(output / 'verification.json', {'status': 'PASS', 'OFF_parity': parity, 'ON_determinism': deterministic,
        'protected_manifest_passed': len(manifest), 'input_sha256': inputs,
        'objective_acceptance_rewards_repair_inherited': True, 'committed_trip_invariants_passed': True,
        'output_sha256': {p.name: sha256(p) for p in output.glob('*.json')}})
    print(json.dumps({'output': str(output), **result}, indent=2))


if __name__ == '__main__':
    main()
