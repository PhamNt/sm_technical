"""Two frozen Pilot-2 disagreement pairs; original Engine exact forks only."""
import copy
import itertools
import json
import math
import time
import uuid
from datetime import datetime, timezone

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from research import late_risk_step3 as forks
from research import risk_aware_alns_shadow as base
from simulation.alns import ALNSOnlineDispatcher
from simulation.domain import StopPlan, TripPlan, utc_time
from simulation.engine import SimulationEngine
from simulation.run_greedy import drive, make_traffic, validate_invariants

SOURCE = ROOT / 'data/late_risk/shadow_pilot2_20261207T054718Z_ed1ba7e3'


def load_frozen(source=SOURCE):
    verification = json.loads((source / 'verification.json').read_text())
    for name, expected in verification['output_sha256'].items():
        assert sha256(source / name) == expected, f'Source output changed: {name}'
    config = json.loads((source / 'configuration.json').read_text())
    for name, expected in config['input_sha256'].items():
        assert sha256(ROOT / name) == expected, f'Source input changed: {name}'
    tests = json.loads((source / 'test_results.json').read_text())
    pairs = [p for p in tests['independently_recomputed_pairs'] if p['strict_reversal']]
    assert len(pairs) == 2 and {p['state'] for p in pairs} == {7}
    state = next(s for s in json.loads((source / 'candidates.json').read_text()) if s['index'] == 7)
    ids = {p[k] for p in pairs for k in ['a', 'b']}
    candidates = {c['candidate_id']: c for c in state['candidates'] if c['candidate_id'] in ids}
    assert len(candidates) == 3
    task_sets = {tuple(c['task_set']) for c in candidates.values()}
    assert len(task_sets) == 1
    for candidate in candidates.values():
        plans = plans_from(candidate)
        key = tuple((p.shipper_id, p.return_to_depot, tuple((s.location_id, tuple(s.task_ids)) for s in p.stops)) for p in plans)
        assert base.replay_digest(key)[:16] == candidate['candidate_id']
        assert candidate['risk_sum'] is not None
        assert all(r['eligible_scope'] and r['probability'] is not None for r in candidate['task_rows'])
    for pair in pairs:
        a, b = (candidates[pair[k]] for k in ['a', 'b'])
        assert tuple(a['objective_U_L_T']) < tuple(b['objective_U_L_T'])
        assert a['risk_sum'] > b['risk_sum']
    scenario_doc = next(s for s in config['scenario_documents'] if s['scenario_id'] == state['scenario_id'])
    return config, state, candidates, pairs, scenario_doc


def plans_from(candidate):
    return tuple(TripPlan(p['shipper_id'], tuple(StopPlan(s['location_id'], tuple(s['task_ids'])) for s in p['stops'])) for p in candidate['plans'])


class CaptureDispatcher(ALNSOnlineDispatcher):
    def __init__(self, *args, engine, target, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine, self.target, self.capture = engine, target, None

    def propose(self, ctx):
        result = super().propose(ctx)
        if ctx.now == utc_time(self.target['at']):
            assert self.capture is None, 'Ambiguous same-timestamp capture'
            pending = sorted(t for t, task in ctx.tasks.items() if task['status'] == 'PENDING' and not task['assigned_trip'])
            assert len(pending) == self.target['pending_count']
            child, evaluator = forks.fork_exact(self.engine, self.evaluator)
            self.capture = {'engine': child, 'evaluator': evaluator, 'pending': pending,
                'prior_decisions': copy.deepcopy(self.decisions), 'observation_sha256': forks.digest(ctx.observation),
                'hidden_sha256': forks.hidden_digest(child), 'commitments_sha256': forks.digest(evaluator._commitments)}
        return result


def reproduce(scenario, graph, config, target, reference):
    routing = RoutingService.from_artifacts()
    traffic, info = make_traffic(graph, 'v2', scenario.traffic_seed)
    engine = SimulationEngine(copy.deepcopy(scenario), routing, traffic)
    planner = CaptureDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config, engine=engine, target=target)
    drive(engine, planner)
    result = engine.result()
    validate_invariants(result, planner.decisions)
    operational = {'simulation': result, 'decisions': planner.decisions, 'solution_history': planner.solution_history,
        'search_history': planner.search_history, 'traffic': info, 'estimated_objective': planner.estimated_objective(),
        'counts': {'evaluations': planner.evaluator.evaluations, 'route_queries': planner.route_queries,
                   'candidate_evaluations': planner.candidate_evaluations}}
    parity = {name: forks.digest(value) == forks.digest(reference[name]) for name, value in operational.items()}
    assert all(parity.values()), f'Original replay mismatch: {parity}'
    capture = planner.capture
    assert capture is not None, 'Precommit state not found'
    assert forks.hidden_digest(capture['engine']) == capture['hidden_sha256'], 'Parent replay changed the fork'
    return capture, parity


def validate_candidate(ctx, result, candidate):
    assert result is not None
    assert list(result.objective) == candidate['objective_U_L_T'], 'Original forecast objective differs'
    expected = {r['task_id']: r for r in candidate['task_rows']}
    actual = {}
    for scheduled in result.schedules:
        ship = ctx.shippers[scheduled.plan.shipper_id]
        assert scheduled.start == ctx.now and ship['state'] == 'IDLE'
        assert ship['current_load'] == 0 and ship['current_location'] == 'depot' and ship['active_trip'] is None
        for position, stop in enumerate(scheduled.plan.stops, 1):
            for tid in stop.task_ids:
                actual[tid] = base.features_for(ctx, scheduled, position, tid)
                assert actual[tid] == expected[tid]['features'], f'Original seven features differ: {tid}'
                assert scheduled.plan.shipper_id == expected[tid]['shipper_id']
    assert sorted(actual) == candidate['task_set']


def execute_candidate(capture, candidate):
    parent, parent_eval = capture['engine'], capture['evaluator']
    before = forks.hidden_digest(parent)
    engine, evaluator = forks.fork_exact(parent, parent_eval)
    assert forks.hidden_digest(engine) == capture['hidden_sha256']
    ctx = evaluator.context()
    assert forks.digest(ctx.observation) == capture['observation_sha256'], 'Observed state differs'
    evaluated = evaluator.evaluate(ctx, plans_from(candidate))
    validate_candidate(ctx, evaluated, candidate)
    previous_commitments = copy.deepcopy(evaluator._commitments)
    previous_stops = {tid: [(s.location_id, tuple(s.task_ids)) for s in trip.stops] for tid, trip in engine._trips.items()}
    decisions = copy.deepcopy(capture['prior_decisions'])
    new_trips = []
    for scheduled in evaluated.schedules:
        tid = evaluator.submit(ctx, scheduled)
        new_trips.append(tid)
        decisions.append({'now': ctx.now.isoformat(), 'trip_id': tid, 'shipper_id': scheduled.plan.shipper_id,
            'task_ids': [t for stop in scheduled.plan.stops for t in stop.task_ids],
            'visible_pending_task_ids': capture['pending'], 'quantity': scheduled.quantity,
            'predicted_unloaded_at': scheduled.unloaded.isoformat()})
    # Same continuation for every branch: existing commitments + this candidate;
    # no new optimization, no subsequent dispatch, unchanged Engine until horizon.
    engine.advance(engine._scenario.horizon)
    simulation = engine.result()
    validate_invariants(simulation, decisions)
    assert all(evaluator._commitments[k] == v for k, v in previous_commitments.items())
    assert all([(s.location_id, tuple(s.task_ids)) for s in engine._trips[k].stops] == stops for k, stops in previous_stops.items())
    tasks = {t['task_id']: t for t in simulation['state']['tasks']}
    outcomes = []
    for tid in candidate['task_set']:
        task = tasks[tid]
        actual = utc_time(task['pickup_completed_at']) if task['pickup_completed_at'] else None
        deadline = utc_time(task['deadline'])
        outcomes.append({'task_id': tid, 'pickup_completed_at': actual.isoformat() if actual else None,
            'completed': actual is not None, 'late': actual > deadline if actual else None,
            'lateness_seconds': max(0., (actual-deadline).total_seconds()) if actual else None})
    # Report partial/unserved honestly; no fabricated completion.
    target_travel = math.fsum(engine._trips[tid].actual_travel_seconds for tid in new_trips)
    target_finished = all(engine._trips[tid].status == 'COMPLETED' for tid in new_trips)
    ledger = {'candidate_id': candidate['candidate_id'], 'CatBoost_expected_late_count': candidate['risk_sum'],
        'ALNS_forecast_U_L_T': candidate['objective_U_L_T'], 'candidate_task_outcomes': outcomes,
        'candidate_actual_U_L_T': [sum(not r['completed'] for r in outcomes),
            math.fsum(r['lateness_seconds'] or 0 for r in outcomes), target_travel] if target_finished else None,
        'candidate_trips_completed': target_finished, 'candidate_actual_late_tasks': sum(r['late'] is True for r in outcomes),
        'engine_actual_U_L_T_common_continuation': simulation['kpi']['objective_lex_U_L_T'],
        'engine_actual_late_tasks': simulation['kpi']['late_completed_tasks'],
        'traffic_realization_id': engine._traffic.realization_id,
        'precommit_hidden_sha256': capture['hidden_sha256'], 'observation_sha256': capture['observation_sha256'],
        'simulation_sha256': forks.digest(simulation), 'existing_commitments_unchanged': True, 'parent_unchanged': True}
    assert forks.hidden_digest(parent) == before
    assert forks.digest(parent_eval._commitments) == capture['commitments_sha256']
    return ledger, simulation


def main():
    config, state, candidates, pairs, scenario_doc = load_frozen()
    protected = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    base.verify_protected(protected)
    paths = [*(str(p.relative_to(ROOT)).replace('\\', '/') for p in SOURCE.glob('*.json')),
             'research/risk_aware_alns_counterfactual.py', 'research/late_risk_step3.py',
             'research/risk_aware_alns_shadow.py', 'simulation/engine.py', 'simulation/alns.py',
             'simulation/solution.py', 'config/alns.json', 'data/late_risk/dashboard_model/model_bundle.joblib']
    frozen = {p: sha256(ROOT / p) for p in paths}
    output = ROOT / 'data/late_risk' / ('counterfactual_feasibility_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    base.write_new(output / 'configuration.json', {'source': str(SOURCE.relative_to(ROOT)), 'state': {k: v for k, v in state.items() if k != 'candidates'},
        'frozen_pairs': pairs, 'frozen_candidate_ids': sorted(candidates), 'input_sha256': frozen,
        'scenario': scenario_doc, 'ALNS_configuration': config['ALNS_configuration'],
        'max_pairs': 2, 'branch_execution_order': [[p['a'], p['b']] for p in pairs],
        'continuation': 'No new dispatch; run existing commitments and the tested due-now candidate until unchanged scenario horizon.',
        'metric_scope': 'CatBoost=sum of three task probabilities. ALNS=original whole-solution forecast. Actual=separate candidate-trip metrics and whole-Engine common-continuation metrics; no full-day policy benefit claim.',
        'no_outcome_selection_refit_or_model_inference': True})
    try:
        scenario = forks.scenario_from_document({'scenario': scenario_doc})
        reference = json.loads((SOURCE / (state['scenario_id'] + '_baseline.json')).read_text())
        graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
        print('REPLAY original ALNS; capture exact precommit state', flush=True)
        capture, parity = reproduce(scenario, graph, config['ALNS_configuration'], state, reference)
        base.write_new(output / 'replay_audit.json', {'parity': parity, 'precommit_hidden_sha256': capture['hidden_sha256'],
            'observation_sha256': capture['observation_sha256'], 'commitments_sha256': capture['commitments_sha256'],
            'pending_task_ids': capture['pending'], 'at': capture['engine'].now.isoformat(),
            'prior_decisions': len(capture['prior_decisions']), 'traffic_realization_id': capture['engine']._traffic.realization_id})
        print('REPLAY PASS; execute two frozen pairs on independent exact forks', flush=True)
        results, summaries = [], []
        for index, pair in enumerate(pairs):
            local = {}
            for candidate_id in [pair['a'], pair['b']]:
                ledger, simulation = execute_candidate(capture, candidates[candidate_id])
                base.write_new(output / f'pair{index}_{candidate_id}_simulation.json', simulation)
                results.append(ledger)
                local[candidate_id] = ledger
            a, b = local[pair['a']], local[pair['b']]
            summaries.append({'pair_index': index, 'ALNS_preferred': pair['a'], 'CatBoost_preferred': pair['b'],
                'outcomes': local, 'scope': 'Two correlated pairs share one state and the same CatBoost-preferred candidate; not independent replicates.'})
        repeated = [r for r in results if r['candidate_id'] == pairs[0]['b']]
        assert len(repeated) == 2 and repeated[0] == repeated[1], 'Repeated common candidate not identical'
        base.verify_protected(protected)
        assert all(sha256(ROOT / p) == h for p, h in frozen.items())
        base.write_new(output / 'comparisons.json', {'pairs': summaries,
            'repeated_candidate_exact': True, 'same_snapshot_tasks_shipper_and_absolute_time_traffic_field': True,
            'limits': 'Feasibility only: one state, three candidates, two correlated pairs, no new-dispatch continuation. Neither calibration nor reranking policy improvement demonstrated.'})
        base.write_new(output / 'verification.json', {'status': 'PASS', 'replay_parity': parity, 'pairs': 2,
            'candidate_executions': len(results), 'unique_candidates': len(candidates), 'repeated_candidate_exact': True,
            'all_original_features_and_forecast_objectives_exact': True, 'parent_and_prior_commitments_unchanged': True,
            'protected_manifest_passed': len(protected), 'input_sha256': frozen,
            'output_sha256': {p.name: sha256(p) for p in output.glob('*.json')}})
        print(json.dumps({'output': str(output), 'status': 'PASS', 'pairs': summaries}, indent=2))
    except Exception as error:
        base.write_new(output / 'verification.json', {'status': 'BLOCKED', 'reason': str(error),
            'no_alternative_simulator_or_relaxed_checks': True,
            'completed_simulation_files': [p.name for p in output.glob('*_simulation.json')]})
        raise


if __name__ == '__main__':
    main()
