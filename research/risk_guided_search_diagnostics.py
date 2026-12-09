"""Passive plan-identity diagnostics for the already frozen V1 case."""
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
from research.risk_guided_alns import RiskGuidedDispatcher, RiskGuidedSearch, plan_signature
from research.run_risk_guided_alns_v1 import deterministic_risk
from simulation.alns import observation_seed
from simulation.checks import replay_digest
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import drive, make_traffic, validate_invariants

SOURCE = ROOT / 'data/late_risk/risk_guided_v1_20261207T064543Z_ada8edd2'


def identity(plans):
    return {'sha256': replay_digest(plan_signature(plans)),
            'plans': [{'shipper_id': p.shipper_id, 'return_to_depot': p.return_to_depot,
                'stops': [{'location_id': s.location_id, 'task_ids': list(s.task_ids)} for s in p.stops]} for p in plans]}


class DiagnosticSearch(RiskGuidedSearch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moves = []

    def destroy(self, name, plans, amount):
        before = identity(plans)
        result = super().destroy(name, plans, amount)
        self.moves.append({'iteration': len(self.moves) + 1, 'destroy': name,
            'before_destroy': before, 'after_destroy': identity(result[0]), 'removed': list(result[1])})
        return result

    def repair(self, name, plans):
        result = super().repair(name, plans)
        self.moves[-1].update({'repair': name, 'after_repair': identity(result)})
        return result


class DiagnosticDispatcher(RiskGuidedDispatcher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostic_history = []

    def propose(self, ctx):
        commitments = copy.deepcopy(self.evaluator._commitments)
        started = time.perf_counter()
        initial, initial_eval = FleetGreedyDispatcher.propose(self, ctx)
        self.initial_construction_seconds += time.perf_counter() - started
        started = time.perf_counter()
        seed = observation_seed(self.configuration['search_seed'], ctx)
        search = DiagnosticSearch(self.evaluator, ctx, self.configuration, seed,
                                  risk_enabled=self.risk_enabled, scorer=self.scorer)
        result = search.run(initial)
        self.search_seconds += time.perf_counter() - started
        assert result.evaluation.objective <= initial_eval.objective
        assert self.evaluator._commitments == commitments
        assert search.metrics['predict_proba_calls'] <= search.metrics['scorer_calls'] <= 24
        self.candidate_evaluations += search.shared_evaluations
        self.search_history.append({'now': ctx.observation['now'], 'seed': seed, **result.statistics})
        search.metrics.update({'search_seed': seed, 'evaluation_requests': search.requests,
            'shared_evaluations': search.shared_evaluations, 'evaluation_cache_hits': search.cache_hits,
            'rng_final_sha256': replay_digest(search.rng.getstate()), 'commitments_unchanged': True})
        self.risk_history.append(search.metrics)
        self.diagnostic_history.append({'at': ctx.observation['now'], 'observation_key': search.observation_key,
            'initial': identity(initial), 'selected': identity(result.plans), 'moves': search.moves,
            'core_trace': result.statistics['trace']})
        return result.plans, result.evaluation


def run_case(scenario, graph, config, enabled, scorer):
    routing = RoutingService.from_artifacts()
    traffic, info = make_traffic(graph, 'v2', scenario.traffic_seed)
    engine = SimulationEngine(copy.deepcopy(scenario), routing, traffic)
    planner = DiagnosticDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config,
                                   risk_enabled=enabled, scorer=scorer)
    drive(engine, planner)
    result = engine.result()
    validate_invariants(result, planner.decisions)
    operation = {'simulation': result, 'decisions': planner.decisions, 'solution_history': planner.solution_history,
        'search_history': planner.search_history, 'traffic': info, 'estimated_objective': planner.estimated_objective(),
        'counts': {'evaluations': planner.evaluator.evaluations, 'route_queries': planner.route_queries,
                   'candidate_evaluations': planner.candidate_evaluations}}
    return operation, planner.risk_history, planner.diagnostic_history


def classify(a, b, ta, tb, selected):
    if a['before_destroy']['sha256'] != b['before_destroy']['sha256']:
        return 'E'
    if a['after_repair']['sha256'] == b['after_repair']['sha256']:
        return 'A'
    if tb['candidate_score'] > ta['candidate_score']:
        return 'B'
    if tb['candidate_score'] == ta['candidate_score']:
        return 'C'
    if b['after_repair']['sha256'] != selected['sha256']:
        return 'D'
    return 'E'


def compare_diagnostics(a, b):
    rows = []
    assert len(a) == len(b)
    for observation, (left, right) in enumerate(zip(a, b)):
        assert left['observation_key'] == right['observation_key']
        assert len(left['core_trace']) == len(right['core_trace'])
        for index, (ta, tb) in enumerate(zip(left['core_trace'], right['core_trace'])):
            if ta['removed_task_ids'] == tb['removed_task_ids']:
                continue
            ma, mb = left['moves'][index], right['moves'][index]
            assert ma['removed'] == ta['removed_task_ids'] and mb['removed'] == tb['removed_task_ids']
            rows.append({'observation': observation, 'at': left['at'], 'iteration': ta['iteration'],
                'category': classify(ma, mb, ta, tb, right['selected']), 'baseline': ma, 'risk': mb,
                'baseline_trace': ta, 'risk_trace': tb,
                'both_repair_return_to_current': ma['after_repair']['sha256'] == ma['before_destroy']['sha256']
                    and mb['after_repair']['sha256'] == mb['before_destroy']['sha256'],
                'risk_candidate_equals_selected': mb['after_repair']['sha256'] == right['selected']['sha256']})
    return rows


def main():
    verification = json.loads((SOURCE / 'verification.json').read_text())
    for name, value in verification['output_sha256'].items():
        assert sha256(SOURCE / name) == value
    for name, value in verification['input_sha256'].items():
        assert sha256(ROOT / name) == value
    protected = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    base.verify_protected(protected)
    config = json.loads((SOURCE / 'configuration.json').read_text())
    scenario = scenario_from_document({'scenario': config['scenario']})
    inputs = {p.relative_to(ROOT).as_posix(): sha256(p) for p in SOURCE.glob('*.json')}
    inputs.update({p: sha256(ROOT / p) for p in ['research/risk_guided_search_diagnostics.py', 'research/risk_guided_alns.py',
        'research/run_risk_guided_alns_v1.py', 'config/alns.json', 'simulation/alns.py', 'simulation/engine.py',
        'backend/app/late_risk.py', 'data/late_risk/dashboard_model/model_bundle.joblib']})
    output = ROOT / 'data/late_risk' / ('risk_guided_v1_diagnostics_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    base.write_new(output / 'configuration.json', {'source': str(SOURCE.relative_to(ROOT)), 'input_sha256': inputs,
        'scenario': scenario.scenario_id, 'arms': ['V1_OFF_equivalent_original', 'V1_ON'],
        'reason': 'Original trace records scores/acceptance but lacks plan identities after repair. Record plans around inherited destroy/repair only; no extra evaluation or RNG.',
        'classification': {'A': 'Same repaired plans', 'B': 'Different risk repaired plans, worse objective',
            'C': 'Different plans, equal objective', 'D': 'Better risk repaired candidate, not final selected',
            'E': 'Different incoming current plans or other cause'}})
    scorer = LateRiskScorer()
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    print('Replay one V1 case, diagnostic OFF', flush=True)
    off, off_risk, off_diag = run_case(scenario, graph, config['ALNS_config'], False, scorer)
    original = json.loads((SOURCE / 'A_original.json').read_text())
    off_reference = json.loads((SOURCE / 'OFF_audit.json').read_text())
    parity_off = {k: replay_digest(off[k]) == replay_digest(original[k]) for k in original}
    assert all(parity_off.values())
    assert deterministic_risk(off_risk) == deterministic_risk(off_reference['risk_history'])
    base.write_new(output / 'OFF_diagnostics.json', off_diag)
    print('OFF parity PASS; replay diagnostic ON', flush=True)
    on, on_risk, on_diag = run_case(scenario, graph, config['ALNS_config'], True, scorer)
    reference = json.loads((SOURCE / 'B_risk_on.json').read_text())
    parity_on = {k: replay_digest(on[k]) == replay_digest(reference['operational'][k]) for k in on}
    assert all(parity_on.values())
    assert deterministic_risk(on_risk) == deterministic_risk(reference['risk_history'])
    base.write_new(output / 'ON_diagnostics.json', on_diag)
    changes = compare_diagnostics(off_diag, on_diag)
    assert len(changes) == 19
    counts = Counter(r['category'] for r in changes)
    summary = {'counts_A_E': {k: counts[k] for k in 'ABCDE'}, 'changed_removals': len(changes),
        'both_repair_return_to_current': sum(r['both_repair_return_to_current'] for r in changes),
        'accepted_in_both': sum(r['baseline_trace']['accepted'] and r['risk_trace']['accepted'] for r in changes),
        'new_best_in_risk': sum(r['risk_trace']['new_best'] for r in changes),
        'changes': changes, 'OFF_parity': parity_off, 'ON_parity': parity_on}
    base.verify_protected(protected)
    assert all(sha256(ROOT / p) == value for p, value in inputs.items())
    base.write_new(output / 'diagnosis.json', summary)
    base.write_new(output / 'verification.json', {'status': 'PASS', 'OFF_parity': parity_off, 'ON_parity': parity_on,
        'risk_metrics_rng_budget_parity': True, 'protected_manifest_passed': len(protected),
        'input_sha256': inputs, 'output_sha256': {p.name: sha256(p) for p in output.glob('*.json')}})
    print(json.dumps({'output': str(output), **{k: summary[k] for k in ['counts_A_E', 'changed_removals',
        'both_repair_return_to_current', 'accepted_in_both', 'new_best_in_risk', 'OFF_parity', 'ON_parity']}}, indent=2))


if __name__ == '__main__':
    main()
