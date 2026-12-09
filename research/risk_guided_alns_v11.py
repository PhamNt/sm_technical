"""V1.1: choose related anchor among supported tasks; all other rules inherited."""
import copy
import json
import math
import time
import uuid
from collections import Counter
from datetime import datetime, timezone

import osmnx as ox

from backend.app.late_risk import FEATURES, LateRiskScorer
from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from research import risk_aware_alns_shadow as base
from research.late_risk_step3 import scenario_from_document
from research.risk_guided_alns import observation_signature, plan_signature
from research.risk_guided_search_diagnostics import DiagnosticDispatcher, DiagnosticSearch, identity
from research.run_risk_guided_alns_v1 import deterministic_risk, summary
from simulation.alns import observation_seed
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.engine import SimulationEngine
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import drive, make_traffic, validate_invariants

SOURCE = ROOT / 'data/late_risk/risk_guided_v1_20261207T064543Z_ada8edd2'


class PartialRiskSearch(DiagnosticSearch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics.update({'partial_coverage_calls': 0, 'partial_scope_calls': 0, 'coverage_trace': []})
        self.last_coverage = None

    def _risk_anchor(self, plans, ids):
        self.last_coverage = None
        if self.scorer is None:
            return None, 'scorer_unavailable'
        if observation_signature(self.ctx) != self.observation_key:
            return None, 'observation_changed'
        if self.scorer.version != self.version:
            return None, 'model_version_changed'
        signature = plan_signature(plans)
        evaluated = self.cache.get(signature)
        if evaluated is None:
            return None, 'missing_cached_evaluator_schedule'
        self.metrics['task_rows_considered'] += len(ids)
        features, rejections = {}, Counter()
        for trip in evaluated.schedules:
            ship = self.ctx.shippers[trip.plan.shipper_id]
            scoped = (trip.start == self.ctx.now and ship['state'] == 'IDLE' and ship['current_load'] == 0
                      and ship['active_trip'] is None and ship['current_location'] == self.evaluator.depot_id)
            for position, stop in enumerate(trip.plan.stops, 1):
                for tid in stop.task_ids:
                    if tid not in ids:
                        continue
                    if not scoped:
                        rejections['not_due_now_idle_empty_at_depot'] += 1
                        continue
                    try:
                        if utc_time(self.ctx.tasks[tid]['deadline']) <= self.ctx.now:
                            rejections['deadline_reached'] += 1
                            continue
                        features[tid] = base.features_for(self.ctx, trip, position, tid)
                    except (AssertionError, KeyError, ValueError, TypeError, OverflowError):
                        rejections['missing_or_invalid_features'] += 1
        self.metrics['scope_eligible_task_rows'] += len(features)
        self.metrics['task_rejection_reasons'].update(rejections)
        scores, score_rejections = {}, Counter()
        for tid in sorted(features):
            values = features[tid]
            key = (self.observation_key, self.version, signature, tid, tuple(values[k] for k in FEATURES))
            if key in self.risk_cache:
                self.metrics['risk_cache_hits'] += 1
                probability, reason = self.risk_cache[key]
                self.metrics['negative_cache_hits'] += probability is None
            else:
                if self.metrics['scorer_calls'] >= self.inference_cap:
                    score_rejections['inference_budget'] += 1
                    continue
                self.metrics['scorer_calls'] += 1
                started = time.perf_counter()
                try:
                    probability, reason = self.scorer.score(values)
                    if probability is not None and (not math.isfinite(probability) or not 0 <= probability <= 1):
                        probability, reason = None, 'invalid_model_probability'
                except Exception as error:
                    probability, reason = None, 'scorer_error:' + type(error).__name__
                self.metrics['scorer_ms'].append((time.perf_counter() - started) * 1000)
                self.risk_cache[key] = (probability, reason)
                self.metrics['new_score_trace'].append({'task_id': tid, 'plan_sha256': replay_digest(signature),
                    'features': dict(values), 'probability': probability, 'reason': reason})
            if probability is None:
                score_rejections[reason or 'unsupported_model_result'] += 1
            else:
                scores[tid] = probability
                self.metrics['probability_available_task_rows'] += 1
        self.metrics['task_rejection_reasons'].update(score_rejections)
        anchor = min(scores, key=lambda tid: (-scores[tid], tid)) if scores else None
        self.last_coverage = {'plan_sha256': replay_digest(signature), 'total_tasks': len(ids),
            'scoped_task_ids': sorted(features), 'valid_scores': dict(sorted(scores.items())),
            'scope_rejections': dict(rejections), 'score_rejections': dict(score_rejections), 'selected_anchor': anchor}
        self.metrics['coverage_trace'].append(self.last_coverage)
        return (anchor, None) if anchor is not None else (None, 'no_valid_scores')

    def destroy(self, name, plans, amount):
        previous = self.metrics['risk_anchor_calls']
        result = super().destroy(name, plans, amount)
        if self.metrics['risk_anchor_calls'] > previous:
            coverage = self.last_coverage
            partial = len(coverage['valid_scores']) < coverage['total_tasks']
            self.metrics['partial_coverage_calls'] += partial
            self.metrics['partial_scope_calls'] += len(coverage['scoped_task_ids']) < coverage['total_tasks']
            self.metrics['anchor_trace'][-1].update({'valid_score_task_count': len(coverage['valid_scores']),
                'scoped_task_count': len(coverage['scoped_task_ids']), 'partial_coverage': partial})
        return result


class PartialRiskDispatcher(DiagnosticDispatcher):
    def propose(self, ctx):
        commitments = copy.deepcopy(self.evaluator._commitments)
        started = time.perf_counter()
        initial, initial_eval = FleetGreedyDispatcher.propose(self, ctx)
        self.initial_construction_seconds += time.perf_counter() - started
        started = time.perf_counter()
        seed = observation_seed(self.configuration['search_seed'], ctx)
        search = PartialRiskSearch(self.evaluator, ctx, self.configuration, seed,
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
    router = RoutingService.from_artifacts()
    traffic, info = make_traffic(graph, 'v2', scenario.traffic_seed)
    engine = SimulationEngine(copy.deepcopy(scenario), router, traffic)
    planner = PartialRiskDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config,
                                    risk_enabled=enabled, scorer=scorer)
    started = time.perf_counter()
    drive(engine, planner)
    wall = time.perf_counter() - started
    result = engine.result()
    validate_invariants(result, planner.decisions)
    operation = {'simulation': result, 'decisions': planner.decisions, 'solution_history': planner.solution_history,
        'search_history': planner.search_history, 'traffic': info, 'estimated_objective': planner.estimated_objective(),
        'counts': {'evaluations': planner.evaluator.evaluations, 'route_queries': planner.route_queries,
                   'candidate_evaluations': planner.candidate_evaluations}}
    return operation, planner.risk_history, planner.diagnostic_history, wall


def semantic(plan):
    groups = {}
    for p in plan['plans']:
        groups.setdefault(p['shipper_id'], []).append(tuple((s['location_id'], tuple(sorted(s['task_ids']))) for s in p['stops']))
    return tuple((sid, tuple(trips)) for sid, trips in sorted(groups.items()))


def diagnose(off_diag, on_diag, risk):
    # Match only identical decision-time observations; never zip diverged states.
    off_by_key = {s['observation_key']: s for s in off_diag}
    result = {'anchor_events': [], 'matched_observations': 0, 'unmatched_ON_observations': 0,
              'selected_solution_changes_on_matched_observations': 0}
    for state, metrics in zip(on_diag, risk):
        paired = off_by_key.get(state['observation_key'])
        result['matched_observations' if paired else 'unmatched_ON_observations'] += 1
        if paired:
            result['selected_solution_changes_on_matched_observations'] += state['selected']['sha256'] != paired['selected']['sha256']
        calls = [m for m in state['moves'] if m['destroy'] == 'related']
        coverages = metrics['coverage_trace']
        # In normal frozen runs every nonempty related call reaches coverage collection.
        assert len(calls) == len(coverages)
        successes = iter(metrics['anchor_trace'])
        for move, cv in zip(calls, coverages):
            if cv['selected_anchor'] is None:
                continue
            anchor = next(successes)
            assert anchor['plan_sha256'] == move['before_destroy']['sha256'] == cv['plan_sha256']
            assert anchor['risk_anchor'] == cv['selected_anchor']
            if anchor['original_rng_anchor'] == anchor['risk_anchor']:
                continue
            i = move['iteration'] - 1
            trace = state['core_trace'][i]
            paired_move = paired['moves'][i] if paired and i < len(paired['core_trace']) else None
            current = move['before_destroy']; after = move['after_repair']
            result['anchor_events'].append({'at': state['at'], 'iteration': move['iteration'], 'anchor': anchor,
                'coverage': cv, 'before_destroy': current, 'ON_removed': move['removed'], 'after_repair': after,
                'objective': trace['candidate_score'], 'previous_current_objective': trace['previous_current_score'],
                'accepted': trace['accepted'], 'new_best': trace['new_best'],
                'restored_ordered_incumbent': current['sha256'] == after['sha256'],
                'semantic_route_or_assignment_changed': semantic(current) != semantic(after),
                'selected_final': state['selected'], 'same_current_and_iteration_OFF': bool(paired_move
                    and paired_move['before_destroy']['sha256'] == current['sha256']
                    and paired_move['destroy'] == move['destroy'] and paired_move['repair'] == move['repair']),
                'OFF_removed': paired_move['removed'] if paired_move else None,
                'OFF_after_repair': paired_move['after_repair'] if paired_move else None})
    rows = result['anchor_events']
    result.update({'changed_anchor_events': len(rows), 'restored_incumbent_events': sum(r['restored_ordered_incumbent'] for r in rows),
        'semantic_new_solution_events': sum(r['semantic_route_or_assignment_changed'] for r in rows),
        'accepted_new_solution_events': sum(r['semantic_route_or_assignment_changed'] and r['accepted'] for r in rows),
        'new_best_events': sum(r['new_best'] for r in rows)})
    return result


def main():
    source_v = json.loads((SOURCE / 'verification.json').read_text())
    for name, h in source_v['input_sha256'].items(): assert sha256(ROOT / name) == h
    for name, h in source_v['output_sha256'].items(): assert sha256(SOURCE / name) == h
    protected = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    base.verify_protected(protected)
    config = json.loads((SOURCE / 'configuration.json').read_text())
    scenario = scenario_from_document({'scenario': config['scenario']})
    inputs = {p.relative_to(ROOT).as_posix(): sha256(p) for p in SOURCE.glob('*.json')}
    inputs.update({p: sha256(ROOT / p) for p in ['research/risk_guided_alns_v11.py', 'research/risk_guided_alns.py',
        'research/risk_guided_search_diagnostics.py', 'research/risk_aware_alns_shadow.py', 'backend/app/late_risk.py',
        'config/alns.json', 'simulation/alns.py', 'simulation/engine.py', 'data/late_risk/dashboard_model/model_bundle.joblib']})
    out = ROOT / 'data/late_risk' / ('risk_guided_v11_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    out.mkdir(exist_ok=False)
    base.write_new(out / 'configuration.json', {'scenario': config['scenario'], 'ALNS_config': config['ALNS_config'],
        'input_sha256': inputs, 'arms': ['OFF', 'ON', 'ON_repeat'], 'model_policy': 'Same strict scope and TRAIN ranges; only anchor selection permits supported subset.',
        'partial_definition': 'Valid-score count is less than total planned tasks; unknown tasks never receive an artificial zero.',
        'cap': '24 scorer calls/observation; valid cached scores may be used after cap, unscored tasks are skipped.',
        'no_policy_or_parameter_tuning': True, 'diagnostics': 'Plans, removals, repair, acceptance, best, and same-observation OFF comparisons recorded.'})
    model = LateRiskScorer(); graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    print('V1.1 OFF paired replay', flush=True)
    off, off_risk, off_diag, off_wall = run_case(scenario, graph, config['ALNS_config'], False, model)
    original = json.loads((SOURCE / 'A_original.json').read_text())
    parity = {k: replay_digest(off[k]) == replay_digest(original[k]) for k in original}; assert all(parity.values())
    base.write_new(out / 'OFF.json', {'operational': off, 'risk_history': off_risk, 'diagnostics': off_diag})
    print('OFF parity PASS; V1.1 ON', flush=True)
    on, risk, diag, wall = run_case(scenario, graph, config['ALNS_config'], True, model)
    base.write_new(out / 'ON.json', {'operational': on, 'risk_history': risk, 'diagnostics': diag})
    print('V1.1 ON repeated', flush=True)
    repeat, repeated_risk, repeated_diag, repeated_wall = run_case(scenario, graph, config['ALNS_config'], True, model)
    deterministic = {k: replay_digest(on[k]) == replay_digest(repeat[k]) for k in on}
    deterministic['risk_except_latency'] = deterministic_risk(risk) == deterministic_risk(repeated_risk)
    deterministic['diagnostics'] = diag == repeated_diag
    assert all(deterministic.values())
    base.write_new(out / 'ON_repeat.json', {'operational': repeat, 'risk_history': repeated_risk, 'diagnostics': repeated_diag})
    analysis = diagnose(off_diag, diag, risk)
    base.write_new(out / 'diagnosis.json', analysis)
    results = {'OFF': summary(off, off_wall, off_risk), 'ON': summary(on, wall, risk),
        'V1_reference': json.loads((SOURCE / 'summary.json').read_text())['B_risk_on'],
        'partial_coverage_calls': sum(r['partial_coverage_calls'] for r in risk), 'partial_scope_calls': sum(r['partial_scope_calls'] for r in risk),
        'selected_solution_history_changed': off['solution_history'] != on['solution_history'],
        'dispatch_decisions_changed': off['decisions'] != on['decisions'], 'OFF_parity': parity, 'ON_determinism': deterministic,
        'ON_repeat_wall_seconds': repeated_wall, **{k: v for k, v in analysis.items() if k != 'anchor_events'}}
    base.verify_protected(protected)
    assert all(sha256(ROOT / p) == h for p, h in inputs.items())
    base.write_new(out / 'summary.json', results)
    base.write_new(out / 'verification.json', {'status': 'PASS', 'OFF_parity': parity, 'ON_determinism': deterministic,
        'protected_manifest_passed': len(protected), 'invariants_passed': True, 'input_sha256': inputs,
        'output_sha256': {p.name: sha256(p) for p in out.glob('*.json')}})
    print(json.dumps({'output': str(out), **results}, indent=2))


if __name__ == '__main__':
    main()
