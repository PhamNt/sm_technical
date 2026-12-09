"""Bounded observation of genuine ALNS evaluations; no policy changes."""
import copy
import hashlib
import itertools
import json
import math
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import osmnx as ox
import pandas as pd

from backend.app.late_risk import FEATURES, LateRiskScorer
from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation.alns import ALNSOnlineDispatcher, ALNSSearch
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.run_greedy import drive, make_traffic, validate_invariants
from simulation.scenarios import load_scenarios

MAX_STATES, MAX_CANDIDATES = 10, 3


def features_for(ctx, scheduled, position, tid):
    task = ctx.tasks[tid]
    assert task['status'] == 'PENDING' and not task['assigned_trip']
    assert utc_time(task['release_time']) <= ctx.now
    pickup = dict(scheduled.pickups)[tid]
    return {
        'predicted_slack_seconds': (utc_time(task['deadline']) - pickup).total_seconds(),
        'stop_position': position, 'trip_stop_count': len(scheduled.plan.stops),
        'trip_predicted_travel_seconds': scheduled.travel,
        'trip_predicted_waiting_seconds': scheduled.waiting,
        'task_quantity': task['quantity'], 'trip_total_parcels': scheduled.quantity,
    }


class Observer:
    def __init__(self, scorer):
        self.scorer, self.states = scorer, []
        self._context, self._state = None, None

    def capture(self, ctx, plans, result, depot):
        if ctx is not self._context:
            if len(self.states) >= MAX_STATES:
                return
            self._context = ctx
            self._state = {'index': len(self.states), 'at': ctx.now.isoformat(),
                           'seen': set(), 'candidates': [], 'rejected': Counter()}
            self.states.append(self._state)
        state = self._state
        if len(state['candidates']) >= MAX_CANDIDATES:
            return
        if result is None or not plans:
            state['rejected']['invalid_or_empty_evaluation'] += 1
            return
        key = tuple((p.shipper_id, p.return_to_depot, tuple((s.location_id, tuple(s.task_ids)) for s in p.stops)) for p in plans)
        if key in state['seen']:
            return
        state['seen'].add(key)
        # Copy observations only. Never modify returned plans, schedules or score.
        candidate = {'candidate_id': replay_digest(key)[:16], 'objective_U_L_T': list(result.objective),
                     'task_rows': [], 'plans': [{'shipper_id': p.shipper_id,
                       'stops': [{'location_id': s.location_id, 'task_ids': list(s.task_ids)} for s in p.stops]} for p in plans]}
        for trip in result.schedules:
            ship = ctx.shippers[trip.plan.shipper_id]
            eligible = (trip.start == ctx.now and ship['state'] == 'IDLE' and ship['current_load'] == 0
                        and ship['current_location'] == depot and ship['active_trip'] is None)
            for position, stop in enumerate(trip.plan.stops, 1):
                for tid in stop.task_ids:
                    row = {'task_id': tid, 'shipper_id': trip.plan.shipper_id, 'eligible_scope': eligible,
                           'features': None, 'probability': None, 'reason': None, 'scorer_ms': None}
                    if not eligible:
                        row['reason'] = 'not_due_now_idle_empty_at_depot'
                    elif utc_time(ctx.tasks[tid]['deadline']) <= ctx.now:
                        row['reason'] = 'deadline_reached_before_scoring'
                    else:
                        row['features'] = features_for(ctx, trip, position, tid)
                        started = time.perf_counter()
                        row['probability'], row['reason'] = self.scorer.score(row['features'])
                        row['scorer_ms'] = (time.perf_counter() - started) * 1000
                    candidate['task_rows'].append(row)
        rows = candidate['task_rows']
        probabilities = [r['probability'] for r in rows if r['probability'] is not None]
        candidate['supported_probability_sum'] = math.fsum(probabilities) if probabilities else None
        candidate['risk_sum'] = math.fsum(probabilities) if rows and len(probabilities) == len(rows) else None
        candidate['task_set'] = sorted(r['task_id'] for r in rows)
        state['candidates'].append(candidate)

    def document(self):
        return [{k: v for k, v in state.items() if k != 'seen'} for state in self.states]


class ShadowEvaluator:
    """Delegate exactly once; capture only evaluations called by ALNSSearch."""
    def __init__(self, base, observer):
        self.base, self.observer = base, observer

    def __getattr__(self, name):
        return getattr(self.base, name)

    def evaluate(self, ctx, plans=()):
        result = self.base.evaluate(ctx, plans)
        if sys._getframe(1).f_code is ALNSSearch.evaluate.__code__:
            self.observer.capture(ctx, plans, result, self.base.depot_id)
        return result


def run_case(scenario, graph, config, observer=None):
    from simulation.engine import SimulationEngine
    routing = RoutingService.from_artifacts()
    traffic, info = make_traffic(graph, 'v2', scenario.traffic_seed)
    engine = SimulationEngine(copy.deepcopy(scenario), routing, traffic)
    dispatcher = ALNSOnlineDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config)
    if observer is not None:
        dispatcher.evaluator = ShadowEvaluator(dispatcher.evaluator, observer)
    started = time.perf_counter()
    drive(engine, dispatcher)
    wall = time.perf_counter() - started
    result = engine.result()
    validate_invariants(result, dispatcher.decisions)
    operational = {'simulation': result, 'decisions': dispatcher.decisions,
                   'solution_history': dispatcher.solution_history, 'search_history': dispatcher.search_history,
                   'traffic': info, 'estimated_objective': dispatcher.estimated_objective(),
                   'counts': {'evaluations': dispatcher.evaluator.evaluations, 'route_queries': dispatcher.route_queries,
                              'candidate_evaluations': dispatcher.candidate_evaluations}}
    return operational, wall


def quantiles(values):
    return {name: float(np.quantile(values, q)) for name, q in [('min', 0), ('p05', .05), ('p50', .5), ('p95', .95), ('max', 1)]} if values else None


def summarize(observer, train):
    states = observer.document()
    candidates = [c for state in states for c in state['candidates']]
    rows = [r for c in candidates for r in c['task_rows']]
    eligible = [r for r in rows if r['eligible_scope']]
    scored = [r for r in rows if r['probability'] is not None]
    feature_rows = [r for r in rows if r['features'] is not None]
    comparison = Counter()
    ranking = []
    for state in states:
        groups = defaultdict(list)
        for c in state['candidates']:
            if c['risk_sum'] is not None:
                groups[tuple(c['task_set'])].append(c)
        for task_set, group in groups.items():
            if len(group) < 2:
                continue
            ranking.append({'state': state['index'], 'task_set': task_set,
                            'U_L_T_order': [c['candidate_id'] for c in sorted(group, key=lambda c: (c['objective_U_L_T'], c['candidate_id']))],
                            'risk_order': [c['candidate_id'] for c in sorted(group, key=lambda c: (c['risk_sum'], c['candidate_id']))]})
        for a, b in itertools.combinations(state['candidates'], 2):
            comparison['all_pairs'] += 1
            if a['task_set'] != b['task_set']:
                comparison['different_task_sets_not_comparable'] += 1
            elif a['risk_sum'] is None or b['risk_sum'] is None:
                comparison['incomplete_support_not_comparable'] += 1
            else:
                comparison['comparable_pairs'] += 1
                ult = (a['objective_U_L_T'] > b['objective_U_L_T']) - (a['objective_U_L_T'] < b['objective_U_L_T'])
                delta = a['risk_sum'] - b['risk_sum']
                risk = 0 if abs(delta) <= 1e-12 else (1 if delta > 0 else -1)
                comparison['ult_tie' if not ult else 'risk_tie' if not risk else 'agreement' if ult == risk else 'strict_disagreement'] += 1
    distributions = {}
    for feature in FEATURES:
        observed = [r['features'][feature] for r in feature_rows]
        reference = train[feature].astype(float).tolist()
        lo, hi = observer.scorer.ranges[feature]
        iqr = float(train[feature].quantile(.75) - train[feature].quantile(.25))
        distributions[feature] = {'train_n': len(reference), 'candidate_task_rows_n': len(observed),
                                  'train': quantiles(reference), 'candidate': quantiles(observed),
                                  'outside_train_range': sum(not lo <= x <= hi for x in observed),
                                  'median_shift_train_IQR': (float(np.median(observed)) - float(np.median(reference))) / iqr if observed and iqr else None}
    return {'states': len(states), 'candidates': len(candidates), 'candidate_task_rows': len(rows),
            'scope_eligible_rows': len(eligible), 'scored_rows': len(scored),
            'unique_tasks_seen': len({r['task_id'] for r in rows}), 'unique_tasks_scored': len({r['task_id'] for r in scored}),
            'candidates_with_any_score': sum(c['supported_probability_sum'] is not None for c in candidates),
            'fully_scored_candidates': sum(c['risk_sum'] is not None for c in candidates),
            'unsupported_reasons': dict(Counter(r['reason'] for r in rows if r['probability'] is None)),
            'scored_latency_ms': quantiles([r['scorer_ms'] for r in scored]),
            'latency_definition': 'Single scorer.score call: validation + DataFrame + predict_proba; model loading excluded; first call retained.',
            'feature_distribution': distributions, 'ranking_pairs': dict(comparison), 'ranking_groups': ranking,
            'risk_definition': 'Sum of per-task probabilities (expected late count); full score only if every candidate task supported. Compare only identical task sets within one state.',
            'limits': 'Descriptive selected first observations; task rows repeat across candidates. No outcome labels or policy benefit measured.'}


def verify_protected(expected):
    bad = [p for p, h in expected.items() if sha256(ROOT / p) != h]
    if bad:
        raise RuntimeError(f'Protected files differ: {bad}')


def write_new(path, document):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    protected = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    verify_protected(protected)
    inputs = {p: sha256(ROOT / p) for p in ['backend/app/late_risk.py', 'simulation/alns.py', 'simulation/solution.py',
        'config/alns.json', 'data/late_risk/dashboard_model/model_bundle.joblib',
        'data/late_risk/dashboard_model/feature_schema.json', 'data/late_risk/phase10_step1/dataset.parquet']}
    output = ROOT / 'data/late_risk' / ('shadow_pilot_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    configuration = json.loads((ROOT / 'config/alns.json').read_text())
    write_new(output / 'configuration.json', {'scenario': 'load_30', 'max_states': MAX_STATES, 'max_candidates_per_state': MAX_CANDIDATES,
        'sampling': 'First ten contexts observed from real ALNSSearch.evaluate, first three distinct valid nonempty evaluated plans per context; no outcome filtering.',
        'ALNS_configuration': configuration, 'input_sha256': inputs, 'protected_manifest_files': len(protected),
        'adapter_sha256': sha256(Path(__file__)), 'ranking_numeric_tie_tolerance': 1e-12})
    started = time.perf_counter()
    scorer = LateRiskScorer()
    load_ms = (time.perf_counter() - started) * 1000
    train = pd.read_parquet(ROOT / 'data/late_risk/phase10_step1/dataset.parquet', columns=[*FEATURES, 'split', 'already_overdue_at_decision'])
    train = train.loc[train['split'].eq('train') & ~train['already_overdue_at_decision']]
    assert len(train) == 19704
    scenario = next(s for s in load_scenarios() if s.scenario_id == 'load_30')
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    baseline, baseline_wall = run_case(scenario, graph, configuration)
    observer = Observer(scorer)
    shadow, shadow_wall = run_case(scenario, graph, configuration, observer)
    parity = {k: replay_digest(baseline[k]) == replay_digest(shadow[k]) for k in baseline}
    assert all(parity.values()), parity
    assert len(observer.states) <= MAX_STATES and all(len(s['candidates']) <= MAX_CANDIDATES for s in observer.states)
    assert observer.states and any(s['candidates'] for s in observer.states), 'No real candidates captured'
    verify_protected(protected)
    assert all(sha256(ROOT / p) == h for p, h in inputs.items())
    summary = summarize(observer, train)
    summary.update({'parity': parity, 'baseline_wall_seconds': baseline_wall, 'shadow_wall_seconds': shadow_wall,
                    'model_load_ms': load_ms, 'model_version': scorer.version})
    for name, doc in [('baseline.json', baseline), ('shadow.json', shadow), ('candidates.json', observer.document()), ('summary.json', summary)]:
        write_new(output / name, doc)
    write_new(output / 'verification.json', {'status': 'PASS', 'parity': parity, 'protected_manifest_passed': len(protected),
        'protected_sha256': protected, 'input_sha256': inputs, 'output_sha256': {p.name: sha256(p) for p in output.glob('*.json')},
        'scope': 'Shadow only; no retraining, threshold/policy/core/UI changes; no execution outcomes used for sampling or features.'})
    print(json.dumps({'output': str(output), **{k: summary[k] for k in ['states', 'candidates', 'candidate_task_rows', 'scope_eligible_rows',
        'scored_rows', 'unique_tasks_scored', 'fully_scored_candidates', 'unsupported_reasons', 'scored_latency_ms', 'ranking_pairs', 'parity', 'baseline_wall_seconds', 'shadow_wall_seconds']}}, indent=2))


if __name__ == '__main__':
    main()
