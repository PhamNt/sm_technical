"""Read-only integrity/descriptive analysis of the preregistered final grid.

python -m simulation.analyze_final_experiments
python -m simulation.analyze_final_experiments --partial
No confidence intervals or independent-case significance claims.
"""
import argparse
import json
import math
from collections import Counter, defaultdict

import osmnx as ox
import numpy as np

from backend.app.replay import ALGORITHMS, ReplayIndex, RoadGeometry, final_metrics
from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation import validate_final_experiments as fv
from simulation import validate_alns_multiseed as ms
from simulation.checks import replay_digest
from simulation.run_greedy import make_traffic
from simulation.validate_alns_experiments import percentile
from simulation.domain import utc_time

METRICS = ('unserved_tasks', 'total_lateness_seconds', 'total_simulated_actual_travel_seconds',
           'on_time_completed_tasks', 'late_completed_tasks', 'total_travel_distance_m', 'number_of_trips',
           'total_predicted_travel_seconds')


def distribution(values):
    return {'mean': float(np.mean(values)), 'median': float(np.median(values)), 'p10': float(np.percentile(values, 10)),
            'p90': float(np.percentile(values, 90)), 'min': float(min(values)), 'max': float(max(values)),
            'negative': sum(v < 0 for v in values), 'zero': sum(v == 0 for v in values), 'positive': sum(v > 0 for v in values)}


def summarize(rows):
    counts = Counter(r['alns_lexicographic_outcome'] for r in rows)
    result = {'cases': len(rows), 'win_tie_loss': [counts['win'], counts['tie'], counts['loss']],
              'paired_differences_alns_minus_greedy': {k: distribution([r['delta_alns_minus_greedy'][k] for r in rows]) for k in METRICS}}
    for name in ('greedy', 'alns'):
        result[name] = {'mean_kpi': {k: float(np.mean([r[name]['kpi'][k] for r in rows])) for k in METRICS},
                        'planner_seconds_sum': sum(r[name]['runtime']['planner_seconds'] for r in rows),
                        'total_seconds_sum': sum(r[name]['runtime']['total_execution_seconds'] for r in rows),
                        'solution_evaluations': sum(r[name]['counts']['solution_evaluations'] for r in rows)}
    return result


def groups(rows, keys):
    distinct = sorted({tuple(r[k] for k in keys) for r in rows})
    return {'/'.join(map(str, values)): summarize([r for r in rows if tuple(r[k] for k in keys) == values]) for values in distinct}


def task_evidence(doc, tid):
    result = {'task_id': tid}
    for name in ('greedy', 'alns'):
        run = doc[name]
        task = next(t for t in run['simulation']['state']['tasks'] if t['task_id'] == tid)
        decision = next((d for d in run['decisions'] if tid in d['task_ids']), None)
        predicted = decision['predicted_pickup_completions'][tid] if decision else None
        actual = task['pickup_completed_at']
        result[name] = {'status': task['status'], 'quantity': task['quantity'], 'release': task['release_time'],
                        'ready': task['ready_time'], 'deadline': task['deadline'], 'actual_pickup': actual,
                        'predicted_pickup': predicted, 'assignment_time': decision['now'] if decision else None,
                        'trip_tasks': decision['task_ids'] if decision else [],
                        'lateness_seconds': max(0., (utc_time(actual) - utc_time(task['deadline'])).total_seconds()) if actual else 0.,
                        'prediction_error_seconds': (utc_time(actual) - utc_time(predicted)).total_seconds() if actual and predicted else None}
    return result


def same_metrics(actual, expected):
    def equal(a, b):
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-5) if isinstance(a, (float, int)) else a == b
    return actual.keys() == expected.keys() and all(equal(actual[k], expected[k]) for k in actual)


def outcome_evidence(row, doc):
    g, a = (doc[name] for name in ('greedy', 'alns'))
    tasks = {name: {t['task_id']: t for t in run['simulation']['state']['tasks']}
             for name, run in (('greedy', g), ('alns', a))}
    def lateness(t):
        from simulation.domain import utc_time
        return max(0., (utc_time(t['pickup_completed_at']) - utc_time(t['deadline'])).total_seconds()) if t['pickup_completed_at'] else 0.
    differences = sorted(tasks['greedy'], key=lambda tid: -abs(lateness(tasks['alns'][tid]) - lateness(tasks['greedy'][tid])))
    completion = [tid for tid in differences if (tasks['greedy'][tid]['status'] == 'COMPLETED') != (tasks['alns'][tid]['status'] == 'COMPLETED')]
    examples = list(dict.fromkeys(completion + differences))[:2]
    divergence = None
    for gd, ad in zip(g['decisions'], a['decisions']):
        fields = ('now', 'shipper_id', 'task_ids', 'stops', 'predicted_pickup_completions', 'selected_solution_score_U_L_T')
        if any(gd[k] != ad[k] for k in fields[:4]):
            divergence = {name: {k: d[k] for k in fields} for name, d in (('greedy', gd), ('alns', ad))}
            break
    go, ao = (row[name]['kpi']['objective_lex_U_L_T'] for name in ('greedy', 'alns'))
    deciding = next((key for key, x, y in zip(('U', 'L', 'T'), go, ao) if x != y), 'tie')
    return {'case_id': row['case_id'], 'outcome_alns': row['alns_lexicographic_outcome'], 'deciding_component': deciding,
            'greedy_U_L_T': go, 'alns_U_L_T': ao, 'delta': row['delta_alns_minus_greedy'],
            'first_divergence': divergence, 'task_examples': [task_evidence(doc, tid) for tid in examples],
            'scope': 'Trace-supported differences, not an isolated causal attribution to one search operator.'}


def analyze(output=fv.OUTPUT, partial=False):
    summary = json.loads((output / 'summary.json').read_text())
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['runner_sha256'] == sha256(ROOT / 'simulation/validate_final_experiments.py'), 'Benchmark runner source changed'
    if not partial:
        assert summary['status'] == 'PASS' and summary['completed_pairs'] == summary['expected_pairs'] == 300
    assert summary['manifest_id'] == replay_digest(manifest)
    ms.ensure_frozen(manifest['protected_sha256'])
    rows = summary['pairs']; configuration = manifest['configuration']
    historical_origins = {r['case_id']: r['origin'] for r in json.loads((fv.HISTORY / 'summary.json').read_text())['pairs']}
    expected_ids = {ms.cell_id(tuple(c)) for c in manifest['cells']}
    actual_ids = {r['case_id'] for r in rows}
    assert len(actual_ids) == len(rows) and actual_ids <= expected_ids
    if not partial:
        assert actual_ids == expected_ids and len(actual_ids) == 300
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    geometry = RoadGeometry(graph)
    worlds = {t: make_traffic(graph, 'v2', t) for t in range(7301, 7306)}
    latencies = defaultdict(list); by_origin = defaultdict(lambda: defaultdict(list))
    demand = {}; initial = {}; stops = Counter(); accounting = []; unfinished = []
    best_diff = 0; max_iterations = max_requests = 0; replay_horizons = 0
    losses = []; wins = []; win_groups = set(); u_changed = []; representatives = {}; checked = 0
    artifacts = {}
    for row in rows:
        cell = (row['tasks'], row['deadline_minutes'], row['demand_seed'], row['traffic_seed'])
        path = ROOT / row['path']; assert sha256(path) == row['artifact_sha256']
        artifacts[row['path']] = row['artifact_sha256']
        doc = json.loads(path.read_text())
        ms.check_document(doc, cell, configuration, routing.model_sha256, routing.graph_sha256, worlds[cell[-1]][1])
        definitions = [{k: v for k, v in t.items() if k != 'deadline'} for t in doc['scenario']['tasks']]
        fingerprint = replay_digest(definitions); key = (row['tasks'], row['demand_seed'])
        assert demand.setdefault(key, fingerprint) == fingerprint, 'Demand depends on traffic/deadline'
        account = {'case_id': row['case_id'], 'outcome_alns': row['alns_lexicographic_outcome']}
        for name in ('greedy', 'alns'):
            run = doc[name]; metrics = final_metrics(run['simulation']['kpi']); account[name] = metrics
            forecasts = {d['trip_id']: d for d in run['decisions']}
            assert all(utc_time(d['predicted_unloaded_at']) <= utc_time(doc['scenario']['horizon']) for d in run['decisions']), 'Forecast depot unload after horizon'
            values = [m['seconds'] for m in run['instrumentation']['per_dispatch'] if m['planned']]
            latency_origin = 'final_new_two_workers'
            if row['case_id'] in historical_origins:
                latency_origin = 'historical_12_serial' if historical_origins[row['case_id']] == 'historical' else 'historical_36_two_workers'
            latencies[name].extend(values); by_origin[latency_origin][name].extend(values)
            first = {k: run['decisions'][0][k] for k in ('now', 'shipper_id', 'task_ids', 'stops', 'predicted_pickup_completions')}
            key = (name, row['tasks'], row['deadline_minutes'], row['demand_seed'])
            assert initial.setdefault(key, first) == first, 'Initial plan depends on future actual traffic'
            assert metrics['picked_parcels'] == metrics['depot_unloaded_parcels'] + metrics['onboard_parcels']
            assert metrics['released_tasks'] == metrics['pickup_completed_tasks'] + metrics['unpicked_released_tasks']
            assert metrics['on_time_pickup_tasks'] + metrics['late_pickup_tasks'] == metrics['pickup_completed_tasks']
            assert all(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-5) for x, y in zip(metrics['realized_objective_U_L_T'][:2], run['estimated_solution_score_U_L_T'][:2]))
            if metrics['unfinished_trips'] or metrics['onboard_parcels']:
                unfinished.append({'case_id': row['case_id'], 'algorithm': name, 'metrics': metrics,
                                   'shippers': [s for s in run['simulation']['state']['shippers'] if s['current_load'] or s['active_trip']],
                                   'unfinished_trips': [{**t, 'predicted_return_at': forecasts[t['trip_id']]['predicted_return_at'],
                                                         'predicted_unloaded_at': forecasts[t['trip_id']]['predicted_unloaded_at'],
                                                         'minimum_unload_delay_at_cutoff_seconds': max(0., (utc_time(doc['scenario']['horizon']) - utc_time(forecasts[t['trip_id']]['predicted_unloaded_at'])).total_seconds())}
                                                        for t in run['simulation']['trips'] if not t['completed_at']]})
        for h in doc['alns']['search_history']:
            current = tuple(h['initial_score'])
            for step in h['trace']:
                if step['accepted']:
                    current = tuple(step['candidate_score'])
            best_diff += current != tuple(h['best_score']); stops[h['stop_reason']] += 1
            max_iterations = max(max_iterations, h['attempted_iterations'])
            max_requests = max(max_requests, h['evaluation_requests'])
            assert tuple(h['best_score']) <= tuple(h['initial_score'])
        accounting.append(account)
        outcome = row['alns_lexicographic_outcome']
        if outcome == 'loss':
            losses.append(outcome_evidence(row, doc))
        win_group = (row['tasks'], row['deadline_minutes'])
        if outcome == 'win' and win_group not in win_groups:
            wins.append(outcome_evidence(row, doc))
            win_groups.add(win_group)
        if row['delta_alns_minus_greedy']['unserved_tasks']:
            u_changed.append(outcome_evidence(row, doc))
        # Stable first eligible case for each outcome, plus a truncated 180 case.
        rep_key = outcome if outcome in ('win', 'loss') else None
        if row['tasks'] == 180 and (account['greedy']['onboard_parcels'] or account['alns']['onboard_parcels']):
            rep_key = 'truncated_180'
        representative = bool(rep_key and rep_key not in representatives)
        checks = {}
        for algorithm, name in ALGORITHMS.items():
            index = ReplayIndex(doc, algorithm, geometry, routing, worlds[cell[-1]][0])
            end = index.snapshot(index.horizon, row['case_id'])
            assert same_metrics(end['metrics'], account[name]), f"Replay/final accounting mismatch: {row['case_id']} {name}"
            assert all(t['release_time'] <= end['at'] for t in end['tasks'])
            beginning = index.snapshot(index.start, row['case_id'])
            assert all(utc_time(t['release_time']) <= index.start for t in beginning['tasks'])
            replay_horizons += 1
            if representative:
                assert index.snapshot(index.horizon, row['case_id']) == end
                checks[name] = {'snapshot_replay_match': True, 'metrics': end['metrics'], 'positions': [s['position'] for s in end['shippers']]}
        if representative:
            representatives[rep_key] = {'case_id': row['case_id'], 'checks': checks}
        checked += 1
        if checked % 25 == 0:
            print(json.dumps({'verified_pairs': checked}), flush=True)
    controls = json.loads((fv.HISTORY / 'summary.json').read_text())['controls']
    assert all(entry['status'] == 'COMPLETED' and sha256(ROOT / entry['path']) == entry['sha256'] for entry in controls.values())
    result = {
        'status': 'PARTIAL' if partial else 'PASS', 'completed_pairs': len(rows),
        'scope': 'Descriptive crossed design, five demand and five traffic seeds. Shared demand prefixes and traffic worlds imply correlation. No independent-case CI, significance or real-world Manhattan effectiveness claim.',
        'overall': summarize(rows), 'by_workload_deadline': groups(rows, ('tasks', 'deadline_minutes')),
        'by_workload': groups(rows, ('tasks',)), 'by_deadline': groups(rows, ('deadline_minutes',)),
        'by_demand_seed': groups(rows, ('demand_seed',)), 'by_traffic_seed': groups(rows, ('traffic_seed',)),
        'by_seed_pair': groups(rows, ('demand_seed', 'traffic_seed')),
        'latency_pooled_decisions': {name: percentile(v) for name, v in latencies.items()},
        'latency_by_execution_origin': {origin: {name: percentile(v) for name, v in ns.items()} for origin, ns in by_origin.items()},
        'operational_totals': {name: {k: sum(r[name][k] for r in accounting) for k in accounting[0][name] if type(accounting[0][name][k]) in (int, float)} for name in ('greedy', 'alns')},
        'terminal_accounting': accounting, 'unfinished': unfinished, 'losses': losses, 'win_examples': wins,
        'U_different_cases': u_changed,
        'replay_validation': representatives, 'inherited_GA_AG_controls': controls,
        'integrity': {'pairs_validated': checked, 'replay_horizons_validated': replay_horizons, 'all_submitted_forecasts_unload_by_horizon': True, 'same_demand_across_deadline_and_traffic': True,
                      'initial_plan_invariant_to_future_traffic': True, 'best_differs_final_current_decisions': best_diff,
                      'max_attempted_iterations': max_iterations, 'max_evaluation_requests': max_requests, 'search_stop_reasons': dict(stops)},
        'input_artifact_sha256': artifacts,
        'source_sha256': sha256(ROOT / 'simulation/analyze_final_experiments.py'),
        'runtime_caveat': manifest['runtime_policy'],
    }
    filename = 'partial_analysis.json' if partial else 'analysis.json'
    ms.atomic_json(output / filename, result)
    if not partial:
        import csv
        records = []
        for grouping in ('by_workload_deadline', 'by_workload', 'by_deadline', 'by_demand_seed', 'by_traffic_seed', 'by_seed_pair'):
            for key, group in result[grouping].items():
                for metric, delta in group['paired_differences_alns_minus_greedy'].items():
                    records.append({'grouping': grouping, 'group': key, 'cases': group['cases'],
                                    **dict(zip(('wins', 'ties', 'losses'), group['win_tie_loss'])), 'metric': metric,
                                    'greedy_mean': group['greedy']['mean_kpi'][metric], 'alns_mean': group['alns']['mean_kpi'][metric],
                                    **{'delta_' + k: v for k, v in delta.items()}})
        with (output / 'groups.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
        verification = {'status': 'PASS', 'completed_pairs': 300, 'protected_files_unchanged': len(manifest['protected_sha256']),
                        'integrity': result['integrity'], 'replay_representatives': {k: v['case_id'] for k, v in representatives.items()},
                        'output_sha256': {p.name: sha256(p) for p in [output / 'summary.json', output / 'manifest.json', output / 'analysis.json', output / 'pairs.csv', output / 'groups.csv']},
                        'scope': 'Benchmark artifact/integrity verification, software quality gates are recorded separately.'}
        ms.atomic_json(output / 'verification.json', verification)
    print(json.dumps({'status': result['status'], 'completed': len(rows), 'outcomes': result['overall']['win_tie_loss'],
                      'latency': result['latency_pooled_decisions']}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    analyze(partial=parser.parse_args().partial)
