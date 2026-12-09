"""Frozen two-condition evaluation; unchanged V1.1 versus original and slack."""
import copy
import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import osmnx as ox

from backend.app.late_risk import LateRiskScorer
from ml.preprocess import ROOT, sha256
from research import risk_aware_alns_shadow as base
from research.late_risk_step3 import scenario_from_document
from research.risk_guided_alns_v11 import run_case
from research.run_risk_guided_alns_v1 import summary

CASE_IDS = ('n60_d15_g11002_t7301', 'n100_d15_g11001_t7301')


class SlackRankModel:
    """Auxiliary monotonic rank, NOT probability; no estimator invocation."""
    def __init__(self, bounds):
        self.low, self.high = bounds
        assert self.high > self.low

    def predict_proba(self, frame, **kwargs):
        slack = frame['predicted_slack_seconds'].to_numpy(dtype=float)
        # LateRiskScorer already applied exactly the same seven-feature checks.
        # No clipping or new threshold. Highest rank equals smallest valid slack.
        rank = (self.high - slack) / (self.high - self.low)
        return np.column_stack((1. - rank, rank))


def slack_control(frozen):
    control = copy.copy(frozen)
    control.version = 'slack-control:same-validation:' + frozen.version
    control.model = SlackRankModel(frozen.ranges['predicted_slack_seconds'])
    return control


def decision_difference(reference, other):
    left = {d['trip_id']: d for d in reference['decisions']}
    right = {d['trip_id']: d for d in other['decisions']}
    keys = set(left) | set(right)
    return {'different_commit_records': sum(left.get(k) != right.get(k) for k in keys),
            'added_trip_ids': len(set(right) - set(left)), 'removed_trip_ids': len(set(left) - set(right)),
            'definition': 'Full committed-decision record by trip_id, including task/order, shipper, timing and forecasts.'}


def outcome(result, baseline):
    actual = tuple(result['simulation']['kpi']['objective_lex_U_L_T'])
    reference = tuple(baseline['simulation']['kpi']['objective_lex_U_L_T'])
    return 'win' if actual < reference else 'loss' if actual > reference else 'tie'


def main():
    protected = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    base.verify_protected(protected)
    grid = json.loads((ROOT / 'data/simulation/final_validation/summary.json').read_text())
    lookup = {r['case_id']: r for r in grid['pairs']}
    cases = []
    paths = ['research/risk_guided_small_evaluation.py', 'tests/test_risk_guided_small_evaluation.py',
        'research/risk_guided_alns_v11.py', 'research/risk_guided_alns.py',
        'research/risk_guided_search_diagnostics.py', 'research/run_risk_guided_alns_v1.py',
        'research/risk_aware_alns_shadow.py', 'backend/app/late_risk.py', 'simulation/alns.py',
        'simulation/solution.py', 'simulation/engine.py', 'config/alns.json',
        'data/late_risk/dashboard_model/model_bundle.joblib', 'data/late_risk/dashboard_model/feature_schema.json',
        'data/simulation/final_validation/summary.json']
    for case_id in CASE_IDS:
        row = lookup[case_id]
        assert sha256(ROOT / row['path']) == row['artifact_sha256']
        document = json.loads((ROOT / row['path']).read_text())
        # Read only scenario definitions, never historical winners/outcomes.
        assert base.replay_digest(document['scenario']) == row['scenario_sha256']
        cases.append((case_id, scenario_from_document(document), document['scenario'], row['demand_seed']))
        paths.append(row['path'])
    inputs = {name: sha256(ROOT / name) for name in paths}
    configuration = json.loads((ROOT / 'config/alns.json').read_text())
    output = ROOT / 'data/late_risk' / ('risk_guided_final_small_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    base.write_new(output / 'configuration.json', {
        'case_ids': CASE_IDS, 'scenario_documents': [doc for _, _, doc, _ in cases],
        'selection_rule': 'Additional fixed existing-grid conditions: n60 deadline15 demand11002/traffic7301 (demand shift), n100 deadline15 demand11001/traffic7301 (workload shift). No outcome-based selection or replacement.',
        'arms_in_order': ['A_original', 'B_frozen_V11', 'C_slack_control'], 'ALNS_configuration': configuration,
        'input_sha256': inputs, 'inference_cap': 24,
        'control': 'Same frozen V1.1 class and LateRiskScorer validation; swap only final anchor ranking function to monotonic decreasing slack, ties by Task ID. Rank is not a probability. No CatBoost inference in C.',
        'budgets': 'Identical configuration/caps and scorer-call budget; report actual evaluations, which may differ under unchanged early-stop rules.',
        'timing': 'Fresh routing and execution-traffic caches per arm; graph read-only shared, warm scorer load outside drive. One timed run/arm/condition; not a speed benchmark.',
        'decision_difference_definition': 'Count different complete commit records keyed by trip_id, including additions/deletions; includes forecast/timing changes.',
        'win_tie_loss': 'Exact lexicographic actual full-day (U,L,T) versus arm A within each condition. No threshold/model/policy tuning.'})
    started = time.perf_counter()
    model = LateRiskScorer()
    model_load_ms = (time.perf_counter() - started) * 1000
    control = slack_control(model)
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    records = []
    for case_id, scenario, _, demand_seed in cases:
        print(f'{case_id}: A original', flush=True)
        baseline, wall = base.run_case(scenario, graph, configuration)
        base.write_new(output / f'{case_id}_A.json', baseline)
        a = summary(baseline, wall, [])
        a.update({'arm': 'A', 'case': case_id, 'catboost_inference_calls': 0, 'decisions_vs_A': decision_difference(baseline, baseline), 'outcome_vs_A': 'tie'})
        arm_records = [a]
        for arm, scorer in [('B', model), ('C', control)]:
            print(f'{case_id}: {arm} frozen V1.1' + (' slack ranking' if arm == 'C' else ''), flush=True)
            operation, risk, diagnostics, runtime = run_case(scenario, graph, configuration, True, scorer)
            assert all(r['predict_proba_calls'] <= r['scorer_calls'] <= 24 for r in risk)
            base.write_new(output / f'{case_id}_{arm}.json', {'operational': operation, 'risk_history': risk, 'diagnostics': diagnostics,
                'score_semantics': 'CatBoost late probability' if arm == 'B' else 'Auxiliary reverse-slack rank, not probability'})
            result = summary(operation, runtime, risk)
            result.update({'arm': arm, 'case': case_id, 'demand_seed': demand_seed, 'traffic_seed': scenario.traffic_seed,
                'search_seed': configuration['search_seed'], 'model_version': scorer.version,
                'catboost_inference_calls': result['predict_proba_calls'] if arm == 'B' else 0,
                'auxiliary_slack_evaluations': result['predict_proba_calls'] if arm == 'C' else 0,
                'partial_coverage_calls': sum(r['partial_coverage_calls'] for r in risk),
                'decisions_vs_A': decision_difference(baseline, operation), 'outcome_vs_A': outcome(operation, baseline),
                'wall_overhead_vs_A_seconds': runtime - wall,
                'sum_scorer_ms': sum(sum(r['scorer_ms']) for r in risk),
                'sum_predict_proba_ms': sum(sum(r['predict_proba_ms']) for r in risk)})
            arm_records.append(result)
        records.extend(arm_records)
        print(json.dumps({'case': case_id, 'arms': [{k: r.get(k) for k in ['arm', 'actual_U_L_T', 'actual_late_tasks', 'search_evaluation_requests', 'anchor_changed', 'outcome_vs_A']} for r in arm_records]}), flush=True)
        base.verify_protected(protected)
        assert all(sha256(ROOT / name) == h for name, h in inputs.items())
    totals = {arm: {status: sum(r['arm'] == arm and r['outcome_vs_A'] == status for r in records) for status in ['win', 'tie', 'loss']} for arm in ['B', 'C']}
    result = {'records': records, 'win_tie_loss_vs_A_two_additional_conditions': totals,
        'model_load_ms': model_load_ms, 'model_version': model.version,
        'limits': 'Two predeclared development-grid conditions only; same traffic seed and correlated demand prefixes. No statistical significance, calibrated candidate-probability or general deployment-benefit claim. No additional tuning or benchmark expansion.'}
    base.write_new(output / 'summary.json', result)
    base.write_new(output / 'verification.json', {'status': 'PASS', 'conditions': len(cases), 'arms_per_condition': 3,
        'protected_manifest_passed': len(protected), 'input_sha256': inputs, 'unchanged_V11_core_model_config': True,
        'invariants_all_six_runs_passed': True, 'scorer_calls_cap_24_passed': True,
        'output_sha256': {p.name: sha256(p) for p in output.glob('*.json')}})
    print(json.dumps({'output': str(output), 'win_tie_loss_vs_A': totals, 'records': records}, indent=2))


if __name__ == '__main__':
    main()
