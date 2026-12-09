"""Conditional genuine-candidate shadow pilot; frozen policy and model."""
import copy
import itertools
import json
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import osmnx as ox
import pandas as pd

from backend.app.late_risk import FEATURES, LateRiskScorer
from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from research import risk_aware_alns_shadow as base
from simulation.alns import ALNSOnlineDispatcher
from simulation.checks import replay_digest
from simulation.engine import SimulationEngine
from simulation.run_alns import pilot_scenarios
from simulation.run_greedy import drive, make_traffic, validate_invariants
from simulation.scenarios import serialize_scenario

MAX_STATES, MAX_CANDIDATES = 10, 5
SCENARIO_ORDER = ('pilot_n60_d15_g11001_t7301', 'load_60', 'load_100')


def pair_count(pool):
    return sum(n * (n - 1) // 2 for n in Counter(item['task_set'] for item in pool).values())


def retain(pool, item):
    """At most five plans; replacements only increase same-task-set pairs."""
    if len(pool) < MAX_CANDIDATES:
        pool.append(item)
        return
    current = pair_count(pool)
    options = [(pair_count(pool[:i] + [item] + pool[i+1:]), i) for i in range(len(pool))]
    score, position = max(options)
    if score > current:
        pool[position] = item


class ConditionalObserver:
    def __init__(self, scorer):
        self.scorer, self.states, self.statistics = scorer, [], Counter()
        self.scenario_id, self.current = None, None

    def begin(self, ctx):
        self.statistics['observed_planning_states'] += 1
        pending = sum(t['status'] == 'PENDING' and not t['assigned_trip'] for t in ctx.tasks.values())
        if len(self.states) >= MAX_STATES:
            self.statistics['states_after_sample_cap_not_screened'] += 1
            self.current = None
            return
        self.statistics['screened_states'] += 1
        if pending < 2:
            self.statistics['states_fewer_than_two_pending'] += 1
            self.current = None
            return
        self.statistics['states_at_least_two_pending'] += 1
        self.current = {'ctx': ctx, 'pending': pending, 'seen': set(), 'pool': [], 'depot': None}

    def capture(self, ctx, plans, result, depot):
        state = self.current
        if state is None:
            return
        assert ctx is state['ctx']
        self.statistics['ALNS_evaluator_calls_in_screened_pending_states'] += 1
        if result is None or not plans:
            self.statistics['invalid_or_empty_evaluations'] += 1
            return
        key = tuple((p.shipper_id, p.return_to_depot, tuple((s.location_id, tuple(s.task_ids)) for s in p.stops)) for p in plans)
        if key in state['seen']:
            return
        state['seen'].add(key)
        self.statistics['distinct_valid_candidates_encountered'] += 1
        state['depot'] = depot
        item = {'task_set': tuple(sorted(t for p in plans for s in p.stops for t in s.task_ids)),
                'plans': plans, 'evaluation': result}
        # Returned core values are never edited. Store independent copies.
        retain(state['pool'], copy.deepcopy(item))

    def finish(self):
        """Called inside propose, after search returns, before dispatch commits."""
        current = self.current
        self.current = None
        if current is None:
            return
        if len(current['pool']) < 2:
            self.statistics['states_fewer_than_two_valid_distinct_candidates'] += 1
            return
        ctx = current['ctx']
        state = {'index': len(self.states), 'scenario_id': self.scenario_id, 'at': ctx.now.isoformat(),
                 'pending_count': current['pending'], 'distinct_valid_encountered': len(current['seen']),
                 'retained_same_task_set_pairs': pair_count(current['pool']), 'candidates': []}
        for item in current['pool']:
            # Reuse exact feature extraction, scope checks and strict TRAIN validation.
            scorer = base.Observer(self.scorer)
            scorer.capture(ctx, item['plans'], item['evaluation'], current['depot'])
            state['candidates'].append(scorer.document()[0]['candidates'][0])
        assert 2 <= len(state['candidates']) <= MAX_CANDIDATES
        self.states.append(state)

    def document(self):
        return self.states


class ShadowDispatcher(ALNSOnlineDispatcher):
    def __init__(self, *args, observer, **kwargs):
        super().__init__(*args, **kwargs)
        self.observer = observer
        self.evaluator = base.ShadowEvaluator(self.evaluator, observer)

    def propose(self, ctx):
        self.observer.begin(ctx)
        result = super().propose(ctx)
        self.observer.finish()
        return result


def run_shadow(scenario, graph, config, observer):
    routing = RoutingService.from_artifacts()
    traffic, info = make_traffic(graph, 'v2', scenario.traffic_seed)
    engine = SimulationEngine(copy.deepcopy(scenario), routing, traffic)
    dispatcher = ShadowDispatcher(engine.planner(), engine.depot.location_id, scenario.service, config, observer=observer)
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


def main():
    manifest = json.loads((ROOT / 'data/simulation/final_validation/manifest.json').read_text())['protected_sha256']
    base.verify_protected(manifest)
    configuration = json.loads((ROOT / 'config/alns.json').read_text())
    available = {s.scenario_id: s for s in pilot_scenarios(configuration)}
    scenarios = [available[name] for name in SCENARIO_ORDER]
    source_files = ['research/risk_aware_alns_shadow.py', 'research/risk_aware_alns_shadow2.py',
        'backend/app/late_risk.py', 'config/alns.json', 'config/simulation.json',
        'simulation/run_alns.py', 'simulation/alns.py', 'simulation/solution.py', 'simulation/engine.py',
        'data/scenarios/logistics_scenarios.json', 'data/late_risk/phase10_step1/dataset.parquet',
        'data/late_risk/dashboard_model/model_bundle.joblib', 'data/late_risk/dashboard_model/feature_schema.json']
    inputs = {p: sha256(ROOT / p) for p in source_files}
    output = ROOT / 'data/late_risk' / ('shadow_pilot2_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    output.mkdir(exist_ok=False)
    base.write_new(output / 'configuration.json', {
        'max_qualified_states_total': MAX_STATES, 'max_retained_candidates_per_state': MAX_CANDIDATES,
        'scenario_order': SCENARIO_ORDER, 'scenario_documents': [serialize_scenario(s) for s in scenarios],
        'scenario_selection': 'Existing n60 deadline15 pilot first, then load60 and load100; workload/deadline only, frozen before execution. Stop after a scenario if ten states admitted.',
        'state_selection': 'First ten contexts with >=2 PENDING unassigned tasks and >=2 valid distinct nonempty real ALNS evaluations.',
        'candidate_retention': 'First five plans; later replacements only if same-task-set pair count strictly increases; last position breaks replacement ties. Never consult risk or outcomes.',
        'scoring_time': 'Inside dispatcher.propose, before the original dispatch submits any new commitment.',
        'risk_and_ranking': 'Original seven features and strict TRAIN checks; compare only fully scored candidates with identical task sets within the same state. Numeric tie tolerance 1e-12.',
        'ALNS_configuration': configuration, 'input_sha256': inputs})
    start = time.perf_counter()
    scorer = LateRiskScorer()
    load_ms = (time.perf_counter() - start) * 1000
    train = pd.read_parquet(ROOT / 'data/late_risk/phase10_step1/dataset.parquet', columns=[*FEATURES, 'split', 'already_overdue_at_decision'])
    train = train.loc[train['split'].eq('train') & ~train['already_overdue_at_decision']]
    assert len(train) == 19704
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    observer = ConditionalObserver(scorer)
    runs = []
    for scenario in scenarios:
        print(f'BASELINE {scenario.scenario_id}', flush=True)
        baseline, baseline_wall = base.run_case(scenario, graph, configuration)
        observer.scenario_id = scenario.scenario_id
        print(f'SHADOW {scenario.scenario_id}', flush=True)
        shadow, shadow_wall = run_shadow(scenario, graph, configuration, observer)
        parity = {k: replay_digest(baseline[k]) == replay_digest(shadow[k]) for k in baseline}
        assert all(parity.values()), parity
        base.write_new(output / (scenario.scenario_id + '_baseline.json'), baseline)
        base.write_new(output / (scenario.scenario_id + '_shadow.json'), shadow)
        runs.append({'scenario_id': scenario.scenario_id, 'parity': parity,
                     'baseline_wall_seconds': baseline_wall, 'shadow_wall_seconds': shadow_wall})
        print(f'PARITY PASS; qualified states total={len(observer.states)}', flush=True)
        if len(observer.states) >= MAX_STATES:
            break
    base.verify_protected(manifest)
    assert all(sha256(ROOT / p) == h for p, h in inputs.items())
    summary = base.summarize(observer, train)
    summary.update({'observation_statistics': dict(observer.statistics), 'runs': runs, 'model_version': scorer.version,
        'model_load_ms': load_ms, 'limits': 'Conditional observational sample; repeated task rows; no outcome reliability or policy improvement claim.',
        'sample_policy': 'At least two pending tasks and two distinct genuine plans; same-task-set preference, no model-score/outcome selection.'})
    base.write_new(output / 'candidates.json', observer.document())
    base.write_new(output / 'summary.json', summary)
    base.write_new(output / 'verification.json', {'status': 'PASS', 'runs': runs, 'protected_manifest_passed': len(manifest),
        'input_sha256': inputs, 'output_sha256': {p.name: sha256(p) for p in output.glob('*.json')},
        'bounds': {'states': len(observer.states), 'candidates_per_state': [len(s['candidates']) for s in observer.states], 'scenarios': len(runs)},
        'no_policy_model_core_or_UI_change': True, 'no_outcome_or_future_traffic_features': True,
        'all_scoring_before_commit': True})
    print(json.dumps({'output': str(output), **{k: summary[k] for k in ['observation_statistics', 'states', 'candidates', 'candidate_task_rows',
        'scope_eligible_rows', 'scored_rows', 'unique_tasks_scored', 'fully_scored_candidates', 'unsupported_reasons', 'scored_latency_ms', 'ranking_pairs']}}, indent=2))


if __name__ == '__main__':
    main()
