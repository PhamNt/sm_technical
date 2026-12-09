"""Research-only risk-guided related destroy; inherited objective/search policy."""
import copy
import math
import time
from collections import Counter

from backend.app.late_risk import FEATURES
from research.risk_aware_alns_shadow import features_for
from simulation.alns import ALNSSearch, ALNSOnlineDispatcher, observation_seed, remove_tasks, task_ids
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.greedy_fleet import FleetGreedyDispatcher

INFERENCE_CAP = 24


def plan_signature(plans):
    return tuple((p.shipper_id, bool(p.return_to_depot), tuple((s.location_id, tuple(s.task_ids)) for s in p.stops)) for p in plans)


def observation_signature(ctx):
    def iso(value):
        return utc_time(value).isoformat()
    return replay_digest({'now': ctx.now.isoformat(), 'horizon': ctx.horizon.isoformat(),
        'tasks': [(tid, t['shop_id'], t['quantity'], iso(t['release_time']), iso(t['ready_time']), iso(t['deadline']),
                   t['status'], t['assigned_trip']) for tid, t in sorted(ctx.tasks.items())],
        'shippers': [(sid, s['state'], s['capacity'], s['current_load'], s['current_location'],
                      s['active_trip'], s.get('road_node_id')) for sid, s in sorted(ctx.shippers.items())]})


class InferenceMeter:
    """Wrap only this research scorer instance; estimator/artifact untouched."""
    def __init__(self, model, metrics):
        self.model, self.metrics = model, metrics

    def predict_proba(self, *args, **kwargs):
        self.metrics['predict_proba_calls'] += 1
        started = time.perf_counter()
        try:
            return self.model.predict_proba(*args, **kwargs)
        finally:
            self.metrics['predict_proba_ms'].append((time.perf_counter() - started) * 1000)


class RiskGuidedSearch(ALNSSearch):
    def __init__(self, *args, risk_enabled=False, scorer=None, inference_cap=INFERENCE_CAP, **kwargs):
        super().__init__(*args, **kwargs)
        assert 0 <= inference_cap <= INFERENCE_CAP
        self.risk_enabled, self.inference_cap = risk_enabled, inference_cap
        self.observation_key = observation_signature(self.ctx)
        self.risk_cache = {}
        self.metrics = {'risk_enabled': risk_enabled, 'observation_key': self.observation_key,
            'at': self.ctx.now.isoformat(), 'related_calls': 0, 'risk_anchor_calls': 0, 'anchor_changed': 0,
            'task_rows_considered': 0, 'scope_eligible_task_rows': 0, 'probability_available_task_rows': 0,
            'scorer_calls': 0, 'risk_cache_hits': 0, 'negative_cache_hits': 0, 'predict_proba_calls': 0,
            'scorer_ms': [], 'predict_proba_ms': [], 'fallback_reasons': Counter(), 'task_rejection_reasons': Counter(),
            'anchor_trace': [], 'destroy_rng_trace': [], 'new_score_trace': []}
        self.scorer = None
        self.version = getattr(scorer, 'version', None)
        if risk_enabled and scorer is not None:
            # Copy scorer metadata; proxy counting affects no other arm/search.
            try:
                self.scorer = copy.copy(scorer)
                self.scorer.model = InferenceMeter(scorer.model, self.metrics)
            except Exception:
                self.scorer = None

    def _risk_anchor(self, plans, ids):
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
        try:
            for trip in evaluated.schedules:
                ship = self.ctx.shippers[trip.plan.shipper_id]
                scoped = (trip.start == self.ctx.now and ship['state'] == 'IDLE' and ship['current_load'] == 0
                          and ship['active_trip'] is None and ship['current_location'] == self.evaluator.depot_id)
                for position, stop in enumerate(trip.plan.stops, 1):
                    for tid in stop.task_ids:
                        if not scoped:
                            rejections['not_due_now_idle_empty_at_depot'] += 1
                        elif utc_time(self.ctx.tasks[tid]['deadline']) <= self.ctx.now:
                            rejections['deadline_reached'] += 1
                        else:
                            features[tid] = features_for(self.ctx, trip, position, tid)
        except (AssertionError, KeyError, ValueError, TypeError, OverflowError):
            return None, 'missing_or_invalid_features'
        self.metrics['scope_eligible_task_rows'] += len(features)
        self.metrics['task_rejection_reasons'].update(rejections)
        # Conservative all-task support: never rank a supported subset against
        # unknown tasks, nor give unsupported tasks an implicit zero probability.
        if set(features) != set(ids):
            return None, 'incomplete_scope_or_features'
        scores, failure = {}, None
        for tid in ids:
            values = features[tid]
            key = (self.observation_key, self.version, signature, tid, tuple(values[k] for k in FEATURES))
            if key in self.risk_cache:
                self.metrics['risk_cache_hits'] += 1
                probability, reason = self.risk_cache[key]
                self.metrics['negative_cache_hits'] += probability is None
            else:
                if self.metrics['scorer_calls'] >= self.inference_cap:
                    failure = failure or 'inference_budget'
                    break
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
                reason = reason or 'unsupported_model_result'
                self.metrics['task_rejection_reasons'][reason] += 1
                failure = failure or reason
            else:
                self.metrics['probability_available_task_rows'] += 1
                scores[tid] = probability
        if failure or len(scores) != len(ids):
            return None, failure or 'incomplete_scores'
        return min(ids, key=lambda tid: (-scores[tid], tid)), None

    def destroy(self, name, plans, amount):
        before = replay_digest(self.rng.getstate())
        if name != 'related' or not self.risk_enabled:
            result = super().destroy(name, plans, amount)
        else:
            ids = sorted(task_ids(plans))
            if not set(ids) <= self.pending:
                raise ValueError('Destroy may only touch observed uncommitted pending tasks')
            amount = min(max(0, amount), len(ids))
            self.metrics['related_calls'] += 1
            if not amount:
                result = super().destroy(name, plans, amount)
            else:
                anchor, reason = self._risk_anchor(plans, ids)
                if reason:
                    self.metrics['fallback_reasons'][reason] += 1
                    result = super().destroy(name, plans, amount)
                else:
                    # Consume exactly the original related-anchor draw. Choosing
                    # another anchor may change future search/RNG trajectories.
                    original_anchor = self.rng.choice(ids)
                    self.metrics['risk_anchor_calls'] += 1
                    self.metrics['anchor_changed'] += anchor != original_anchor
                    self.metrics['anchor_trace'].append({'plan_sha256': replay_digest(plan_signature(plans)),
                        'original_rng_anchor': original_anchor, 'risk_anchor': anchor, 'amount': amount,
                        'planned_task_count': len(ids)})
                    task = self.ctx.tasks[anchor]
                    shop = task['shop_id']
                    def related(tid):
                        other = self.ctx.tasks[tid]
                        same = other['shop_id'] == shop
                        proximity = 0. if same else (self.evaluator.route_seconds(self.ctx, shop, other['shop_id'])
                            + self.evaluator.route_seconds(self.ctx, other['shop_id'], shop)) / 2
                        return (not same, proximity, abs((utc_time(task['deadline']) - utc_time(other['deadline'])).total_seconds()), tid)
                    removed = [anchor, *sorted((t for t in ids if t != anchor), key=related)[:amount-1]]
                    result = remove_tasks(plans, set(removed)), tuple(sorted(removed))
        self.metrics['destroy_rng_trace'].append({'operator': name, 'before': before, 'after': replay_digest(self.rng.getstate())})
        return result


class RiskGuidedDispatcher(ALNSOnlineDispatcher):
    def __init__(self, *args, risk_enabled=False, scorer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.risk_enabled, self.scorer = risk_enabled, scorer
        self.risk_history = []

    def propose(self, ctx):
        commitments = copy.deepcopy(self.evaluator._commitments)
        started = time.perf_counter()
        initial, initial_eval = FleetGreedyDispatcher.propose(self, ctx)
        self.initial_construction_seconds += time.perf_counter() - started
        started = time.perf_counter()
        seed = observation_seed(self.configuration['search_seed'], ctx)
        search = RiskGuidedSearch(self.evaluator, ctx, self.configuration, seed,
                                 risk_enabled=self.risk_enabled, scorer=self.scorer)
        result = search.run(initial)
        self.search_seconds += time.perf_counter() - started
        assert result.evaluation.objective <= initial_eval.objective
        assert self.evaluator._commitments == commitments, 'Search mutated committed trips'
        assert search.metrics['predict_proba_calls'] <= search.metrics['scorer_calls'] <= INFERENCE_CAP
        self.candidate_evaluations += search.shared_evaluations
        self.search_history.append({'now': ctx.observation['now'], 'seed': seed, **result.statistics})
        search.metrics.update({'search_seed': seed, 'evaluation_requests': search.requests,
            'shared_evaluations': search.shared_evaluations, 'evaluation_cache_hits': search.cache_hits,
            'rng_final_sha256': replay_digest(search.rng.getstate()), 'commitments_unchanged': True})
        self.risk_history.append(search.metrics)
        return result.plans, result.evaluation
