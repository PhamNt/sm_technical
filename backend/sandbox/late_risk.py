"""Read-only at-commit scoring, isolated from simulation and optimizer state."""
import copy

from backend.app.late_risk import LazyRiskScorer, committed_rows

scorers = LazyRiskScorer()


def live_risk(session):
    with session.lock:
        session._open()
        scorer = scorers.get()
        cache = getattr(session, '_late_risk_cache', None)
        if cache is None or cache['version'] != scorer.version:
            cache = {'version': scorer.version, 'trips': set(), 'rows': []}
            session._late_risk_cache = cache
        decisions = [d for d in session.dispatcher.decisions if d['trip_id'] not in cache['trips']]
        if decisions:
            engine = session.engine
            scenario = {
                'horizon': engine._scenario.horizon,
                'shippers': [{'shipper_id': s.shipper_id, 'capacity': s.capacity} for s in engine._scenario.shippers],
                'tasks': [{'task_id': t.task_id, 'shop_id': t.shop_id, 'quantity': t.quantity,
                           'release_time': t.release_time, 'deadline': t.deadline}
                          for t in engine._tasks.values() if t.release_time <= engine.now],
            }
            rows = committed_rows(scenario, {'decisions': decisions, 'objective_contract': 'released-fleet-v1',
                                             'simulation': {'events': engine._event_log}}, scorer)
            for row in rows:
                row['source'] = 'live_original_committed_decision'
            cache['rows'].extend(rows)
            cache['trips'].update(d['trip_id'] for d in decisions)
        return {'session_id': session.id, 'revision': session.revision, 'at': session.engine.now,
                'model_version': scorer.version, 'tasks': copy.deepcopy(cache['rows']),
                'support_scope': 'original_commit_only', 'provenance': dict(scorer.provenance),
                'warnings': ['Dự báo lúc nhận chuyến; không cập nhật theo sự cố.',
                             'Mô hình nghiên cứu trên dữ liệu mô phỏng; chưa kiểm chứng riêng cho kịch bản can thiệp.']}
