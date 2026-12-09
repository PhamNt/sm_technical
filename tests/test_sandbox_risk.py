import copy
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.sandbox import late_risk
from backend.sandbox.events import NewTaskCommand
from backend.sandbox.session import SessionRegistry
from test_sandbox import GeometryRouter, tiny_session


@pytest.fixture
def scorer(monkeypatch):
    value = Mock(version='catboost:test', provenance={'scope': 'test'})
    value.score.return_value = (.42, None)
    monkeypatch.setattr(late_risk.scorers, 'get', lambda: value)
    return value


@pytest.mark.parametrize('algorithm', ['greedy_fleet_v2', 'alns_online_v1'])
def test_at_commit_risk_is_read_only_frozen_and_session_local(scorer, algorithm):
    first, second = tiny_session(algorithm=algorithm), tiny_session(algorithm=algorithm)
    before = copy.deepcopy(first.read())
    risk = late_risk.live_risk(first)
    assert first.read() == before
    assert risk['tasks'] and any(t['late_probability'] == .42 for t in risk['tasks'])
    assert all(t['task_id'] != 'hidden' for t in risk['tasks'])
    calls = scorer.score.call_count
    assert late_risk.live_risk(first) == risk
    assert scorer.score.call_count == calls
    first.advance(10, first.revision, 'advance')
    updated = late_risk.live_risk(first)
    rows = {t['task_id']: t for t in updated['tasks']}
    for row in risk['tasks']:
        assert rows[row['task_id']] == row
    late_risk.live_risk(second)
    assert first._late_risk_cache is not second._late_risk_cache


def test_dynamic_tasks_are_scored_only_after_release_and_commit(scorer):
    session = tiny_session()
    session.submit_event(NewTaskCommand(shop_id='a', quantity=1, ready_delay_seconds=0,
        deadline_offset_seconds=30, scheduled_at=session.engine.now.replace(second=10),
        expected_revision=0, request_id='new-task'))
    tid = next(iter(session.engine.task_events.values())).task_id
    assert all(row['task_id'] != tid for row in late_risk.live_risk(session)['tasks'])
    session.advance(30, session.revision, 'release')
    assert any(row['task_id'] == tid for row in late_risk.live_risk(session)['tasks'])


def test_risk_api_and_model_failure_do_not_break_simulation(scorer, monkeypatch):
    registry = SessionRegistry(tiny_session)
    with TestClient(create_app(GeometryRouter(), Mock(), registry)) as client:
        created = client.post('/sandbox/sessions', json={'scenario_id': 'load_30', 'algorithm': 'greedy_fleet_v2', 'request_id': 'create'}).json()
        url = f"/sandbox/sessions/{created['id']}"
        result = client.get(url + '/risk')
        assert result.status_code == 200, result.text
        assert result.json()['revision'] == created['revision']
        assert result.json()['support_scope'] == 'original_commit_only'
        assert client.get('/sandbox/sessions/missing/risk').status_code == 404
        monkeypatch.setattr(late_risk.scorers, 'get', Mock(side_effect=ValueError('model unavailable')))
        assert client.get(url + '/risk').status_code == 503
        assert client.get(url).json() == created
