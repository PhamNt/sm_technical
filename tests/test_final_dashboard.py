"""Read-only promotion of fully verified final experiments; never partial runs."""
import json

import pytest

from backend.app.replay import ArtifactRepository
from ml.preprocess import sha256
from ml.preprocess import ROOT


def test_partial_final_benchmark_does_not_replace_verified_history(tmp_path):
    directory = tmp_path / 'data/simulation/final_validation'
    directory.mkdir(parents=True)
    (directory / 'summary.json').write_text(json.dumps({'status': 'RUNNING', 'completed_pairs': 50}))
    repo = ArtifactRepository(object(), tmp_path)
    assert repo.expected_pairs == 48 and repo.directory.name == 'phase7_multiseed'


def test_verified_final_catalog_is_promoted_and_hash_checked(tmp_path):
    directory = tmp_path / 'data/simulation/final_validation'
    directory.mkdir(parents=True)
    (directory / 'summary.json').write_text(json.dumps({'status': 'PASS', 'completed_pairs': 300, 'pairs': [{'case_id': str(i)} for i in range(300)]}))
    (directory / 'manifest.json').write_text(json.dumps({'protected_sha256': {}}))
    verification = {'status': 'PASS', 'output_sha256': {name: sha256(directory / name) for name in ('summary.json', 'manifest.json')}}
    (directory / 'verification.json').write_text(json.dumps(verification))
    repo = ArtifactRepository(object(), tmp_path)
    assert repo.expected_pairs == len(repo.catalog()) == 300
    assert ArtifactRepository(object(), tmp_path, dataset='historical').expected_pairs == 48
    (directory / 'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        ArtifactRepository(object(), tmp_path).catalog()


@pytest.mark.skipif(not (ROOT / 'data/simulation/final_validation/verification.json').exists(), reason='Final 300-pair verification not published yet')
def test_actual_final_catalog_comparison_experiments_and_new_seed_replay():
    import time
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from backend.app.main import create_app
    base = ROOT / 'data/simulation/final_validation'
    source = json.loads((base / 'summary.json').read_text())
    assert source['status'] == 'PASS' and source['completed_pairs'] == 300
    with patch('simulation.run_alns.run_alns', side_effect=AssertionError('Read-only API cannot run optimizer')):
        with TestClient(create_app()) as client:
            scenarios = client.get('/dashboard/scenarios').json()['scenarios']
            assert len(scenarios) == len({s['scenario_id'] for s in scenarios}) == 300
            assert {s['demand_seed'] for s in scenarios} == set(range(11001, 11006))
            assert {s['traffic_seed'] for s in scenarios} == set(range(7301, 7306))
            experiments = client.get('/dashboard/experiments').json()
            assert experiments['case_count'] == 300
            assert [experiments[k] for k in ('wins', 'ties', 'losses')] == [source['outcomes'].get(k, 0) for k in ('win', 'tie', 'loss')]
            key = 'n180_d15_g11005_t7305'
            pair = client.get('/dashboard/comparisons/' + key).json()
            assert pair['comparable'] and len(pair['results']) == 2
            assert len(client.get('/dashboard/graph').json()['features']) == 1068
            response = client.post('/dashboard/replays', json={'scenario_id': key, 'algorithm': 'alns_online_v1'})
            assert response.status_code == 202
            replay_id = response.json()['replay_id']
            deadline = time.monotonic() + 30
            while client.get('/dashboard/replays/' + replay_id).json()['status'] != 'ready':
                assert time.monotonic() < deadline
                time.sleep(.05)
            horizon = pair['results'][1]['horizon']
            snapshot = client.get('/dashboard/replays/' + replay_id + '/snapshot', params={'at': horizon})
            assert snapshot.status_code == 200
            assert snapshot.json()['metrics']['pickup_completed_tasks'] == pair['results'][1]['metrics']['pickup_completed_tasks']
