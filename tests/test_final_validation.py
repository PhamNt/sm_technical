"""Final-grid selection, exclusive execution, reuse and checkpoint semantics."""
import json
from unittest.mock import patch

import pytest

from ml.preprocess import ROOT, sha256
from simulation import validate_final_experiments as final
from simulation import validate_alns_multiseed as ms


def test_locked_full_matrix_and_historical_subset():
    exp = json.loads((ROOT / 'config/dispatch_experiments.json').read_text())
    cells = final.cells_for(exp)
    assert len(cells) == len(set(cells)) == 300
    assert set(ms.CELLS) <= set(cells)
    assert len(set(cells) - set(ms.CELLS)) == 252
    exp['traffic_seeds'] = [7301]
    with pytest.raises(AssertionError):
        final.cells_for(exp)


def test_exclusive_runner_lock_releases_on_exit(tmp_path):
    with final.exclusive_run(tmp_path):
        with pytest.raises(OSError):
            with final.exclusive_run(tmp_path):
                pytest.fail('Concurrent runner admitted')
    with final.exclusive_run(tmp_path):
        pass


def test_final_verify_reuses_48_without_optimizer_or_history_mutation(tmp_path):
    before = sha256(final.HISTORY / 'summary.json')
    with patch.object(final, 'ProcessPoolExecutor', side_effect=AssertionError('No workers during verification')):
        final.run(tmp_path, verify_only=True)
        first = json.loads((tmp_path / 'checkpoint.json').read_text())
        final.run(tmp_path, verify_only=True)
    assert json.loads((tmp_path / 'checkpoint.json').read_text()) == first
    assert sum(e['status'] == 'REUSED' for e in first['pairs'].values()) == 48
    assert sum(e['status'] == 'PENDING' for e in first['pairs'].values()) == 252
    assert sha256(final.HISTORY / 'summary.json') == before
    manifest_path = tmp_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['configuration']['max_iterations'] += 1
    ms.atomic_json(manifest_path, manifest)
    with pytest.raises(AssertionError, match='Resume manifest'):
        final.run(tmp_path, verify_only=True)


def test_export_keeps_failed_incomplete_and_pending_cells_visible(tmp_path):
    manifest = {'unit': True}
    checkpoint = {'status': 'PARTIAL', 'pairs': {str(i): {'status': status} for i, status in enumerate(('FAILED', 'INCOMPLETE', 'PENDING'))}}
    final.export(tmp_path, checkpoint, manifest)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['expected_pairs'] == 3 and summary['completed_pairs'] == 0
    assert summary['pair_statuses'] == {'FAILED': 1, 'INCOMPLETE': 1, 'PENDING': 1}
    assert not summary['full_300_pairs_run']
