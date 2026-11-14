"""Locked 300-pair final validation; historical artifacts are read-only.

python -m simulation.validate_final_experiments --verify-only
python -m simulation.validate_final_experiments
"""
import argparse
import json
import os
import shutil
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation import run_alns as ar
from simulation import validate_alns_multiseed as ms
from simulation.checks import replay_digest
from simulation.run_greedy import make_traffic

OUTPUT = ROOT / 'data/simulation/final_validation'
HISTORY = ROOT / 'data/simulation/phase7_multiseed'
WORKERS = 2


def cells_for(experiment):
    assert experiment['additional_workloads'] == [60, 100, 140, 180]
    assert experiment['ready_to_deadline_minutes'] == [15, 30, 60]
    assert experiment['task_generation_seeds'] == list(range(11001, 11006))
    assert experiment['traffic_seeds'] == list(range(7301, 7306))
    return tuple((n, d, g, t) for n in experiment['additional_workloads']
                 for d in experiment['ready_to_deadline_minutes']
                 for g in experiment['task_generation_seeds'] for t in experiment['traffic_seeds'])


@contextmanager
def exclusive_run(output):
    # OS-owned lock is released on process exit, including interrupted runs.
    with (output / '.run.lock').open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def export(output, checkpoint, manifest):
    entries = checkpoint['pairs']
    rows = ms.flat_rows(entries)
    if rows:
        import csv
        target = output / 'pairs.csv'
        temporary = target.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader(); writer.writerows(rows)
        temporary.replace(target)
    complete = sum(e['status'] in ('REUSED', 'COMPLETED') for e in entries.values())
    summary = {
        'status': checkpoint['status'], 'completed_pairs': complete, 'expected_pairs': len(entries),
        'historical_reused': sum(e['status'] == 'REUSED' for e in entries.values()),
        'new_completed': sum(e['status'] == 'COMPLETED' for e in entries.values()),
        'pair_statuses': dict(Counter(e['status'] for e in entries.values())),
        'outcomes': dict(Counter(r['alns_lexicographic_outcome'] for r in rows)),
        'pairs': [{'case_id': k, **e['row'], 'origin': e['origin'], 'path': e['path'],
                   'artifact_sha256': e['sha256']} for k, e in entries.items() if e['status'] in ('REUSED', 'COMPLETED')],
        'manifest_id': replay_digest(manifest), 'full_300_pairs_run': complete == 300,
        'statistical_scope': 'Crossed five demand and five traffic seeds; shared workload prefixes and worlds. Cases are correlated, not 300 independent samples.',
    }
    ms.atomic_json(output / 'checkpoint.json', checkpoint)
    ms.atomic_json(output / 'summary.json', summary)


def prepare(output):
    configuration = json.loads(ar.CONFIG.read_text())
    experiment = json.loads((ROOT / 'config/dispatch_experiments.json').read_text())
    cells = cells_for(experiment)
    assert configuration['search_seed'] == 9101
    history = json.loads((HISTORY / 'summary.json').read_text())
    verification = json.loads((HISTORY / 'verification.json').read_text())
    assert history['status'] == verification['status'] == 'PASS'
    assert history['completed_pairs'] == 48
    protected = json.loads((HISTORY / 'manifest.json').read_text())['protected_sha256']
    protected = {**protected, **{(HISTORY / p).relative_to(ROOT).as_posix(): h for p, h in verification['output_sha256'].items()},
                 (HISTORY / 'verification.json').relative_to(ROOT).as_posix(): sha256(HISTORY / 'verification.json')}
    ms.ensure_frozen(protected)
    manifest = {
        'version': 'final_300_v1', 'cells': [list(c) for c in cells], 'configuration': configuration,
        'workers': WORKERS, 'protected_sha256': protected,
        'runner_sha256': sha256(ROOT / 'simulation/validate_final_experiments.py'),
        'runtime_policy': '48 verified historical pairs reused unchanged. New pairs: two process-isolated workers, fresh RoutingService per pair, shared Greedy then ALNS cache within pair. Timings descriptive; inherited serial GA/AG controls are reported separately, no pooled controlled speedup claim.',
        'resource_policy': 'At most two active pairs; checkpoint after each completion; stop submissions on first failure. No automatic retry of failed correctness checks.',
    }
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Resume manifest/config/source mismatch'
    else:
        ms.atomic_json(manifest_path, manifest)
    mid = replay_digest(manifest)
    target = output / 'checkpoint.json'
    checkpoint = json.loads(target.read_text()) if target.exists() else {
        'manifest_id': mid, 'status': 'PREPARED', 'pairs': {ms.cell_id(c): {'status': 'PENDING', 'attempts': 0} for c in cells}}
    assert checkpoint['manifest_id'] == mid
    assert set(checkpoint['pairs']) == {ms.cell_id(c) for c in cells}
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    worlds = {t: make_traffic(graph, 'v2', t)[1] for t in experiment['traffic_seeds']}
    historical_rows = {r['case_id']: r for r in history['pairs']}
    for cell in cells:
        key = ms.cell_id(cell); old = checkpoint['pairs'][key]
        historical = historical_rows.get(key)
        path = ROOT / historical['path'] if historical else output / 'pairs' / (key + '.json')
        if not path.exists():
            assert old['status'] not in ('REUSED', 'COMPLETED'), 'Completed artifact disappeared'
            if old['status'] == 'RUNNING':
                old.update(status='INCOMPLETE', reason='Interrupted invocation without a completed artifact')
            continue
        digest = sha256(path)
        if historical:
            assert digest == historical['artifact_sha256'], 'Historical artifact hash mismatch'
        if old.get('sha256'):
            assert digest == old['sha256'], 'Previously completed artifact changed'
        doc = json.loads(path.read_text())
        ms.check_document(doc, cell, configuration, routing.model_sha256, routing.graph_sha256, worlds[cell[-1]])
        if not historical:
            assert doc['manifest_id'] == mid
        checkpoint['pairs'][key] = {
            'status': 'REUSED' if historical else 'COMPLETED', 'origin': 'historical_48' if historical else 'final_new',
            'path': path.relative_to(ROOT).as_posix(), 'sha256': digest, 'row': doc['summary'], 'attempts': old['attempts']}
    export(output, checkpoint, manifest)
    return cells, configuration, manifest, checkpoint


def run(output=OUTPUT, verify_only=False):
    for sub in ('pairs', 'progress'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    with exclusive_run(output):
        cells, configuration, manifest, checkpoint = prepare(output)
        pending = [c for c in cells if checkpoint['pairs'][ms.cell_id(c)]['status'] not in ('REUSED', 'COMPLETED')]
        print(json.dumps({'verified_completed': len(cells) - len(pending), 'pending': len(pending), 'verify_only': verify_only}), flush=True)
        if verify_only:
            return
        assert not any(e['status'] == 'FAILED' for e in checkpoint['pairs'].values()), 'Failed case requires review; refusing silent retry'
        assert shutil.disk_usage(output).free > 3_000_000_000, 'Insufficient disk space'
        checkpoint['status'] = 'RUNNING'; export(output, checkpoint, manifest)
        mid = replay_digest(manifest)
        try:
            with ProcessPoolExecutor(max_workers=WORKERS) as pool:
                active = {}; remaining = iter(pending)
                def submit(cell):
                    entry = checkpoint['pairs'][ms.cell_id(cell)]
                    assert not (output / 'pairs' / (ms.cell_id(cell) + '.json')).exists()
                    entry.update(status='RUNNING', attempts=entry['attempts'] + 1)
                    export(output, checkpoint, manifest)
                    active[pool.submit(ms.worker_pair, cell, configuration, str(output), mid)] = cell
                    print(json.dumps({'starting': list(cell)}), flush=True)
                for _ in range(min(WORKERS, len(pending))):
                    submit(next(remaining))
                while active:
                    done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                    if not done:
                        print(json.dumps({'heartbeat_active': [list(c) for c in active.values()]}), flush=True)
                        continue
                    for future in done:
                        cell = active.pop(future); key = ms.cell_id(cell)
                        try:
                            result = future.result()
                            ms.ensure_frozen(manifest['protected_sha256'])
                            checkpoint['pairs'][key].update(status='COMPLETED', origin='final_new', **result)
                        except BaseException as error:
                            checkpoint['pairs'][key].update(status='FAILED', error=repr(error))
                            checkpoint['status'] = 'PARTIAL'
                            export(output, checkpoint, manifest)
                            for other in active:
                                other.cancel()
                            raise
                        export(output, checkpoint, manifest)
                        print(json.dumps({'completed': key, 'outcome': result['row']['alns_lexicographic_outcome'],
                                          'completed_count': sum(e['status'] in ('REUSED', 'COMPLETED') for e in checkpoint['pairs'].values())}), flush=True)
                    for _ in done:
                        cell = next(remaining, None)
                        if cell is not None:
                            submit(cell)
            ms.ensure_frozen(manifest['protected_sha256'])
            checkpoint['status'] = 'PASS'
            export(output, checkpoint, manifest)
            print(json.dumps({'status': 'PASS', 'pairs': 300}), flush=True)
        except BaseException as error:
            checkpoint['status'] = 'PARTIAL'
            checkpoint['interruption'] = {'utc': datetime.now(timezone.utc).isoformat(), 'error': repr(error)}
            export(output, checkpoint, manifest)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    run(verify_only=args.verify_only)
