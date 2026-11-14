"""Fixed repeated execution checks, separate from the 300 primary pairs.

python -m simulation.replay_final_validation
"""
import json

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation import validate_final_experiments as fv
from simulation import validate_alns_multiseed as ms
from simulation.validate_alns_experiments import check_run, compact, timed_run, traffic_probe

# Fixed before the new grid's outcomes: a known historical Greedy win,
# historical ALNS win, and the high-load extreme seed pair.
CELLS = ((60, 30, 11002, 7302), (180, 30, 11002, 7302), (180, 15, 11005, 7305))


def run(output=fv.OUTPUT):
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['status'] == 'PASS' and summary['completed_pairs'] == 300
    manifest = json.loads((output / 'manifest.json').read_text())
    ms.ensure_frozen(manifest['protected_sha256'])
    entries = {r['case_id']: r for r in summary['pairs']}
    graph = ox.load_graphml(ROOT / 'data/road/manhattan_working.graphml')
    target = output / 'replay_validation.json'
    result = json.loads(target.read_text()) if target.exists() else {'status': 'RUNNING', 'cells': {}, 'traffic_probes': {}}
    assert result.get('source_sha256', sha256(ROOT / 'simulation/replay_final_validation.py')) == sha256(ROOT / 'simulation/replay_final_validation.py')
    result['source_sha256'] = sha256(ROOT / 'simulation/replay_final_validation.py')
    result['timing_policy'] = 'Fresh service per pair; GA shared cache; repeated measurements excluded from primary benchmark metrics/digests.'
    for cell in CELLS:
        key = ms.cell_id(cell); entry = entries[key]
        assert sha256(ROOT / entry['path']) == entry['artifact_sha256']
        if key in result['cells']:
            assert result['cells'][key]['primary_sha256'] == entry['artifact_sha256']
            continue
        doc = json.loads((ROOT / entry['path']).read_text())
        scenario = ms.scenario_for(cell, manifest['configuration'])
        routing = RoutingService.from_artifacts(); checks = {}
        for name in ('greedy', 'alns'):
            print(json.dumps({'repeat_start': key, 'algorithm': name}), flush=True)
            again = timed_run(scenario, routing, graph, manifest['configuration'], name)
            check_run(again, scenario, manifest['configuration'])
            assert again['replay_sha256'] == doc[name]['replay_sha256'], 'Operational repeated-run mismatch'
            checks[name] = {'digest_identical': True, 'runtime_excluded_from_digest': True, 'repeat': compact(again)}
        result['cells'][key] = {'primary_sha256': entry['artifact_sha256'], 'outcome_alns': entry['alns_lexicographic_outcome'], 'checks': checks}
        ms.ensure_frozen(manifest['protected_sha256'])
        ms.atomic_json(target, result)
    for traffic in range(7301, 7306):
        scenario = ms.scenario_for((60, 30, 11001, traffic), manifest['configuration'])
        result['traffic_probes'][str(traffic)] = traffic_probe(graph, scenario)
    assert {'win', 'loss'} <= {v['outcome_alns'] for v in result['cells'].values()}
    result['status'] = 'PASS'
    ms.atomic_json(target, result)
    print(json.dumps({'repeated_pairs': len(result['cells']), 'traffic_seed_probes': len(result['traffic_probes']), 'status': 'PASS'}), flush=True)


if __name__ == '__main__':
    run()
