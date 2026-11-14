"""Independent absolute-time speed/replay checks, outside all planner calls."""
import json
from datetime import timedelta

import osmnx as ox

from ml.preprocess import ROOT, sha256
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.run_greedy import make_traffic
from simulation.validate_alns_experiments import OUTPUT


def run():
    graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    left,info = make_traffic(graph,"v2",7301)
    right,other = make_traffic(graph,"v2",7301)
    assert info == other
    start = utc_time("2019-03-04 08:00:00")
    probes = [(edge,start+timedelta(seconds=t)) for edge in sorted(graph.edges(keys=True))[::41] for t in (0,3599,3600,14400,28799)]
    expected = {(edge,t):(left.speed_mps(edge,t),left.traverse_seconds(edge,t)) for edge,t in probes}
    for edge,t in reversed(probes):
        assert expected[edge,t] == (right.speed_mps(edge,t),right.traverse_seconds(edge,t))
        assert expected[edge,t][0] > 0
        later = t+timedelta(seconds=.1)
        assert t.timestamp()+expected[edge,t][1] <= later.timestamp()+right.traverse_seconds(edge,later)+1e-6
    regression = []
    for n,d in ((60,15),(140,30)):
        old = json.loads((ROOT/f"data/simulation/alns_online_v1/pilot_n{n}_d{d}_g11001_t7301.json").read_text())
        new = json.loads((OUTPUT/f"n{n}_d{d}.json").read_text())
        for name in ("greedy","alns"):
            assert old[name]["replay_sha256"] == new[name]["replay_sha256"]
            regression.append({"cell":[n,d],"algorithm":name,"same_as_previous_pilot":True,"digest":new[name]["replay_sha256"]})
    document = {"status":"PASS","traffic":info,"edge_time_probes":len(probes),"world_instances":2,
                "speed_and_traversal_identical_reverse_access_order":True,"fifo_checks":len(probes),
                "probe_rule":"sorted directed edges stride 41, offsets 0/3599/3600/14400/28799 seconds after local 08:00",
                "probe_sha256":replay_digest([[list(e),t.isoformat(),*expected[e,t]] for e,t in probes]),
                "previous_pilot_regression":regression,"source_sha256":sha256(ROOT/"cache/check_phase7_traffic_identity.py")}
    (OUTPUT/"traffic_identity_check.json").write_text(json.dumps(document,indent=2),encoding="utf-8")
    print(json.dumps(document,indent=2))


if __name__ == "__main__":
    run()
