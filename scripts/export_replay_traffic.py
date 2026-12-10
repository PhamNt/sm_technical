"""Export replay-only V2 fields on the platform that produced verified runs.

Run: python -m scripts.export_replay_traffic
Refuses export if the original realization IDs cannot be reproduced.
Never edits experimental artifacts or the live simulation world.
"""
import hashlib
import json
import math
from datetime import datetime

import osmnx as ox

from ml.preprocess import ROOT, sha256
from simulation.run_greedy import make_traffic


def main():
    base = ROOT / "data/simulation/final_validation"
    summary = json.loads((base / "summary.json").read_text())
    graph_path = ROOT / "data/road/manhattan_working.graphml"
    graph = ox.load_graphml(graph_path)
    # Include historical replay dates as well as the final catalog.
    rows = summary["pairs"] + json.loads(
        (ROOT / "data/simulation/phase7_multiseed/summary.json").read_text())["pairs"]
    scenarios = [json.loads((ROOT / r["path"]).read_text())["scenario"] for r in rows]
    first = min(datetime.fromisoformat(s["start_time"]).timestamp() for s in scenarios)
    last = max(datetime.fromisoformat(s["horizon"]).timestamp() for s in scenarios)
    low, high = math.floor((first - 1800) / 3600), math.floor((last - 1800) / 3600) + 1
    output = {"graph_sha256": sha256(graph_path), "first_hour": low, "last_hour": high, "seeds": {}}
    for seed in sorted({r["traffic_seed"] for r in rows}):
        world, provenance = make_traffic(graph, "v2", seed)
        assert all(r["traffic"]["realization_id"] == world.realization_id
                   for r in rows if r["traffic_seed"] == seed), "Export on the original reference platform"
        output["calibration_sha256"] = provenance["calibration_sha256"]
        output["seeds"][str(seed)] = {
            "realization_id": world.realization_id,
            "edges": [[list(e), v[2], [world._knot(e, h) for h in range(low, high + 1)]]
                      for e, v in sorted(world._edges.items())],
        }
    payload = json.dumps(output, separators=(",", ":"), allow_nan=False).encode()
    target = ROOT / "data/deployment/replay_traffic_v2.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    print("SHA256:", hashlib.sha256(payload).hexdigest(), "bytes:", len(payload), flush=True)


if __name__ == "__main__":
    main()
