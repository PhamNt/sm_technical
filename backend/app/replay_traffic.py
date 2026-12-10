"""Verified reference V2 fields for cross-platform historical replay only.

libm log/cos/erf differ by a few ulps across Windows and Linux. Store the
reference persistent draws and hourly speed knots rather than resampling them.
The original V2 identity is recomputed and checked, never overwritten.
"""
import hashlib
import json
from functools import lru_cache

from ml.preprocess import ROOT, sha256
from simulation.calibrate_traffic_v2 import CALIBRATION_PATH
from simulation.traffic_v2 import IndependentTrafficV2

REFERENCE_PATH = ROOT / "data/deployment/replay_traffic_v2.json"
REFERENCE_SHA256 = "b4bb49f02e4f946ef8cdc5846c7ac32d9788c85f3523696f5d3b31bb55aadf93"


@lru_cache(maxsize=1)
def reference_fields():
    payload = REFERENCE_PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Replay traffic reference SHA256 mismatch")
    return json.loads(payload)


class ReferenceReplayTraffic(IndependentTrafficV2):
    def __init__(self, graph, seed):
        reference = reference_fields()
        if sha256(ROOT / "data/road/manhattan_working.graphml") != reference["graph_sha256"]:
            raise ValueError("Replay traffic graph SHA256 mismatch")
        if sha256(CALIBRATION_PATH) != reference["calibration_sha256"]:
            raise ValueError("Replay traffic calibration SHA256 mismatch")
        field = reference["seeds"][str(seed)]
        self._reference_edges = {tuple(e): (draw, knots) for e, draw, knots in field["edges"]}
        self._first_hour = reference["first_hour"]
        super().__init__(graph, CALIBRATION_PATH, seed)
        if self.realization_id != field["realization_id"]:
            raise ValueError("Replay reference realization differs from verified field")

    def _normal(self, name, *keys):
        if name != "persistent":
            raise ValueError("Reference replay cannot resample hourly innovations")
        return self._reference_edges[tuple(keys)][0]

    def _knot(self, edge, hour):
        knots = self._reference_edges[tuple(edge)][1]
        offset = hour - self._first_hour
        if not 0 <= offset < len(knots):
            raise ValueError("Replay time outside verified traffic reference")
        return knots[offset]
