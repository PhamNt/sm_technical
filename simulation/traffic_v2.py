"""Optional TRAIN-informed synthetic world. V1 and routing defaults remain separate.

Hourly quantile knots are random fields, not observed labels. Linear interpolation
is a continuity convention; Uber hourly means do not identify sub-hour dynamics.
"""

import copy
import hashlib
import json
import math
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from zoneinfo import ZoneInfo

import numpy as np

from simulation.calibrate_traffic_v2 import CALIBRATION_PATH
from simulation.domain import utc_time


class IndependentTrafficV2:
    def __init__(self, graph, calibration=CALIBRATION_PATH, seed=7301):
        if isinstance(calibration, (str, Path)):
            calibration = json.loads(Path(calibration).read_text(encoding="utf-8"))
        self._calibration = copy.deepcopy(calibration)
        self._seed = int(seed)
        self._clock = ZoneInfo(calibration["configuration"]["profile_clock"])
        self._probabilities = np.asarray(calibration["probabilities"], dtype=float)
        if not np.all(np.diff(self._probabilities) > 0):
            raise ValueError("Quantile probabilities must increase")
        self._profiles = {}
        for name, profiles in calibration["profiles"].items():
            self._profiles[name] = {}
            for key, profile in profiles.items():
                q = np.asarray(profile["quantiles_mps"], dtype=float)
                if len(q) != len(self._probabilities) or not np.isfinite(q).all() or np.any(q <= 0) or np.any(np.diff(q) < 0):
                    raise ValueError("Need finite positive monotone speed quantiles")
                self._profiles[name][key] = q
        self._weights = {}
        for name, moments in calibration["correlations"].items():
            alpha, rho = moments["persistent_fraction"], moments["hourly_residual_rho"]
            if not 0 <= alpha < 1 or not 0 <= rho < 1:
                raise ValueError("Invalid correlation parameters")
            weights = [rho ** j for j in range(calibration["configuration"]["kernel_hours"])]
            if not weights:
                raise ValueError("Empty hourly kernel")
            norm = math.sqrt(math.fsum(w * w for w in weights))
            self._weights[name] = (math.sqrt(alpha), math.sqrt(1 - alpha), tuple(w / norm for w in weights))
        edges = {}
        for u, v, key, data in graph.edges(keys=True, data=True):
            classes = data["highway"] if isinstance(data["highway"], list) else [data["highway"]]
            # A composite OSM edge uses a fixed class, rather than discontinuously
            # changing classes with each random draw. This is a modeling assumption.
            name = min(classes, key=lambda c: calibration["reference_speeds"][c]["reference_speed_mps"])
            edge = (int(u), int(v), int(key))
            length = float(data["length"])
            if not math.isfinite(length) or length <= 0:
                raise ValueError("Invalid edge length")
            edges[edge] = (length, name, self._normal("persistent", *edge))
        self._edges = MappingProxyType(edges)
        self._cache = OrderedDict()
        self._cache_size = int(calibration["configuration"]["knot_cache_size"])
        if self._cache_size <= 0:
            raise ValueError("Need positive knot cache size")
        identity = {"calibration": self._calibration, "seed": self._seed,
                    "edges": [(list(e), v) for e, v in sorted(edges.items())]}
        self._realization_id = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @property
    def seed(self):
        return self._seed

    @property
    def realization_id(self):
        return self._realization_id

    def _normal(self, name, *keys):
        digest = hashlib.sha256(json.dumps([self._seed, name, *keys], separators=(",", ":")).encode()).digest()
        a = (int.from_bytes(digest[:8], "big") + .5) / 2**64
        b = (int.from_bytes(digest[8:16], "big") + .5) / 2**64
        # Floating point rounding can make a == 1, which safely yields zero.
        return math.sqrt(-2 * math.log(a)) * math.cos(2 * math.pi * b)

    def length(self, edge):
        try:
            return self._edges[tuple(edge)][0]
        except KeyError as error:
            raise ValueError(f"Unknown execution edge {edge}") from error

    def _knot(self, edge, hour):
        key = (edge, hour)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        self.length(edge)
        _, name, persistent = self._edges[edge]
        a, b, weights = self._weights[name]
        innovation = math.fsum(w * self._normal("hourly", *edge, hour - j) for j, w in enumerate(weights))
        latent = a * persistent + b * innovation
        probability = .5 * (1 + math.erf(latent / math.sqrt(2)))
        local = datetime.fromtimestamp(hour * 3600 + 1800, timezone.utc).astimezone(self._clock)
        profile = self._profiles[name][f"{'weekday' if local.weekday() < 5 else 'weekend'}:{local.hour}"]
        speed = float(np.interp(probability, self._probabilities, profile))
        self._cache[key] = speed
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return speed

    def _piece(self, edge, timestamp):
        hour = math.floor((timestamp - 1800) / 3600)
        start = hour * 3600 + 1800
        left, right = self._knot(edge, hour), self._knot(edge, hour + 1)
        slope = (right - left) / 3600
        return left + slope * (timestamp - start), slope, start + 3600

    def speed_mps(self, edge, departure):
        return self._piece(tuple(edge), utc_time(departure).timestamp())[0]

    def traverse_seconds(self, edge, departure):
        edge = tuple(edge)
        timestamp = utc_time(departure).timestamp()
        remaining, elapsed = self.length(edge), 0.
        while remaining > 0:
            speed, slope, boundary = self._piece(edge, timestamp)
            span = boundary - timestamp
            capacity = speed * span + .5 * slope * span * span
            if remaining <= capacity:
                # Stable positive root of integral v(t)dt = remaining, also at slope=0.
                return elapsed + 2 * remaining / (speed + math.sqrt(max(0., speed * speed + 2 * slope * remaining)))
            remaining -= capacity
            elapsed += span
            timestamp = boundary
        return elapsed

    def _distance(self, edge, timestamp, end):
        if end < timestamp:
            raise ValueError("Execution interval cannot go backwards")
        distance = 0.
        while timestamp < end:
            speed, slope, boundary = self._piece(edge, timestamp)
            span = min(end, boundary) - timestamp
            distance += speed * span + .5 * slope * span * span
            timestamp = min(end, boundary)
        return distance

    def distance_during(self, edge, departure, until):
        edge = tuple(edge)
        return min(self.length(edge), self._distance(edge, utc_time(departure).timestamp(), utc_time(until).timestamp()))

    def mean_speed_mps(self, edge, departure, seconds=3600):
        """Uncapped field integral for distribution checks, not edge execution."""
        if seconds <= 0 or not math.isfinite(seconds):
            raise ValueError("Need positive finite averaging interval")
        start = utc_time(departure).timestamp()
        return self._distance(tuple(edge), start, start + seconds) / seconds
