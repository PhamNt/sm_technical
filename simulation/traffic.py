"""Independent synthetic speed field, shared by all strategies, never an ML fallback."""

import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from types import MappingProxyType
from zoneinfo import ZoneInfo

from simulation.domain import utc_time


class IndependentTraffic:
    def __init__(self, graph, bbox, config, seed):
        self._config = copy.deepcopy(config)
        self._seed = int(seed)
        self._bucket = float(config["bucket_seconds"])
        if self._bucket <= 0 or not math.isfinite(self._bucket):
            raise ValueError("Traffic bucket must be finite and positive")
        if self._bucket > 3600 or 3600 % self._bucket != 0:
            raise ValueError("Traffic buckets must divide a local hour")
        for name in ("peak_multiplier", "overnight_multiplier"):
            if not math.isfinite(config[name]) or config[name] <= 0:
                raise ValueError("Traffic time-of-day factors must be finite and positive")
        self._edges = {}
        for u, v, k, data in graph.edges(keys=True, data=True):
            classes = data["highway"] if isinstance(data["highway"], list) else [data["highway"]]
            base = min(float(config["reference_speed_kmh"][c]) for c in classes) / 3.6
            lon = (graph.nodes[u]["x"] + graph.nodes[v]["x"]) / 2
            lat = (graph.nodes[u]["y"] + graph.nodes[v]["y"]) / 2
            x = min(3, max(0, int((lon - bbox["west"]) / (bbox["east"] - bbox["west"]) * 4)))
            y = min(3, max(0, int((lat - bbox["south"]) / (bbox["north"] - bbox["south"]) * 4)))
            length = float(data["length"])
            if not math.isfinite(base) or base <= 0 or not math.isfinite(length) or length <= 0:
                raise ValueError("Invalid traffic edge/reference speed")
            self._edges[(int(u), int(v), int(k))] = (length, base, y * 4 + x)
        self._edges = MappingProxyType(self._edges)
        for name in ("zone_multiplier", "edge_multiplier", "bucket_multiplier"):
            low, high = config[name]
            if not 0 < low <= high or not math.isfinite(high):
                raise ValueError("Traffic multipliers must be positive finite ranges")
        if not 0 < config["minimum_speed_mps"] <= config["maximum_speed_mps"] or not math.isfinite(config["maximum_speed_mps"]):
            raise ValueError("Invalid synthetic speed bounds")
        self._realization_id = hashlib.sha256(json.dumps({"seed": self._seed, "config": self._config,
            "edges": [(list(edge), values) for edge, values in sorted(self._edges.items())]}, sort_keys=True).encode()).hexdigest()

    @property
    def seed(self):
        return self._seed

    @property
    def realization_id(self):
        return self._realization_id

    def length(self, edge):
        try:
            return self._edges[tuple(edge)][0]
        except KeyError as error:
            raise ValueError(f"Unknown execution edge {edge}") from error

    def _factor(self, name, *keys):
        digest = hashlib.sha256(json.dumps([self._seed, name, *keys], separators=(",", ":")).encode()).digest()
        unit = int.from_bytes(digest[:8], "big") / 2**64
        low, high = self._config[name]
        return low + (high - low) * unit

    def _speed(self, edge, timestamp):
        _, base, zone = self._edges[tuple(edge)]
        bucket = math.floor(timestamp / self._bucket)
        local = datetime.fromtimestamp(timestamp, timezone.utc).astimezone(ZoneInfo("America/New_York"))
        factor = self._config["peak_multiplier"] if local.weekday() < 5 and local.hour in self._config["weekday_peak_hours"] else self._config["overnight_multiplier"] if local.hour < 6 else 1.0
        speed = base * factor * self._factor("zone_multiplier", zone) * self._factor("edge_multiplier", *edge) * self._factor("bucket_multiplier", zone, bucket)
        return min(self._config["maximum_speed_mps"], max(self._config["minimum_speed_mps"], speed))

    def traverse_seconds(self, edge, departure):
        """Integrate the independent field across bucket boundaries (FIFO), not ETA noise."""
        timestamp = utc_time(departure).timestamp()
        remaining, elapsed = self.length(edge), 0.0
        while remaining > 1e-8:
            boundary = (math.floor(timestamp / self._bucket) + 1) * self._bucket
            seconds = boundary - timestamp
            speed = self._speed(edge, timestamp)
            if remaining <= speed * seconds:
                elapsed += remaining / speed
                break
            remaining -= speed * seconds
            elapsed += seconds
            timestamp = boundary
        return elapsed

    def distance_during(self, edge, departure, until):
        timestamp, end = utc_time(departure).timestamp(), utc_time(until).timestamp()
        if end < timestamp:
            raise ValueError("Execution interval cannot go backwards")
        travelled = 0.0
        while timestamp < end:
            boundary = min(end, (math.floor(timestamp / self._bucket) + 1) * self._bucket)
            travelled += self._speed(edge, timestamp) * (boundary - timestamp)
            timestamp = boundary
        return min(self.length(edge), travelled)
