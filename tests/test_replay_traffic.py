"""Reference fields must survive different platform math implementations."""
from unittest.mock import patch

import osmnx as ox
import pytest

from backend.app.replay_traffic import ReferenceReplayTraffic, reference_fields
from ml.preprocess import ROOT


@pytest.fixture(scope="module")
def graph():
    return ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")


@pytest.mark.parametrize("seed", [7301, 7302, 7303, 7304, 7305])
def test_reference_preserves_original_identity_without_platform_cos(graph, seed):
    field = reference_fields()
    # Linux cos differs from the Windows reference by ulps. No resampling is
    # allowed: a different implementation must not affect identity or knots.
    with patch("simulation.traffic_v2.math.cos", side_effect=AssertionError("resampled")):
        world = ReferenceReplayTraffic(graph, seed)
        assert world.realization_id == field["seeds"][str(seed)]["realization_id"]
        for edge, _, knots in field["seeds"][str(seed)]["edges"]:
            assert world._knot(tuple(edge), field["first_hour"]) == knots[0]
            assert world._knot(tuple(edge), field["last_hour"]) == knots[-1]
    edge = next(iter(world._edges))
    with pytest.raises(ValueError, match="outside verified"):
        world._knot(edge, field["first_hour"] - 1)


def test_reference_rejects_corrupt_payload(monkeypatch):
    from backend.app import replay_traffic
    reference_fields.cache_clear()
    monkeypatch.setattr(replay_traffic, "REFERENCE_SHA256", "corrupt")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        reference_fields()
    reference_fields.cache_clear()
