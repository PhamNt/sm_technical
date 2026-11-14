import copy
import json
from datetime import timedelta

import numpy as np
import osmnx as ox
import pandas as pd
import pytest

from ml.preprocess import ROOT
from simulation.calibrate_traffic_v2 import CALIBRATION_PATH, CONFIG_PATH, fit_calibration, load_train, prepare_train
from simulation.checks import replay_digest
from simulation.checks_traffic_v2 import run_engine
from simulation.domain import utc_time
from simulation.traffic_v2 import IndependentTrafficV2


@pytest.fixture(scope="module")
def inputs():
    return load_train()


@pytest.fixture(scope="module")
def calibration():
    return json.loads(CALIBRATION_PATH.read_text())


@pytest.fixture(scope="module")
def graph():
    return ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")


def test_calibration_ignores_poisoned_validation_and_test(inputs, calibration):
    obs, edges, mapping = inputs
    config = json.loads(CONFIG_PATH.read_text())
    prior = json.loads((ROOT / "config/simulation.json").read_text())["traffic"]["reference_speed_kmh"]
    poison = pd.concat([obs.iloc[:1].copy(), obs.iloc[:1].copy()], ignore_index=True)
    poison["temporal_split"] = ["val", "test"]
    poison["observed_speed_mps"] = [np.nan, 1e12]
    poison["label_source"] = "forbidden_prediction"
    fitted = fit_calibration(pd.concat([obs, poison], ignore_index=True), edges, mapping, config, prior)
    for key in fitted:
        assert fitted[key] == calibration[key]


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf])
def test_invalid_train_labels_rejected(inputs, bad):
    obs, edges, mapping = inputs
    obs = obs.iloc[:1].copy()
    obs.loc[obs.index[0], "observed_speed_mps"] = bad
    with pytest.raises(ValueError, match="positive finite"):
        prepare_train(obs, edges, mapping)


def test_unapproved_mapping_rejected(inputs):
    obs, edges, mapping = inputs
    mapping = mapping.copy()
    mapping["approved"] = False
    with pytest.raises(ValueError, match="unverified mapping"):
        prepare_train(obs.iloc[:1], edges, mapping)


def test_assumptions_are_explicit(calibration):
    assert set(calibration["assumed_classes"]) == {"living_street", "motorway", "primary_link", "secondary_link", "tertiary_link", "trunk_link"}
    for name in calibration["assumed_classes"]:
        assert calibration["reference_speeds"][name]["observations"] == 0
        assert all(not p["empirical_for_this_class"] for p in calibration["profiles"][name].values())
    assert calibration["reference_speeds"]["motorway_link"]["edges"] == 2


def test_order_independence_eviction_and_seed(graph, calibration):
    small = copy.deepcopy(calibration)
    small["configuration"]["knot_cache_size"] = 1
    a = IndependentTrafficV2(graph, small, 7301)
    b = IndependentTrafficV2(graph, small, 7301)
    c = IndependentTrafficV2(graph, small, 7302)
    edge = next(iter(graph.edges(keys=True)))
    start = utc_time("2019-03-04 08:00:00")
    dates = [start + timedelta(hours=i) for i in range(10)]
    expected = [a.traverse_seconds(edge, t) for t in dates]
    assert expected == [b.traverse_seconds(edge, t) for t in dates[::-1]][::-1]
    assert expected == [a.traverse_seconds(edge, t) for t in dates]
    assert a.realization_id == b.realization_id != c.realization_id
    assert expected != [c.traverse_seconds(edge, t) for t in dates]


def test_exact_integral_positive_continuity_fifo_and_dst(graph, calibration):
    world = IndependentTrafficV2(graph, calibration)
    # Hourly centers, class-profile transitions, spring gap, fall repeated hour.
    dates = ["2019-03-04 08:30:00", "2019-03-09 00:00:00", "2019-03-10T07:00:00+00:00", "2019-11-03T06:00:00+00:00"]
    for edge in list(graph.edges(keys=True))[::53]:
        for text in dates:
            center = utc_time(text)
            arrivals = []
            for offset in (-2., -.001, 0., .001, 2.):
                start = center + timedelta(seconds=offset)
                duration = world.traverse_seconds(edge, start)
                assert duration > 0 and world.speed_mps(edge, start) > 0
                assert world.distance_during(edge, start, start + timedelta(seconds=duration)) == pytest.approx(world.length(edge), abs=1e-4)
                arrivals.append(offset + duration)
            assert np.diff(arrivals).min() >= -1e-6
            assert abs(world.speed_mps(edge, center - timedelta(microseconds=1)) - world.speed_mps(edge, center + timedelta(microseconds=1))) < 1e-5
            left = world._knot(edge, int(center.timestamp() // 3600))
            assert left > 0
    edge = next(iter(graph.edges(keys=True)))
    with pytest.raises(ValueError):
        world.speed_mps(edge, "2019-03-10 02:30:00")
    with pytest.raises(ValueError):
        world.distance_during(edge, utc_time("2019-03-04 09:00:00"), utc_time("2019-03-04 08:00:00"))


def test_multi_hour_traversal_analytic_integral(graph, calibration):
    # Long unit-test edge forces integration across multiple knots.
    tiny = graph.edge_subgraph([next(iter(graph.edges(keys=True)))]).copy()
    edge = next(iter(tiny.edges(keys=True)))
    tiny.edges[edge]["length"] = 100000.
    world = IndependentTrafficV2(tiny, calibration)
    start = utc_time("2019-03-04 08:29:00")
    duration = world.traverse_seconds(edge, start)
    assert duration > 3600
    assert world.distance_during(edge, start, start + timedelta(seconds=duration)) == pytest.approx(100000., abs=1e-4)
    half = start + timedelta(seconds=duration / 2)
    assert 0 < world.distance_during(edge, start, half) < 100000
    # Independent numerical integration across the same interval, including knots.
    offsets = np.linspace(0., duration, 4001)
    samples = [world.speed_mps(edge, start + timedelta(seconds=float(t))) for t in offsets]
    assert np.trapezoid(samples, offsets) == pytest.approx(100000., abs=.1)


def test_reject_nonpositive_quantiles(graph, calibration):
    invalid = copy.deepcopy(calibration)
    invalid["profiles"]["primary"]["weekday:0"]["quantiles_mps"][0] = 0
    with pytest.raises(ValueError, match="positive monotone"):
        IndependentTrafficV2(graph, invalid)


def test_real_engine_replay_without_changing_scenario_or_routing(graph, calibration):
    from backend.routing.service import RoutingService
    routing = RoutingService.from_artifacts()
    first, second = run_engine(graph, calibration, routing), run_engine(graph, calibration, routing)
    assert replay_digest(first) == replay_digest(second)
    assert first["kpi"]["finished"] and first["kpi"]["completed_tasks"] == 4
    assert first["kpi"]["completed_trips"] == 3
