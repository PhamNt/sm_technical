import json
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import LineString, shape

from backend.app.main import create_app
from backend.routing.astar import Router
from backend.routing.fastest import WEIGHT
from backend.routing.graph import edge_geometry
from backend.routing.locations import LOCATION_PATH, generate_locations
from backend.routing.service import LocationNotFound, RoutingService, SnapshotError
from ml.edge_speed import MPH_TO_MPS
from ml.preprocess import ROOT, sha256


@pytest.fixture(scope="session")
def routing_service():
    return RoutingService.from_artifacts()


@pytest.fixture
def fixture_service():
    # Test-only graph fixture; never used as real data or model ground truth.
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    for node, x, y in ((1, -73.99, 40.75), (2, -73.989, 40.751), (3, -73.988, 40.75)):
        graph.add_node(node, x=x, y=y)
    definitions = [(1, 3, 0, 200., 100.), (1, 2, 0, 150., 20.), (1, 2, 7, 180., 8.), (2, 3, 0, 150., 10.)]
    features, costs = [], {}
    for u, v, k, length, seconds in definitions:
        start = (graph.nodes[u]["x"], graph.nodes[u]["y"])
        end = (graph.nodes[v]["x"], graph.nodes[v]["y"])
        coords = [start, end]
        if k == 7:
            coords.insert(1, (-73.9895, 40.7506))
        graph.add_edge(u, v, key=k, length=length, oneway=True, geometry=LineString(coords))
        edge_id = f"{u}:{v}:{k}"
        features.append({"u": u, "v": v, "key": k, "edge_id": edge_id, "length_m": length})
        costs[edge_id] = seconds
    class Predictor:
        names = ["length_m"]
        metadata = {"model_sha256": "fixture_model", "temporal_training_calendar_range": ["2019-03-01", "2019-03-07 23:00:00"]}
        calls = 0
        def predict_batch(self, edges, time):
            self.calls += 1
            return pd.DataFrame([{"edge_id": r.edge_id, "predicted_speed_mph": r.length_m / (costs[r.edge_id] * MPH_TO_MPS),
                                  "predicted_travel_time_seconds": costs[r.edge_id], "ood_flags": ["fixture_support_flag"] if r.key == 7 else []}
                                 for r in edges.itertuples()]).sample(frac=1, random_state=42).reset_index(drop=True)
    return RoutingService(graph, pd.DataFrame(features).sample(frac=1, random_state=42), Predictor(), [], "fixture_graph", "fixture_features")


def test_real_identity_mapping_and_speed_time_units(routing_service):
    snapshot = routing_service.snapshot("2019-03-04 08:00:00")
    graph = snapshot.graph
    assert graph.number_of_edges() == 1068
    assert set(graph.edges(keys=True)) == set(routing_service._graph.edges(keys=True))
    raw = routing_service.predictor.predict_batch(routing_service._features.sample(frac=1, random_state=8), "2019-03-04 08:00:00").set_index("edge_id")
    for u, v, key, data in graph.edges(keys=True, data=True):
        assert np.isfinite(data[WEIGHT]) and data[WEIGHT] > 0
        assert data[WEIGHT] == pytest.approx(data["length"] / (data["predicted_speed_mph"] * MPH_TO_MPS))
        assert data["predicted_speed_mph"] == raw.loc[f"{u}:{v}:{key}", "predicted_speed_mph"]


def test_longer_but_faster_parallel_directed_fixture(fixture_service):
    snapshot = fixture_service.snapshot("2019-03-04 08:00:00")
    fast = snapshot.route(1, 3)
    distance = Router(fixture_service._graph).route(1, 3)
    assert distance.nodes == [1, 3] and distance.distance_m == 200
    assert fast.nodes == [1, 2, 3] and fast.edges == [(1, 2, 7), (2, 3, 0)]
    assert fast.road_distance_m == 330 and fast.predicted_travel_time_seconds == pytest.approx(18)
    assert snapshot.warning_summary(fast.edges)["flagged_edge_count"] == 1
    assert snapshot.warning_summary(fast.edges)["flag_counts"] == {"fixture_support_flag": 1}
    with pytest.raises(nx.NetworkXNoPath):
        snapshot.route(3, 1)
    with pytest.raises(nx.NodeNotFound):
        snapshot.route(99, 1)
    with pytest.raises(nx.NetworkXError, match="does not exist"):
        snapshot.edge(1, 2, 999)


def test_route_sums_geometry_and_same_node(routing_service):
    snapshot = routing_service.snapshot("2019-03-04 08:00:00")
    route = routing_service.route("depot", "shop_01", "2019-03-04 08:00:00")
    edges = [tuple(e) for e in route["directed_edge_keys"]]
    assert route["predicted_travel_time_seconds"] == pytest.approx(sum(snapshot.edge(*e)[WEIGHT] for e in edges))
    assert route["road_distance_m"] == pytest.approx(sum(snapshot.edge(*e)["length"] for e in edges))
    coords = []
    for (u, v), edge in zip(zip(route["road_nodes"], route["road_nodes"][1:]), edges):
        assert edge[:2] == (u, v)
        segment = list(edge_geometry(snapshot.graph, *edge).coords)
        coords.extend(segment[1:] if coords else segment)
    assert list(shape(route["geometry"]).coords) == coords
    assert shape(route["geometry"]).is_valid
    zero = routing_service.route("depot", "depot", "2019-03-04 08:00:00")
    assert zero["road_distance_m"] == zero["predicted_travel_time_seconds"] == 0
    assert zero["directed_edge_keys"] == [] and zero["geometry"]["type"] == "Point"


def test_dijkstra_same_snapshot_pairwise_consistency(routing_service):
    snapshot = routing_service.snapshot("2019-03-04 08:00:00")
    ids = [r["id"] for r in routing_service.list_locations() if r["type"] == "shop"]
    matrix = routing_service.pairwise(ids, "2019-03-04 08:00:00")
    assert matrix["snapshot_id"] == snapshot.snapshot_id
    for i, source in enumerate(ids):
        u = routing_service.location(source)["road_node_id"]
        for j, target in enumerate(ids):
            v = routing_service.location(target)["road_node_id"]
            expected = nx.dijkstra_path_length(snapshot.graph, u, v, weight=WEIGHT)
            assert matrix["predicted_travel_time_seconds"][i][j] == pytest.approx(expected, abs=1e-8)
    single = routing_service.route(ids[0], ids[-1], "2019-03-04 08:00:00")
    assert matrix["predicted_travel_time_seconds"][0][-1] == single["predicted_travel_time_seconds"]


def test_snapshot_cache_feature_equivalence_and_warning_identity(routing_service):
    service = routing_service
    with patch.object(service.predictor, "predict_batch", wraps=service.predictor.predict_batch) as predict:
        first = service.snapshot("2019-03-05 09:00:00")
        assert first is service.snapshot("2019-03-05T14:00:00Z")
        assert first is service.snapshot("2019-03-05 09:00:45")
        assert service.snapshot("2019-03-05 09:01:00").snapshot_id != first.snapshot_id
        assert predict.call_count == 2
        different_calendar_support = service.snapshot("2026-11-10 09:00:00")  # Same weekday/hour, outside TRAIN.
        assert different_calendar_support.snapshot_id != first.snapshot_id
        assert "outside_training_calendar_range" in next(iter(different_calendar_support.graph.edges(data=True)))[2]["ood_flags"]


def test_changed_hour_weights_and_readonly_snapshot(routing_service):
    first = routing_service.snapshot("2019-03-04 08:00:00")
    last = routing_service.snapshot("2019-03-04 17:00:00")
    assert first.snapshot_id != last.snapshot_id
    assert any(first.edge(u, v, k)[WEIGHT] != last.edge(u, v, k)[WEIGHT] for u, v, k in first.graph.edges(keys=True))
    edge = next(iter(first.graph.edges(keys=True)))
    with pytest.raises(TypeError):
        first.graph.edges[edge][WEIGHT] = 1
    with pytest.raises(nx.NetworkXError):
        first.graph.add_edge(1, 2)


@pytest.mark.parametrize("failure", ["missing", "duplicate", "negative", "nan", "wrong_seconds", "exception"])
def test_inference_failure_never_substitutes_weights(fixture_service, failure):
    original = fixture_service.predictor.predict_batch
    def broken(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("model unavailable")
        frame = original(*args, **kwargs)
        if failure == "missing": return frame.iloc[1:]
        if failure == "duplicate": return pd.concat([frame.iloc[:1], frame.iloc[:1], frame.iloc[2:]], ignore_index=True)
        if failure == "negative": frame.loc[0, "predicted_speed_mph"] = -1
        if failure == "nan": frame.loc[0, "predicted_speed_mph"] = np.nan
        if failure == "wrong_seconds": frame.loc[0, "predicted_travel_time_seconds"] = 0
        return frame
    with patch.object(fixture_service.predictor, "predict_batch", broken):
        with pytest.raises(SnapshotError, match="no substitute weights"):
            fixture_service.snapshot("2019-03-04 08:00:00")
    assert fixture_service.cached_snapshot_count == 0


@pytest.mark.parametrize("defect", ["duplicate", "missing", "wrong_key", "wrong_length"])
def test_invalid_feature_identities_rejected(fixture_service, defect):
    features = fixture_service._features.copy()
    if defect == "duplicate": features = pd.concat([features, features.iloc[:1]], ignore_index=True)
    if defect == "missing": features = features.iloc[1:]
    if defect == "wrong_key": features.loc[features.index[0], "key"] = 99
    if defect == "wrong_length": features.loc[features.index[0], "length_m"] += 1
    with pytest.raises(ValueError):
        RoutingService(fixture_service._graph, features, fixture_service.predictor, [], "g", "f")


def test_locations_reproducible_spread_and_reachable(routing_service):
    scenario = json.loads(LOCATION_PATH.read_text())
    locations = routing_service.list_locations()
    assert scenario["seed"] == 42 and locations == generate_locations(routing_service._graph, seed=42)
    assert len(locations) == 21 and len({r["road_node_id"] for r in locations}) == 21
    assert sum(r["type"] == "depot" for r in locations) == 1
    assert sum(r["type"] == "shop" for r in locations) == 20
    bbox = json.loads((ROOT / "config/road.json").read_text())["bbox"]
    cells = {(min(3, int((r["longitude"] - bbox["west"]) / (bbox["east"] - bbox["west"]) * 4)),
              min(3, int((r["latitude"] - bbox["south"]) / (bbox["north"] - bbox["south"]) * 4))) for r in locations}
    assert len(cells) >= 8
    for a in locations:
        for b in locations:
            assert nx.has_path(routing_service._graph, a["road_node_id"], b["road_node_id"])


def test_api_integration_with_actual_model_and_graph(routing_service):
    with TestClient(create_app(routing_service)) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert len(client.get("/locations").json()["locations"]) == 21
        assert client.get("/locations/depot").json()["type"] == "depot"
        request = {"origin_location_id": "depot", "destination_location_id": "shop_01", "departure_datetime": "2019-03-04 08:00:00"}
        response = client.post("/routing/route", json=request)
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_travel_time_seconds"] == routing_service.route(**request)["predicted_travel_time_seconds"]
        assert body["model_sha256"] == routing_service.model_sha256
        assert "support_warning_summary" in body and body["selected_edges"]
        assert client.get("/locations/unknown").status_code == 404
        assert client.post("/routing/route", json={**request, "origin_location_id": "unknown"}).status_code == 404
        for bad in ("bad", "2019-03-10 02:30:00", "2019-11-03 01:30:00"):
            assert client.post("/routing/route", json={**request, "departure_datetime": bad}).status_code == 422
        assert client.post("/routing/route", json={**request, "extra": 1}).status_code == 422


def test_api_failure_statuses_no_fallback(routing_service):
    request = {"origin_location_id": "depot", "destination_location_id": "shop_01", "departure_datetime": "2019-03-04 08:00:00"}
    with TestClient(create_app(routing_service)) as client:
        with patch.object(routing_service, "route", side_effect=SnapshotError("model failure; no substitute weights")):
            assert client.post("/routing/route", json=request).status_code == 503
        with patch.object(routing_service, "route", side_effect=nx.NetworkXNoPath("no path")):
            assert client.post("/routing/route", json=request).status_code == 409


def test_direct_invalid_location_and_time(routing_service):
    with pytest.raises(LocationNotFound):
        routing_service.route("absent", "depot", "2019-03-04 08:00:00")
    with pytest.raises(ValueError):
        routing_service.route("depot", "shop_01", "invalid")


def test_lru_is_bounded(fixture_service):
    fixture_service._max_snapshots = 2
    for hour in (8, 12, 17):
        fixture_service.snapshot(f"2019-03-04 {hour:02}:00:00")
    assert fixture_service.cached_snapshot_count == 2
    assert fixture_service.predictor.calls == 3


def test_locked_phase3e_inputs_and_models_unchanged():
    meta = json.loads((ROOT / "ml/artifacts/edge_speed_metadata.json").read_text())
    for path, digest in {**meta["input_sha256"], **meta["code_sha256"]}.items():
        assert sha256(ROOT / path) == digest
    assert sha256(ROOT / "ml/artifacts/edge_speed_lightgbm.txt") == meta["model_sha256"]
    assert sha256(ROOT / "ml/artifacts/edge_speed_metrics.json") == meta["metrics_sha256"]
