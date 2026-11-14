import json

import numpy as np
import pandas as pd
import pytest
import shapely
from pyproj import Transformer
from shapely.geometry import Point

from backend.routing.graph import edge_geometry
from ml.preprocess import (COORDS, FEATURES, ROOT, TARGET, TAXI, bbox_filter, chronological_split,
                           clean, geographic_features, graph_coverage, make_features, sha256)


@pytest.fixture
def rules():
    return json.loads((ROOT / "config/taxi.json").read_text())


@pytest.fixture
def bbox():
    return json.loads((ROOT / "config/road.json").read_text())["bbox"]


def fixture_rows(n=1):
    # Small unit fixtures only; production outputs always consume the local CSV.
    return pd.DataFrame([{
        "id": f"unit{i}", "vendor_id": 1, "passenger_count": 1, "store_and_fwd_flag": "N",
        "pickup_datetime": "2016-01-01 12:00:00", "dropoff_datetime": "2016-01-01 12:05:00",
        "pickup_latitude": 40.75, "pickup_longitude": -73.99,
        "dropoff_latitude": 40.755, "dropoff_longitude": -73.985, "trip_duration": 300.0,
    } for i in range(n)])


def test_fixed_cleaning_rules_and_counts(rules):
    data = fixture_rows(10)
    mutations = {1: ("pickup_latitude", 95), 2: ("pickup_longitude", np.nan),
                 3: ("trip_duration", 0), 4: ("trip_duration", 14401),
                 5: ("pickup_datetime", "invalid"), 6: ("trip_duration", 1),
                 7: ("dropoff_datetime", "2015-12-31 00:00:00"), 8: ("trip_duration", np.inf)}
    for index, (column, value) in mutations.items():
        data.loc[index, column] = value
    data.loc[9, ["dropoff_latitude", "dropoff_longitude"]] = 0
    result, counts = clean(data, rules)
    assert result.id.tolist() == ["unit0"]
    assert sum(c["removed"] for c in counts) == 9
    assert [c["removed"] for c in counts] == [3, 2, 3, 1]


def test_short_stationary_trip_retained(rules):
    data = fixture_rows()
    data["dropoff_latitude"] = data["pickup_latitude"]
    data["dropoff_longitude"] = data["pickup_longitude"]
    data["trip_duration"] = 1
    result, _ = clean(data, rules)
    assert len(result) == 1
    assert make_features(result).haversine_distance_m.iloc[0] == 0


def test_schema_and_duplicate_id_blocked(rules):
    with pytest.raises(ValueError, match="Missing required columns"):
        clean(fixture_rows().drop(columns="trip_duration"), rules)
    data = fixture_rows(2)
    data["id"] = "duplicate"
    with pytest.raises(ValueError, match="unique"):
        clean(data, rules)


def test_bbox_both_endpoints_and_inclusive_boundaries(bbox):
    data = fixture_rows(4)
    data.loc[0, "pickup_longitude"] = bbox["west"]
    data.loc[0, "dropoff_latitude"] = bbox["north"]
    data.loc[1, "pickup_longitude"] = bbox["west"] - .001
    data.loc[2, "dropoff_latitude"] = bbox["north"] + .001
    assert bbox_filter(data, bbox).id.tolist() == ["unit0", "unit3"]


def test_geographic_distance_and_bearing():
    frame = pd.DataFrame({"pickup_latitude": [0, 0, 40], "pickup_longitude": [0, 0, -74],
                          "dropoff_latitude": [0, 1, 40], "dropoff_longitude": [1, 0, -74]})
    distance, bearing = geographic_features(frame)
    assert distance[0] == pytest.approx(111195.084, abs=.01)
    assert distance[1] == pytest.approx(distance[0])
    assert distance[2] == 0
    assert bearing.tolist() == pytest.approx([90, 0, 0])


def test_features_only_use_departure_inputs():
    data = fixture_rows()
    data["pickup_datetime"] = "2016-01-01 12:00:00"
    expected = make_features(data[[*COORDS, "pickup_datetime"]])
    data["trip_duration"] = 999999
    data["dropoff_datetime"] = "invalid"
    data["passenger_count"] = 1000
    pd.testing.assert_frame_equal(make_features(data), expected)
    assert expected.columns.tolist() == FEATURES
    assert expected.pickup_hour.iloc[0] == 12
    assert expected.pickup_day_of_week.iloc[0] == 4
    assert expected.pickup_month.iloc[0] == 1
    assert np.isfinite(expected.to_numpy()).all()


def test_split_ties_stay_together_and_no_overlap(rules):
    data = fixture_rows(40)
    data["pickup_datetime"] = pd.Timestamp("2016-01-01") + pd.to_timedelta(np.arange(40) // 3, unit="h")
    parts = chronological_split(data.sample(frac=1, random_state=42), rules)
    assert sum(len(d) for d in parts.values()) == len(data)
    assert parts["train"].pickup_datetime.max() < parts["val"].pickup_datetime.min()
    assert parts["val"].pickup_datetime.max() < parts["test"].pickup_datetime.min()
    assert set(parts["train"].id).isdisjoint(parts["val"].id)
    assert set(parts["test"].id).isdisjoint(pd.concat([parts["train"], parts["val"]]).id)


def test_projected_graph_distance_matches_brute_force(working):
    node = next(iter(working))
    frame = pd.DataFrame({"pickup_longitude": [working.nodes[node]["x"] + .0001],
                          "pickup_latitude": [working.nodes[node]["y"]],
                          "dropoff_longitude": [working.nodes[node]["x"]],
                          "dropoff_latitude": [working.nodes[node]["y"]]})
    stats = graph_coverage(frame, working)
    projector = Transformer.from_crs(4326, 32618, always_xy=True)
    point = Point(*projector.transform(frame.pickup_longitude.iloc[0], frame.pickup_latitude.iloc[0]))
    brute = min(point.distance(shapely.transform(edge_geometry(working, u, v, k), projector.transform, interleaved=False))
                for u, v, k in working.edges(keys=True))
    assert stats["pickup"]["median"] == pytest.approx(brute)
    assert stats["dropoff"]["median"] == pytest.approx(0, abs=1e-6)
    assert stats["all_endpoints"]["fraction_within_100m"] == 1


@pytest.fixture(scope="session")
def taxi_artifacts():
    return ({name: pd.read_parquet(TAXI / f"{name}.parquet") for name in ("train", "val", "test")},
            json.loads((TAXI / "metadata.json").read_text(encoding="utf-8")))


def test_real_artifact_schema_targets_bbox_and_no_leakage(taxi_artifacts, bbox):
    parts, metadata = taxi_artifacts
    for name, frame in parts.items():
        assert len(frame) == metadata["splits"][name]["rows"] > 0
        assert frame.columns.tolist() == ["id", "pickup_datetime", *FEATURES, TARGET]
        assert frame.id.is_unique and not frame.isna().any().any()
        assert frame[TARGET].between(0, 14400, inclusive="right").all()
        assert len(bbox_filter(frame, bbox)) == len(frame)
        assert {c: str(frame[c].dtype) for c in FEATURES} == metadata["features"]
        assert set(FEATURES).isdisjoint(metadata["excluded_from_features"])
        pd.testing.assert_frame_equal(frame[FEATURES], make_features(frame))
        assert str(frame.pickup_datetime.min()) == metadata["splits"][name]["pickup_min"]
        assert str(frame.pickup_datetime.max()) == metadata["splits"][name]["pickup_max"]


def test_real_splits_chronological_complete_and_disjoint(taxi_artifacts):
    parts, metadata = taxi_artifacts
    whole = pd.concat(parts.values())
    assert len(whole) == metadata["rows"]["both_endpoints_in_bbox"]
    assert whole.id.is_unique
    assert parts["train"].pickup_datetime.max() < parts["val"].pickup_datetime.min()
    assert parts["val"].pickup_datetime.max() < parts["test"].pickup_datetime.min()
    for frame in parts.values():
        assert frame.pickup_datetime.is_monotonic_increasing


def test_parquet_roundtrip(taxi_artifacts, tmp_path):
    parts, _ = taxi_artifacts
    for name, frame in parts.items():
        path = tmp_path / f"{name}.parquet"
        frame.to_parquet(path, index=False, compression="zstd")
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path))


def test_real_artifact_hashes_and_raw_unchanged(taxi_artifacts):
    _, metadata = taxi_artifacts
    assert sha256(ROOT / metadata["source"]["local_path"]) == metadata["source"]["sha256"]
    for path, expected in metadata["artifact_sha256"].items():
        assert sha256(ROOT / path) == expected
    assert metadata["rows"]["original"] - sum(c["removed"] for c in metadata["sequential_cleaning_counts"]) == metadata["rows"]["after_cleaning"]
