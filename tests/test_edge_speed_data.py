import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

import ml.prepare_edge_speed as preparation
from ml.preprocess import ROOT, sha256


@pytest.fixture
def edge_config():
    return json.loads((ROOT / "config/edge_speed.json").read_text())


@pytest.fixture(scope="session")
def edge_data():
    folder = preparation.OUT
    return ({name: pd.read_parquet(folder / (name + ".parquet")) for name in
             ("edge_features", "mapping", "observations", "temporal_slots")},
            json.loads((folder / "metadata.json").read_text()))


def test_historical_direction_and_topology_are_required():
    version = {"timestamp": "2018-01-01T00:00:00Z", "nodes": [1, 2], "tags": {"oneway": "yes"}}
    assert preparation.historical_segment([version], 2, 1)[1] == "historical_direction_forbidden"
    changed = {**version, "timestamp": "2019-03-04T00:00:00Z", "nodes": [1, 3, 2]}
    assert preparation.historical_segment([version, changed], 1, 2)[1] == "segment_topology_changed_within_window"
    assert preparation.historical_segment([], 1, 2)[1] == "missing_way_history"


def test_node_histories_must_be_stable(monkeypatch):
    way = {"timestamp": "2018-01-01T00:00:00Z", "nodes": [1, 2], "tags": {}}
    points = {1: [{"timestamp": "2017-01-01T00:00:00Z", "lat": 40., "lon": -74.}],
              2: [{"timestamp": "2017-01-01T00:00:00Z", "lat": 40.01, "lon": -74.}]}
    monkeypatch.setattr(preparation, "history", lambda kind, node: points[node])
    assert preparation.historical_segment([way], 1, 2)[0] is not None
    points[2].append({"timestamp": "2019-03-02T00:00:00Z", "lat": 41., "lon": -74.})
    assert preparation.historical_segment([way], 1, 2)[1] == "geometry_changed_within_window"


def test_geometry_and_direction_not_just_ids(edge_config):
    old = LineString([(0, 0), (100, 0)])
    assert preparation.geometry_agreement(old, old, edge_config)[0]
    assert not preparation.geometry_agreement(old, LineString([(100, 0), (0, 0)]), edge_config)[0]
    assert not preparation.geometry_agreement(old, LineString([(0, 20), (100, 20)]), edge_config)[0]
    assert not preparation.geometry_agreement(old, LineString([(0, 0), (50, 100), (100, 0)]), edge_config)[0]


def test_group_partition_deterministic_and_independent_of_input_order(edge_config):
    groups = [f"physical_{i}" for i in range(30)]
    first = preparation.group_partitions(groups, 42, edge_config["edge_holdout_fractions"])
    second = preparation.group_partitions(list(reversed(groups)) * 2, 42, edge_config["edge_holdout_fractions"])
    assert first == second
    assert sorted(pd.Series(first).value_counts().tolist()) == [4, 5, 21]


def test_complete_features_for_all_directed_edges(edge_data):
    data, metadata = edge_data
    edges = data["edge_features"]
    static_names = [c for c in metadata["features"] if c not in preparation.departure_features([pd.Timestamp("2019-03-04")]).columns]
    assert len(edges) == metadata["directed_edges"] == 1068 and edges.edge_id.is_unique
    assert np.isfinite(edges[static_names].to_numpy()).all()
    assert set(metadata["features"]).isdisjoint(metadata["non_feature_columns"])
    assert "observed_speed_mps" not in metadata["features"]
    assert metadata["one_model_all_edges"] and not metadata["routing_speed_fallback"] and not metadata["trained"]


def test_reverse_parallel_and_shared_way_edges_cannot_leak(edge_data, working):
    data, _ = edge_data
    groups = data["edge_features"].set_index("edge_id").physical_group.to_dict()
    ways, endpoints = {}, {}
    for u, v, key, attrs in working.edges(keys=True, data=True):
        group = groups[f"{u}:{v}:{key}"]
        pair = tuple(sorted([u, v]))
        assert endpoints.setdefault(pair, group) == group
        for way in preparation.list_value(attrs["osmid"]):
            assert ways.setdefault(way, group) == group


def test_only_genuine_observations_from_approved_mapping(edge_data):
    data, metadata = edge_data
    observations, mapping = data["observations"], data["mapping"]
    assert len(observations) > 0  # Missing trusted labels must fail, never synthetic substitutes.
    approved = mapping.loc[mapping.approved].set_index("edge_id")
    assert set(observations.edge_id).issubset(approved.index)
    assert not observations.duplicated(["uber_row", "column"]).any()
    assert observations.observed_speed_mps.gt(0).all()
    speed = np.load(preparation.SOURCE / "hourly_speed_mat_2019_3.npz", allow_pickle=False)["arr_0"]
    expected = speed[observations.uber_row.to_numpy(dtype=int), observations.column.to_numpy(dtype=int)] * .44704
    np.testing.assert_array_equal(observations.observed_speed_mps, expected)
    assert observations.label_source.eq("observed_uber_hourly_mean").all()
    assert approved.reason.eq("verified_historical_geometry_and_direction").all()


def test_temporal_split_and_edge_holdout_are_separate(edge_data):
    data, metadata = edge_data
    obs = data["observations"]
    assert obs.groupby("physical_group").edge_holdout_split.nunique().max() == 1
    assert obs.groupby("uber_row").edge_holdout_split.nunique().max() == 1
    for scheme in ("temporal_split", "edge_holdout_split"):
        assert set(obs[scheme]) == {"train", "val", "test"}
        assert sum(v["observations"] for v in metadata["splits"][scheme].values()) == len(obs)
    temporal = {split: obs.loc[obs.temporal_split == split] for split in ("train", "val", "test")}
    assert temporal["train"].departure_local.max() < temporal["val"].departure_local.min()
    assert temporal["val"].departure_local.max() < temporal["test"].departure_local.min()
    assert set(temporal["train"].edge_id) & set(temporal["test"].edge_id)  # Allowed in temporal evaluation.
    sets = {s: set(obs.loc[obs.edge_holdout_split == s, "physical_group"]) for s in ("train", "val", "test")}
    assert sets["train"].isdisjoint(sets["val"] | sets["test"]) and sets["val"].isdisjoint(sets["test"])


def test_dst_gap_not_an_observed_training_slot(edge_data):
    data, _ = edge_data
    slots = data["temporal_slots"]
    assert len(slots) == 264 and slots.valid_local_time.sum() == 263
    assert slots.loc[218, "departure_local"] == pd.Timestamp("2019-03-10 02:00:00")
    assert not slots.loc[218, "valid_local_time"]
    assert 218 not in set(data["observations"].column)
    assert slots.within_history_window.sum() == 259
    assert not set(data["observations"].column) & {260, 261, 262, 263}


def test_coverage_and_ood_flags_are_honest(edge_data):
    data, metadata = edge_data
    edges = data["edge_features"]
    assert edges.observed_label_count.sum() == len(data["observations"])
    assert edges.has_observed_label.sum() == metadata["labeled_edges"]
    assert edges.ood_road_class.sum() == metadata["ood_road_class_edges"]
    for name, support in metadata["road_class_support"].items():
        assert support["all_edges"] == edges[name].sum()
        assert support["labeled_edges"] == edges.loc[edges.has_observed_label, name].sum()
        if support["labeled_edges"] == 0:
            assert support["support"] == "OOD_or_insufficient_evidence"


def test_edge_artifact_hashes_and_parquet_roundtrip(edge_data, tmp_path):
    data, metadata = edge_data
    for name, expected in metadata["output_sha256"].items():
        assert sha256(preparation.OUT / name) == expected
    for path, expected in {**metadata["immutable_input_hashes"], **metadata["source_sha256"]}.items():
        assert sha256(ROOT / path) == expected
    edges = data["edge_features"]
    path = tmp_path / "edges.parquet"
    edges.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(edges, pd.read_parquet(path))


def test_historical_evidence_is_complete_and_immutable(edge_data):
    _, metadata = edge_data
    path = preparation.HISTORY / "manifest.json"
    assert sha256(path) == metadata["history_manifest_sha256"]
    manifest = json.loads(path.read_text())
    assert not manifest["way_errors"] and not manifest["node_errors"]
    assert manifest["ways_requested"] == 384 and manifest["nodes_requested"] == 1108
    for name, expected in manifest["files_sha256"].items():
        assert sha256(preparation.HISTORY / name) == expected
