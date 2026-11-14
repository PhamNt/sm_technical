import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import ml.train_edge_speed as training
from ml.edge_speed import (ARTIFACTS, MPH_TO_MPS, EdgeSpeedPredictor, constrained_speed, edge_seconds,
                           feature_frame, local_departure, support_flags)
from ml.prepare_edge_speed import OUT
from ml.preprocess import ROOT, sha256


@pytest.fixture(scope="session")
def edge_inventory():
    return pd.read_parquet(OUT / "edge_features.parquet")


@pytest.fixture(scope="session")
def predictor():
    return EdgeSpeedPredictor()


@pytest.fixture
def training_config():
    return json.loads((ROOT / "config/edge_training.json").read_text())


def test_unit_conversion_and_positive_policy():
    assert edge_seconds([100.], [10.])[0] == pytest.approx(100 / 4.4704)
    pred, count = constrained_speed([-5, 0, .5, 2], 1)
    assert pred.tolist() == [1, 1, 1, 2] and count == 3
    for invalid in ([np.nan], [np.inf]):
        with pytest.raises(ValueError):
            constrained_speed(invalid, 1)
    with pytest.raises(ValueError):
        edge_seconds([100.], [0.])


def test_selection_cannot_access_test_or_files(edge_inventory, training_config, monkeypatch):
    names = list(json.loads((OUT / "metadata.json").read_text())["features"])
    train_x = feature_frame(edge_inventory.iloc[:4], [pd.Timestamp("2019-03-04")] * 4, names)
    val_x = feature_frame(edge_inventory.iloc[4:6], [pd.Timestamp("2019-03-05")] * 2, names)
    train_y, val_y = np.array([1., 2., 3., 4.]), np.array([2., 3.])
    seen = []
    class SpyModel:
        best_iteration_ = 2
        def __init__(self, **kwargs):
            assert kwargs["random_state"] == 42
            assert kwargs["metric"] == "None"
        def fit(self, x, y, eval_set, eval_metric, **kwargs):
            pd.testing.assert_frame_equal(x, train_x)
            np.testing.assert_array_equal(y, train_y)
            assert len(eval_set) == 1
            pd.testing.assert_frame_equal(eval_set[0][0], val_x)
            np.testing.assert_array_equal(eval_set[0][1], val_y)
            assert eval_metric(val_y, np.array([2., 3.])) == ("mae_speed_mph", 0., False)
            seen.append(True)
        def predict(self, x, **kwargs):
            pd.testing.assert_frame_equal(x, val_x)
            return np.array([2., 3.])
    def forbidden(*args, **kwargs):
        raise AssertionError("Selection cannot read TEST or other files")
    monkeypatch.setattr(lgb, "LGBMRegressor", SpyModel)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    _, selected = training.select_speed_model(train_x, train_y, val_x, val_y, training_config)
    assert len(seen) == 3
    assert selected["floor_mph"] == 1 and not selected["test_used_for_selection"]


def test_real_training_inference_features_match(edge_inventory):
    _, full, x, meta, _ = training.verify_inputs()
    sample = full.loc[full.temporal_split.eq("train")].iloc[:50]
    actual = feature_frame(sample, sample.departure_local, list(meta["features"]))
    pd.testing.assert_frame_equal(actual, x.loc[sample.index].reset_index(drop=True))
    poisoned = sample.copy()
    poisoned["observed_speed_mps"] = np.inf
    poisoned["observed_speed_mph"] = -999
    pd.testing.assert_frame_equal(feature_frame(poisoned, sample.departure_local, list(meta["features"])), actual)
    assert not set(meta["features"]) & set(meta["non_feature_columns"])


def test_model_single_batch_and_reload(predictor, edge_inventory):
    edge = edge_inventory.iloc[0].to_dict()
    single = predictor.predict(edge, "2019-03-04 08:00:00")
    batch = predictor.predict_batch(edge_inventory.iloc[:1], "2019-03-04 08:00:00")
    assert single["predicted_speed_mph"] == pytest.approx(batch.predicted_speed_mph.iloc[0])
    assert single["predicted_travel_time_seconds"] == pytest.approx(batch.predicted_travel_time_seconds.iloc[0])
    reload = EdgeSpeedPredictor().predict_batch(edge_inventory.iloc[:1], "2019-03-04 08:00:00")
    pd.testing.assert_frame_equal(batch, reload)


def test_full_graph_positive_finite_and_units(predictor, edge_inventory):
    output = predictor.predict_batch(edge_inventory, "2019-03-04 12:00:00")
    assert len(output) == 1068
    assert np.isfinite(output[["predicted_speed_mph", "predicted_travel_time_seconds"]].to_numpy()).all()
    assert output.predicted_speed_mph.gt(0).all() and output.predicted_travel_time_seconds.gt(0).all()
    np.testing.assert_allclose(output.predicted_travel_time_seconds, edge_inventory.length_m / (output.predicted_speed_mph * MPH_TO_MPS))


def test_load_once_no_observations_needed_and_labels_do_not_affect_output(edge_inventory, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not load training datasets")
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    model = EdgeSpeedPredictor()
    monkeypatch.setattr(lgb, "Booster", forbidden)
    a = model.predict_batch(edge_inventory.iloc[:3], "2019-03-04 08:00:00")
    extra = edge_inventory.iloc[:3].copy()
    extra["observed_speed_mps"] = [0, np.nan, 999]
    extra["observed_speed_mph"] = [100, -999, np.inf]
    pd.testing.assert_frame_equal(a, model.predict_batch(extra, "2019-03-04 08:00:00"))


def test_unseen_class_flags_and_unknown_schema(predictor, edge_inventory):
    edge = edge_inventory.loc[edge_inventory.road_class_motorway.eq(1)].iloc[:1]
    output = predictor.predict_batch(edge, "2019-03-04 08:00:00")
    assert "unseen_train_road_class" in output.ood_flags.iloc[0]
    assert output.predicted_speed_mph.iloc[0] > 0
    unknown = edge.copy()
    unknown["road_class_unknown_new_type"] = 1
    with pytest.raises(ValueError, match="Unknown road class"):
        predictor.predict_batch(unknown, "2019-03-04 08:00:00")


@pytest.mark.parametrize("column,value", [("length_m", 0), ("length_m", -1), ("length_m", np.nan),
                                          ("centroid_x_m", np.inf), ("start_latitude", 91)])
def test_invalid_features(predictor, edge_inventory, column, value):
    edges = edge_inventory.iloc[:1].copy()
    edges[column] = value
    with pytest.raises(ValueError):
        predictor.predict_batch(edges, "2019-03-04 08:00:00")


@pytest.mark.parametrize("value", [None, 123, "invalid", "2019-03-10 02:30:00", "2019-11-03 01:30:00"])
def test_invalid_timestamps(predictor, edge_inventory, value):
    with pytest.raises(ValueError):
        predictor.predict_batch(edge_inventory.iloc[:1], value)


def test_timezone_dst_and_batch_time_lengths(predictor, edge_inventory):
    edges = edge_inventory.iloc[:2]
    naive = predictor.predict_batch(edges, "2019-03-04 08:00:00")
    aware = predictor.predict_batch(edges, "2019-03-04T13:00:00Z")
    pd.testing.assert_frame_equal(naive, aware)
    assert local_departure("2019-11-03T01:30:00-04:00") == local_departure("2019-11-03T01:30:00-05:00")
    with pytest.raises(ValueError, match="One departure"):
        predictor.predict_batch(edges, ["2019-03-04 08:00:00"])


def test_prediction_output_policy_is_explicit(predictor, edge_inventory, monkeypatch):
    monkeypatch.setattr(predictor.model, "predict", lambda *a, **kw: np.array([-1.]))
    with pytest.warns(UserWarning, match="Global TRAIN speed floor"):
        output = predictor.predict_batch(edge_inventory.iloc[:1], "2019-03-04 08:00:00")
    assert output.predicted_speed_mph.iloc[0] == predictor.floor
    monkeypatch.setattr(predictor.model, "predict", lambda *a, **kw: np.array([np.nan]))
    with pytest.raises(ValueError, match="nonfinite"):
        predictor.predict_batch(edge_inventory.iloc[:1], "2019-03-04 08:00:00")


def test_model_feature_order_is_fixed(predictor, edge_inventory):
    original = edge_inventory.iloc[:5]
    reverse = original[list(reversed(original.columns))]
    pd.testing.assert_frame_equal(predictor.predict_batch(original, "2019-03-04 08:00:00"), predictor.predict_batch(reverse, "2019-03-04 08:00:00"))


def test_artifacts_splits_metrics_and_ood_profiles(edge_inventory):
    meta = json.loads((ARTIFACTS / "edge_speed_metadata.json").read_text())
    report = json.loads((ARTIFACTS / "edge_speed_metrics.json").read_text())
    assert meta["status"] == "final_tests_evaluated" and meta["product_protocol"] == "temporal"
    assert meta["routing_fallback"] is False and meta["edge_holdout_model_is_evaluation_only"]
    assert sha256(ARTIFACTS / "edge_speed_lightgbm.txt") == meta["model_sha256"]
    assert sha256(ARTIFACTS / "edge_speed_holdout_lightgbm.txt") == meta["edge_holdout_model_sha256"]
    assert sha256(ARTIFACTS / "edge_speed_metrics.json") == meta["metrics_sha256"]
    for path, expected in {**meta["input_sha256"], **meta["code_sha256"]}.items():
        assert sha256(ROOT / path) == expected
    for protocol in ("temporal", "edge_holdout"):
        assert not meta["protocols"][protocol]["test_used_for_selection"]
        assert report["test_prediction_passes"][protocol]["lightgbm"] == 1
        groups = report["protocols"][protocol]["test_groups"]
        assert groups["road_class_motorway"]["lightgbm"]["count"] == 0
        assert groups["road_class_motorway"]["lightgbm"]["speed_mph"] is None
        assert sum(v["lightgbm"]["count"] for k,v in groups.items() if k.startswith("hour_")) == report["protocols"][protocol]["splits"]["test"]["lightgbm"]["count"]
        diagnostic = meta["ood"][protocol]
        profile = meta["protocols"][protocol]["train_support"]
        flags = support_flags(edge_inventory, profile, meta["bbox"])
        assert sum(bool(f) for f in flags) == diagnostic["any_support_flag_edges"]
    assert report["protocols"]["edge_holdout"]["test_groups"]["seen_physical_group"]["lightgbm"]["count"] == 0
