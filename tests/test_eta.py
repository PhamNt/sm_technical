import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from ml.eta import ARTIFACTS, ETAPredictor, local_departure, positive_predictions, prepare_inputs
from ml.preprocess import COORDS, FEATURES, ROOT, TAXI, TARGET, make_features, sha256
from ml.train_eta import baseline_predict, fit_baseline, metrics, select_model


@pytest.fixture
def config():
    return json.loads((ROOT / "config/eta.json").read_text())


@pytest.fixture
def bbox():
    return json.loads((ROOT / "config/road.json").read_text())["bbox"]


@pytest.fixture
def record():
    return {"pickup_latitude": 40.75, "pickup_longitude": -73.99,
            "dropoff_latitude": 40.755, "dropoff_longitude": -73.985,
            "departure_datetime": "2016-04-04 12:00:00"}


@pytest.fixture(scope="session")
def predictor():
    return ETAPredictor()


def test_common_features_exactly_match_phase2_train(bbox):
    # Training records only; no additional TEST prediction/evaluation.
    sample = pd.read_parquet(TAXI / "train.parquet").iloc[:64].reset_index(drop=True)
    records = sample.rename(columns={"pickup_datetime": "departure_datetime"})[[*COORDS, "departure_datetime"]].to_dict("records")
    actual = make_features(prepare_inputs(records, bbox))
    pd.testing.assert_frame_equal(actual, sample[FEATURES])


def test_feature_order_does_not_depend_on_record_key_order(record, bbox):
    reversed_record = dict(reversed(list(record.items())))
    pd.testing.assert_frame_equal(make_features(prepare_inputs([record], bbox)), make_features(prepare_inputs([reversed_record], bbox)))
    assert make_features(prepare_inputs([record], bbox)).columns.tolist() == FEATURES


def test_loading_single_batch_and_positive_output(predictor, record):
    single = predictor.predict(**record)
    batch = predictor.predict_batch([record, record])
    assert isinstance(single, float) and np.isfinite(single) and single > 0
    assert batch == pytest.approx([single, single])
    assert predictor.predict_batch([]) == []


def test_predictor_loads_once_and_needs_no_dataset(predictor, record, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not load another model or parquet")
    monkeypatch.setattr(lgb, "Booster", forbidden)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    assert predictor.predict(**record) == predictor.predict(**record)


def test_reload_consistency(predictor, record):
    reloaded = ETAPredictor()
    assert reloaded.predict(**record) == pytest.approx(predictor.predict(**record), abs=1e-10)


@pytest.mark.parametrize("column,value", [("pickup_latitude", np.nan), ("dropoff_longitude", np.inf),
                                          ("pickup_latitude", 91), ("pickup_longitude", "bad"),
                                          ("dropoff_latitude", None)])
def test_invalid_coordinates_rejected(record, bbox, column, value):
    record[column] = value
    with pytest.raises(ValueError):
        prepare_inputs([record], bbox)


@pytest.mark.parametrize("value", ["bad", "2016-01-01", "2016-02-30 12:00:00", None, 123, pd.NaT,
                                   "2016-03-13 02:30:00", "2016-11-06 01:30:00"])
def test_invalid_or_ambiguous_datetime_rejected(value):
    with pytest.raises(ValueError):
        local_departure(value)


@pytest.mark.parametrize("endpoint", ["pickup", "dropoff"])
def test_out_of_bbox_rejected(record, bbox, endpoint):
    record[f"{endpoint}_longitude"] = bbox["west"] - .0001
    with pytest.raises(ValueError, match="outside trained bbox"):
        prepare_inputs([record], bbox)


def test_timezone_aware_utc_equals_naive_new_york(record, bbox, predictor):
    aware = {**record, "departure_datetime": "2016-04-04T16:00:00Z"}
    pd.testing.assert_frame_equal(make_features(prepare_inputs([record], bbox)), make_features(prepare_inputs([aware], bbox)))
    assert predictor.predict(**record) == predictor.predict(**aware)
    assert local_departure("2016-11-06T01:30:00-04:00") == pd.Timestamp("2016-11-06 01:30:00")
    assert local_departure("2016-11-06T01:30:00-05:00") == pd.Timestamp("2016-11-06 01:30:00")


def test_temporal_ood_warning(predictor, record):
    record["departure_datetime"] = "2026-11-10 12:00:00"
    with pytest.warns(UserWarning, match="temporal training coverage"):
        assert predictor.predict(**record) > 0


def test_explicit_floor_and_nonfinite_policy():
    result, changed = positive_predictions([-3, 0, .5, 2], 1)
    assert result.tolist() == [1, 1, 1, 2] and changed == 3
    for bad in ([np.nan], [np.inf]):
        with pytest.raises(ValueError, match="non-finite"):
            positive_predictions(bad, 1)


def test_inference_warns_on_floor_and_rejects_bad_model_output(predictor, record, monkeypatch):
    monkeypatch.setattr(predictor.model, "predict", lambda *args, **kwargs: np.array([-1.0]))
    with pytest.warns(UserWarning, match="floor"):
        assert predictor.predict(**record) == 1
    monkeypatch.setattr(predictor.model, "predict", lambda *args, **kwargs: np.array([np.nan]))
    with pytest.raises(ValueError, match="non-finite"):
        predictor.predict(**record)


def test_metrics_wape_is_ratio_of_sums():
    result = metrics([10, 100], [20, 90])
    assert result["mae_s"] == 10 and result["rmse_s"] == 10
    assert result["wape_percent"] == pytest.approx(100 * 20 / 110)
    assert result["bias_s"] == 0


def test_baseline_median_fit_and_identical_reuse(config):
    train = pd.DataFrame({"haversine_distance_m": [0., 5., 100., 200., 300., 100000.], TARGET: [1., 1., 100., 100., 100., 1.]})
    baseline = fit_baseline(train, config)
    assert baseline["speed_m_per_s"] == 2
    assert baseline["fit_rows"] == 3
    predicted, count = baseline_predict(pd.DataFrame({"haversine_distance_m": [0., 100.]}), baseline)
    assert predicted.tolist() == [1, 50] and count == 1


def test_selection_only_sees_train_and_validation(config, record, bbox, monkeypatch):
    train = make_features(prepare_inputs([record, record], bbox))
    train[TARGET] = [100, 200]
    val = make_features(prepare_inputs([record], bbox))
    val[TARGET] = [150]
    seen = []

    class SpyModel:
        best_iteration_ = 2
        def __init__(self, **kwargs):
            pass
        def fit(self, x, y, eval_set, **kwargs):
            pd.testing.assert_frame_equal(x, train[FEATURES])
            pd.testing.assert_series_equal(y, train[TARGET])
            assert len(eval_set) == 1
            pd.testing.assert_frame_equal(eval_set[0][0], val[FEATURES])
            pd.testing.assert_series_equal(eval_set[0][1], val[TARGET])
            seen.append(True)
        def predict(self, x, **kwargs):
            pd.testing.assert_frame_equal(x, val[FEATURES])
            return np.full(len(x), 150.)

    def forbidden(*args, **kwargs):
        raise AssertionError("Selection cannot read TEST or other files")
    monkeypatch.setattr(lgb, "LGBMRegressor", SpyModel)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    selected, trials = select_model(train, val, config)
    assert len(seen) == len(config["candidates"]) <= 5
    assert len(trials) == 3 and selected is not None


def test_final_artifact_integrity_and_complete_test_groups():
    metadata = json.loads((ARTIFACTS / "eta_metadata.json").read_text())
    report = json.loads((ARTIFACTS / "eta_metrics.json").read_text())
    assert metadata["status"] == "final_test_evaluated"
    assert not metadata["selection"]["test_used"]
    assert sha256(ARTIFACTS / "eta_lightgbm.txt") == metadata["model_sha256"]
    assert sha256(ARTIFACTS / "eta_metrics.json") == metadata["metrics_sha256"]
    for path, expected in {**metadata["training_source_sha256"], **metadata["code_sha256"]}.items():
        assert sha256(ROOT / path) == expected
    assert report["test_evaluation_passes_per_method"] == {"lightgbm": 1, "baseline": 1}
    for method in ("lightgbm", "baseline"):
        distance_count = sum(v[method]["count"] for k, v in report["test_groups"].items() if k.startswith("distance_"))
        hour_count = sum(v[method]["count"] for k, v in report["test_groups"].items() if k.startswith("hour_"))
        assert distance_count == hour_count == report["splits"]["test"][method]["count"]
