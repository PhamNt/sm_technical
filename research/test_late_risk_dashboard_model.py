"""No-leakage, model-selection and trained-bundle integrity checks."""
import json
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest

from research import late_risk_dashboard_model as study


def inputs():
    return pd.DataFrame({"predicted_slack_seconds": [0., 100.], "stop_position": [1, 2], "trip_stop_count": [2, 2],
                         "trip_predicted_travel_seconds": [600., 900.], "trip_predicted_waiting_seconds": [0., 50.],
                         "task_quantity": [2, 1], "trip_total_parcels": [4, 4]})


def test_outcomes_and_identity_mutations_cannot_change_features():
    raw = inputs().assign(actual_pickup_completion="future", forecast_error_seconds=1000, late_label=1,
                          traffic_seed=123, demand_seed=456, case_id="secret", algorithm="alns", workload_n=180)
    before = study.get_inputs(raw)
    for name in set(raw.columns)-set(study.FEATURES):
        raw[name] = "changed outcome or metadata"
    pd.testing.assert_frame_equal(before, study.get_inputs(raw))
    with pytest.raises(ValueError):
        study.numeric_inputs(raw)


@pytest.mark.parametrize("column,value", [("task_quantity", np.nan), ("trip_predicted_waiting_seconds", -1), ("stop_position", 3), ("trip_total_parcels", 1)])
def test_invalid_dashboard_inputs_fail_closed(column, value):
    x = inputs(); x[column] = value
    with pytest.raises(ValueError):
        study.numeric_inputs(x)


def mock_metrics(brier=.1, ece=.02, near=.2):
    return {"early_warning": {"pooled": {"brier_score": brier, "calibration": {"ece_10": ece}},
                              "greedy": {"brier_score": brier}, "alns": {"brier_score": brier}},
            "slack_0_300": {"pooled": {"brier_score": near}}}


def test_no_forced_ml_win_and_algorithm_regression_guard():
    costs = {k: {"single_row_ms": {"p95": 1.}} for k in ["group_residual", "logistic_regression"]}
    metrics = {"group_residual": mock_metrics(), "logistic_regression": mock_metrics(.101)}
    assert study.select_model(metrics, costs)["selected_model"] == "group_residual"
    metrics["logistic_regression"] = mock_metrics(.09)
    metrics["logistic_regression"]["early_warning"]["greedy"]["brier_score"] = .12
    assert study.select_model(metrics, costs)["selected_model"] == "group_residual"
    metrics["logistic_regression"] = mock_metrics(.09, near=.3)
    assert study.select_model(metrics, costs)["selected_model"] == "group_residual"


@pytest.mark.skipif(not study.OUTPUT.exists(), reason="Run after bounded training to inspect saved artifacts")
def test_saved_models_roundtrip_and_deterministic_predictions(tmp_path):
    bundle = study.load_bundle()
    raw = pd.read_parquet(study.STEP1/"dataset.parquet")
    x = study.get_inputs(raw.loc[raw.split.eq("test") & ~raw.already_overdue_at_decision].iloc[:100])
    path = tmp_path/"roundtrip.joblib"; joblib.dump(bundle, path); again = joblib.load(path)
    for name in bundle["models"]:
        p = study.predict_bundle(bundle, x, name)
        np.testing.assert_array_equal(p, study.predict_bundle(bundle, x, name))
        np.testing.assert_array_equal(p, study.predict_bundle(again, x, name))
        assert ((0 <= p) & (p <= 1)).all()


@pytest.mark.skipif(not study.OUTPUT.exists(), reason="Run after bounded training to inspect saved artifacts")
def test_saved_split_preprocessing_and_frozen_selection():
    bundle = study.load_bundle()
    provenance = json.loads((study.OUTPUT/"provenance.json").read_text())
    selection = json.loads((study.OUTPUT/"selection.json").read_text())
    assert selection["test_used_for_selection"] is False
    assert study.s1.sha(study.OUTPUT/"selection.json") == provenance["selection_sha256"]
    raw = pd.read_parquet(study.STEP1/"dataset.parquet")
    train = raw.loc[raw.split.eq("train") & ~raw.already_overdue_at_decision]
    np.testing.assert_array_equal(bundle["models"]["logistic_regression"]["estimator"].named_steps["imputer"].statistics_, study.get_inputs(train).median().to_numpy())
    included = raw.loc[raw.split.isin(["train", "val", "test"])]
    assert included.groupby("demand_seed").split.nunique().max() == 1
    assert included.groupby("traffic_seed").split.nunique().max() == 1
    assert set(study.FEATURES) <= set(study.s1.read(study.STEP1/"schema.json")["input_allowlist"])
