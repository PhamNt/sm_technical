"""Focused tests of holdout, TRAIN/VAL separation, support and candidate safety."""
import numpy as np
import pandas as pd

from research import late_risk_step2 as study


def test_each_claimed_axis_is_disjoint_and_joint_crosses_excluded():
    cases = pd.DataFrame([{"demand_seed": g, "traffic_seed": t} for g in range(11001, 11006) for t in range(7301, 7306)])
    assert len(study.folds()) == 35
    for fold in study.folds():
        masks = study.masks_for(cases, fold)
        counts = {k: int(x.sum()) for k, x in masks.items()}
        assert counts == ({"train": 9, "val": 1, "test": 1} if fold["kind"] == "joint" else {"train": 15, "val": 5, "test": 5})
        if fold["kind"] == "demand":
            assert len(fold["groups"]["train"]["traffic"]) == len(fold["groups"]["test"]["traffic"]) == 5


def test_group_fit_only_sees_train_and_unknown_groups_fallback():
    train = pd.DataFrame({"forecast_error_seconds": [0.]*250+[10.]*250, "group": ["low"]*250+["high"]*250})
    target = pd.DataFrame({"predicted_slack_seconds": [5., 5., 5.], "group": ["low", "high", "unknown"],
                           "forecast_error_seconds": [9999., -9999., 123.]})
    model = study.fit_residual(train, ["group"])
    probabilities, _, fallback = study.predict_residual(model, target)
    np.testing.assert_array_equal(probabilities, [0., 1., .5])
    np.testing.assert_array_equal(fallback, [False, False, True])
    altered = target.assign(forecast_error_seconds=0.)
    np.testing.assert_array_equal(study.predict_residual(model, altered)[0], probabilities)


def test_sparse_one_class_and_too_small_groups_return_na():
    for y in [np.ones(200), np.r_[np.ones(4), np.zeros(200)], np.r_[np.zeros(40), np.ones(40)]]:
        result = study.measurements(y, np.full(len(y), .5), "probability", .5)
        assert result["status"] == "N/A"
        assert result["brier_score"] is None and result["roc_auc"] is None
        assert result["calibration"] is None and result["alert"] is None


def test_slack_boundaries_are_exhaustive_and_distinct():
    df = pd.DataFrame({"predicted_slack_seconds": [-1, 0, 299, 300, 599, 600, 899, 900, 1799, 1800],
                       "trip_predicted_waiting_seconds": [0]*10, "visible_pending_task_count": [1]*10})
    result = study.add_bands(df)
    assert list(result.decision_slack_band) == ["negative", "[0,300)", "[0,300)", "[300,600)", "[300,600)",
                                               "[600,900)", "[600,900)", "[900,1800)", "[900,1800)", ">=1800"]


def test_validation_threshold_fixed_grid_and_safe_metric_types():
    threshold = study.select_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .7, .8]))
    assert threshold == .7
    y = np.r_[np.zeros(60), np.ones(60)]
    binary = study.measurements(y, y, "binary")
    assert binary["brier_score"] is None and binary["roc_auc"] is None
    assert binary["alert"]["recall"] == 1.
    ranking = study.measurements(y, np.arange(120), "ranking")
    assert ranking["brier_score"] is None and ranking["roc_auc"] == 1.


def test_candidate_audit_does_not_claim_candidate_calibration_or_import_production():
    audit = study.candidate_audit()
    assert audit["status"] == "AUDITED_NOT_INTEGRATED"
    assert audit["route_uncertainty_proxies"]["step1_available"] is False
    assert "unsupported_scope" in audit["scope_mismatch"]["restriction_recommended"]
    assert study.import_guard()
    forbidden = {"case_id", "algorithm", "demand_seed", "traffic_seed", "workload_n"}
    assert all(not forbidden & set(features) for features in study.GROUPS.values())
