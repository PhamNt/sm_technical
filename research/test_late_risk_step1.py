"""Meaningful checks for historical label joins and split/leakage safeguards."""

import json
from copy import deepcopy

import numpy as np
import pytest

from research import late_risk_step1 as study


@pytest.fixture
def historical_case(tmp_path, monkeypatch):
    def at(clock):
        return f"2019-03-04T{clock}:00-05:00"

    definitions = [
        {"task_id": "a", "shop_id": "shop", "quantity": 1, "release_time": at("08:00"), "ready_time": at("08:00"), "deadline": at("08:09")},
        {"task_id": "b", "shop_id": "shop", "quantity": 1, "release_time": at("08:00"), "ready_time": at("08:00"), "deadline": at("08:00")},
        {"task_id": "c", "shop_id": "shop", "quantity": 1, "release_time": at("09:00"), "ready_time": at("09:00"), "deadline": at("10:00")},
    ]
    stop = {"location_id": "shop", "task_ids": ["a", "b"]}
    decision = {"now": at("08:01"), "trip_id": "trip", "shipper_id": "shipper", "task_ids": ["a", "b"],
                "visible_pending_task_ids": ["a", "b"], "quantity": 2, "stops": [stop],
                "predicted_pickup_completions": {"a": at("08:08"), "b": at("08:08")},
                "predicted_travel_seconds": 300., "predicted_waiting_seconds": 0.}
    states = [{**t, "assigned_trip": "trip" if t["task_id"] != "c" else None,
               "pickup_completed_at": at("08:10") if t["task_id"] != "c" else None} for t in definitions]
    run = {"decisions": [decision], "simulation": {
        "state": {"tasks": states},
        "trips": [{"trip_id": "trip", "shipper_id": "shipper", "started_at": at("08:01"),
                   "stops": [{**stop, "service_end_time": at("08:10")}]}],
        "events": [{"event": "PICKUP_COMPLETED", "task_ids": ["a", "b"], "time": at("08:10"), "trip_id": "trip", "shipper_id": "shipper"}],
    }}
    doc = {"scenario": {"horizon": at("17:00"), "tasks": definitions, "shippers": [{"shipper_id": "shipper", "capacity": 10}],
                        "service": {"pickup_base_seconds": 60, "pickup_per_parcel_seconds": 15}},
           "greedy": deepcopy(run), "alns": deepcopy(run)}
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "EXPECTED", {a: {"completed": 2, "late": 2, "false_on_time": 1, "unpicked": 1} for a in study.ALGORITHMS})

    def save(document):
        p = tmp_path / "pair.json"
        p.write_text(json.dumps(document), encoding="utf-8")
        return {"pairs": [{"case_id": "fixture", "path": "pair.json", "artifact_sha256": study.sha(p),
                           "tasks": 3, "deadline_minutes": 15, "demand_seed": 11001, "traffic_seed": 7301}]}
    return doc, save


def test_observed_labels_exclude_unassigned_and_separate_overdue(historical_case):
    document, save = historical_case
    df, _, excluded = study.extract(save(document))
    assert len(df) == 4 and len(excluded) == 2
    assert set(df.task_id) == {"a", "b"}
    assert df.loc[df.task_id.eq("a"), "already_overdue_at_decision"].eq(False).all()
    assert df.loc[df.task_id.eq("b"), "already_overdue_at_decision"].eq(True).all()
    assert df.forecast_error_seconds.eq(120).all()
    assert df.stop_position.eq(1).all() and df.trip_total_parcels.eq(2).all()


@pytest.mark.parametrize("corruption", ["event_time", "unreleased", "duplicate_decision", "wrong_trip"])
def test_corrupt_joins_and_leakage_are_rejected(historical_case, corruption):
    document, save = historical_case
    if corruption == "event_time":
        document["greedy"]["simulation"]["events"][0]["time"] = "2019-03-04T08:11:00-05:00"
    elif corruption == "unreleased":
        document["greedy"]["decisions"][0]["visible_pending_task_ids"].append("c")
    elif corruption == "duplicate_decision":
        document["greedy"]["decisions"].append(deepcopy(document["greedy"]["decisions"][0]))
    else:
        document["greedy"]["simulation"]["state"]["tasks"][0]["assigned_trip"] = "other_trip"
    with pytest.raises(ValueError):
        study.extract(save(document))


def test_joint_seed_blocks_and_excluded_cross_cells():
    counts = {name: 0 for name in ["train", "val", "test", "excluded_cross_block"]}
    for g in range(11001, 11006):
        for t in range(7301, 7306):
            counts[study.split_for(g, t)] += 12
    assert counts == {"train": 108, "val": 12, "test": 12, "excluded_cross_block": 168}
    assert study.split_for(11001, 7305) == "excluded_cross_block"


def test_strict_deadline_exceedance_and_probability_boundaries():
    np.testing.assert_array_equal(study.residual_probability([-1., 0., 1.], [-2., -1., 0., 1., 2.]), [1., 2/3, 1/3, 0., 0.])
    bins = study.reliability(np.array([0, 1]), np.array([0., 1.]))["fixed_bins"]
    assert bins[0]["n"] == bins[-1]["n"] == 1
    assert sum(b["n"] for b in bins) == 2
    assert study.ranking_metrics(np.array([1, 1]), np.array([.2, .9]))["roc_auc"] is None


def test_outcomes_and_total_workload_cannot_be_inputs():
    allowed = {k for k, value in study.FIELDS.items() if value[0] == "observable_feature"}
    assert not {"late_label", "actual_pickup_completion", "forecast_error_seconds", "workload_n", "traffic_seed", "demand_seed", "algorithm"} & allowed
