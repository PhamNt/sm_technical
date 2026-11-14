"""Focused safeguards for the fixed, fresh-seed confirmation run."""
import copy
import json

import pandas as pd
import pytest

from research import late_risk_final_validation as f


def test_registered_plan_and_deterministic_generation():
    _, plan = f.registered_plan()
    assert plan["paired_cases"] == 8 and plan["runs"] == 16
    a = f.serialize_scenario(f.make_scenario(60, 30, 21001, 8301))
    b = f.serialize_scenario(f.make_scenario(60, 30, 21001, 8301))
    assert a == b
    for task in a["tasks"]:
        assert (f.utc_time(task["deadline"])-f.utc_time(task["ready_time"])).total_seconds() == 1800


def test_seed_collision_blocks_without_running(tmp_path, monkeypatch):
    config = tmp_path/"config"
    config.mkdir()
    (config/"simulation.json").write_text(json.dumps({"scenario_seed": 5100, "task_counts": [60, 100], "demand_seed": 21001}))
    monkeypatch.setattr(f, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="BLOCKED"):
        f.seed_audit({"demand_seeds": [21001, 21002], "traffic_seeds": [8301, 8302]})


def test_frozen_feature_adapter_matches_historical_dataset():
    summary = f.s1.read(f.ROOT/"data/simulation/final_validation/summary.json")
    row = summary["pairs"][0]
    document = f.s1.read(f.ROOT/row["path"])
    document["cell"] = {"deadline_minutes": row["deadline_minutes"], "demand_seed": row["demand_seed"], "traffic_seed": row["traffic_seed"]}
    old = pd.read_parquet(f.ROOT/"data/late_risk/phase10_step1/dataset.parquet")
    for algorithm in ("greedy", "alns"):
        records, _ = f.extract_run(document, algorithm)
        assert records
        actual = pd.DataFrame(records).set_index("task_id")
        expected = old.loc[(old.case_id == row["case_id"]) & old.algorithm.eq(algorithm) & ~old.already_overdue_at_decision].set_index("task_id")
        assert set(actual.index) == set(expected.index)
        pd.testing.assert_frame_equal(actual.loc[:, f.frozen.FEATURES].sort_index(), expected.loc[:, f.frozen.FEATURES].sort_index(), check_dtype=False)
        # Audit identifiers and outcomes cannot enter the frozen input allowlist.
        mutated = actual.copy()
        for key in ("late_label", "actual_pickup_completion", "demand_seed", "traffic_seed", "algorithm"):
            mutated[key] = "forbidden"
        pd.testing.assert_frame_equal(f.frozen.get_inputs(actual), f.frozen.get_inputs(mutated))


def test_changed_registered_design_blocks(tmp_path, monkeypatch):
    protocol, _ = f.registered_plan()
    changed = copy.deepcopy(protocol)
    changed["new_confirmation"]["proposed_scope"]["demand_seeds"] = [999, 998]
    (tmp_path/"training_protocol.json").write_text(json.dumps(changed))
    monkeypatch.setattr(f, "MODEL", tmp_path)
    with pytest.raises(ValueError, match="BLOCKED"):
        f.registered_plan()
