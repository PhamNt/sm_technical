"""Focused checks for disagreement selection, null scores, and fair comparison."""
from research import late_risk_step4 as study


def candidate(cid, slack, p_slack, p_group, p_global=.4, supported=True, position=1, extra=False):
    tasks = [{"features": {"task_id": "anchor", "predicted_slack_seconds": slack, "stop_position": position,
                           "trip_stop_count": position, "trip_predicted_travel_seconds": 100., "trip_predicted_waiting_seconds": 0.,
                           "stop_position_band": str(position), "trip_stop_count_band": str(position), "trip_predicted_travel_band": "<600",
                           "already_overdue_at_decision": False},
              "risk": {"supported": supported, "probabilities": {study.SLACK: p_slack, study.GROUP: p_group, study.GLOBAL: p_global}}}]
    if extra:
        tasks.append({"features": {"task_id": "other"}})
    return {"candidate_id": cid, "tasks": tasks}


def test_clear_and_weak_reversals_do_not_conflate_ties():
    a = candidate("a", 100, .7, .2)
    b = candidate("b", 200, .2, .7, position=2)
    p = study.pair_diagnostic(a, b, "anchor")
    assert p["robust_disagreement"] and p["raw_slack_group_robust_disagreement"]
    assert "stop_position" in p["changed_features"]
    c = candidate("c", 200, .68, .7)
    weak = study.pair_diagnostic(a, c, "anchor")
    assert weak["strict_reversal"] and not weak["robust_disagreement"] and weak["close_or_tied"]
    tied = study.pair_diagnostic(a, candidate("d", 100, .7, .8), "anchor")
    assert not tied["strict_reversal"]


def test_unsupported_never_creates_a_disagreement():
    p = study.pair_diagnostic(candidate("a", 10, None, None, supported=False), candidate("b", 20, .1, .8), "anchor")
    assert not p["both_supported"] and not p["robust_disagreement"]


def test_random_controls_do_not_depend_on_disagreement_flags():
    a = [{"state_id": str(i), "admitted": True, "has_robust_disagreement": False} for i in range(40)]
    b = [{**x, "has_robust_disagreement": True} for x in a]
    controls_a = {k for k,v in study.select_cohorts(a).items() if v == "random_control"}
    controls_b = {k for k,v in study.select_cohorts(b).items() if v == "random_control"}
    assert controls_a == controls_b and len(controls_a) == 8
    assert len(study.select_cohorts(b)) == 24


def test_task_level_advantage_is_not_a_candidate_set_win_or_weighted_score():
    a = candidate("a", 100, .7, .2)
    b = candidate("b", 200, .2, .7, position=2, extra=True)
    pair = study.pair_diagnostic(a, b, "anchor")
    state = {"state_id": "s", "case_id": "case", "anchor_task": "anchor", "demand_seed": 11004, "traffic_seed": 7301,
             "candidates": [a,b], "pairs": [pair]}
    def truth(cid, tid, late):
        return {"state_id": "s", "candidate_id": cid, "task_id": tid, "completion_observed": True,
                "observed_late_label": late, "lateness_seconds": late*60., "actual_pickup_completion": f"2019-03-04T08:{10+late}:00-05:00"}
    result = study.comparisons([state], [truth("a","anchor",0),truth("b","anchor",1),truth("b","other",0)], {"s":"disagreement_focus"})
    assert result["primary_robust_disagreement_counts"]["primary_binary:group_better"] == 1
    assert result["same_task_set_candidate_comparisons_only"] == []
    assert result["gate"] == "INCONCLUSIVE"


def test_empty_disagreement_budget_stops_instead_of_expanding():
    result = study.comparisons([], [], {})
    assert result["gate"] == "STOP LATE RISK"
    p = study.protocol()
    assert p["max_surveyed_decision_states"] == 40 and p["max_validated_scored_candidates_per_state"] == 4
