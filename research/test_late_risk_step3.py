"""Focused unit checks; toy state is never used for pilot outcome artifacts."""
from collections import OrderedDict
from types import MappingProxyType, SimpleNamespace
from threading import RLock
from zoneinfo import ZoneInfo

import numpy as np

from research import late_risk_step3 as study
from simulation.domain import StopPlan, TripPlan, ServiceDurations, utc_time
from simulation.engine import SimulationEngine
from simulation.solution import ScheduledTrip
from simulation.traffic_v2 import IndependentTrafficV2


def test_live_fork_copies_queue_progress_and_traffic_without_sharing_mutation():
    # Structural toy state exercises the adapter, not simulated labels.
    engine = SimulationEngine.__new__(SimulationEngine)
    for key in ["_events", "_event_log"]:
        setattr(engine, key, [[1, "event"]])
    for key in ["_tasks", "_shippers", "_trips", "_moving", "_waiting", "_first_routes", "_legs"]:
        setattr(engine, key, {"x": [1]})
    engine._clock, engine._sequence = 12., 9
    engine._routing = SimpleNamespace(_cache=OrderedDict(), _lock=RLock(), immutable_model="shared read only")
    traffic = IndependentTrafficV2.__new__(IndependentTrafficV2)
    traffic._edges = MappingProxyType({(1, 2, 0): (10., "road", 0.)})
    traffic._cache = OrderedDict({((1, 2, 0), 10): 3.})
    traffic._clock = ZoneInfo("America/New_York")
    traffic._profiles = {"array": np.array([1., 2.])}
    engine._traffic = traffic
    evaluator = SimpleNamespace(_commitments={"trip": [1]})
    before = study.hidden_digest(engine)
    child, child_eval = study.fork_exact(engine, evaluator)
    assert study.hidden_digest(child) == before
    child._events[0].append("changed")
    child._moving["x"].append(2)
    child._traffic._profiles["array"][0] = 999.
    child._traffic._cache.clear()
    child_eval._commitments["trip"].append(2)
    assert study.hidden_digest(engine) == before
    assert evaluator._commitments == {"trip": [1]}


def test_features_depend_on_candidate_order_and_observable_state_only():
    now = utc_time("2019-03-04 08:00:00")
    tasks = {tid: {"task_id": tid, "shop_id": tid, "quantity": 1, "release_time": now,
                   "ready_time": now, "deadline": utc_time("2019-03-04 08:10:00"), "status": "PENDING", "assigned_trip": None} for tid in ["a", "b"]}
    ctx = SimpleNamespace(now=now, tasks=tasks, shippers={"s": {"state": "IDLE", "capacity": 10, "current_load": 0, "active_trip": None, "current_location": "depot"}})
    def scheduled(order):
        return ScheduledTrip(TripPlan("s", tuple(StopPlan(tid, (tid,)) for tid in order)), now, now, now,
                             tuple((tid, utc_time(f"2019-03-04 08:0{i+2}:00")) for i, tid in enumerate(order)), (10., 20., 30.), 2, 0., 0.)
    first = {r["task_id"]: r for r in study.candidate_features(ctx, scheduled(["a", "b"]), ServiceDurations())}
    second = {r["task_id"]: r for r in study.candidate_features(ctx, scheduled(["b", "a"]), ServiceDurations())}
    assert first["a"]["stop_position"] == 1 and second["a"]["stop_position"] == 2
    assert first["a"]["predicted_slack_seconds"] > second["a"]["predicted_slack_seconds"]
    assert first["a"]["visible_pending_task_count"] == second["a"]["visible_pending_task_count"] == 2
    assert not {"actual_pickup_completion", "traffic_seed", "forecast_error_seconds"} & set(first["a"])


def test_unsupported_candidates_abstain_instead_of_global_fallback():
    scorer = study.FrozenRisk.__new__(study.FrozenRisk)
    scorer.bounds = {"predicted_slack_seconds": (-100., 100.)}
    scorer.groups = {}
    scorer.version = "unit"
    row = {"due_now_idle_empty_depot": False, "predicted_slack_seconds": 200.,
           "stop_position_band": "1", "trip_stop_count_band": "1", "trip_predicted_travel_band": "<600"}
    result = scorer.score(row)
    assert not result["supported"] and all(p is None for p in result["probabilities"].values())
    assert len(result["unsupported_reasons"]) == 3


def test_replay_submits_same_time_batch_before_advancing(monkeypatch):
    calls = []
    class Engine:
        _scenario = SimpleNamespace(horizon="end")
        def advance(self, when): calls.append(("advance", when))
        def result(self): return "result"
    monkeypatch.setattr(study, "replay_submit", lambda engine, evaluator, d: calls.append(("submit", d["id"])))
    decisions = [{"now": "t1", "id": 1}, {"now": "t1", "id": 2}, {"now": "t2", "id": 3}]
    assert study.continue_history(Engine(), None, decisions) == "result"
    assert calls == [("advance", "t1"), ("submit", 1), ("submit", 2), ("advance", "t2"), ("submit", 3), ("advance", "end")]
