"""Validation instrumentation and the entire fixed matrix, without rerunning grid."""
import json

import pytest

from cache.test_phase6_final_audit import Router, World, setup, task
from ml.preprocess import ROOT, sha256
from simulation import run_alns as ar
from simulation import run_greedy_fleet as gr
from simulation.checks import replay_digest
from simulation.validate_alns_experiments import CELLS, REPEATS, OUTPUT, check_run, percentile, timed_run


@pytest.mark.parametrize("algorithm",["greedy","alns"])
def test_timing_observer_preserves_operational_digest_and_constraints(monkeypatch,algorithm):
    engine,_ = setup([task("A","a",1),task("B","b",1)],{"depot":0,"a":10,"b":-10},100,2,2)
    scenario = engine._scenario
    router = Router({"depot":0,"a":10,"b":-10})
    module = gr if algorithm == "greedy" else ar
    monkeypatch.setattr(module,"make_traffic",lambda *args:(World(router),{"realization_id":"fixture","traffic_version":"v2"}))
    config = json.loads(ar.CONFIG.read_text())
    plain = gr.run_greedy_fleet(scenario,router,object()) if algorithm == "greedy" else ar.run_alns(scenario,router,object(),config)
    timed = timed_run(scenario,router,object(),config,algorithm)
    assert timed["replay_sha256"] == plain["replay_sha256"]
    assert timed["instrumentation"]["planning_decisions"] >= 1
    assert check_run(timed,scenario,config)["fixed_horizon"]


def test_latency_quantiles_and_fixed_selection():
    assert percentile([1.,2.,3.]) == pytest.approx({"p50":2.,"p95":2.9,"max":3.})
    assert CELLS == tuple((n,d) for n in (60,100,140,180) for d in (15,30,60))
    assert set(REPEATS) == {(60,15),(140,30),(180,15)}


@pytest.mark.parametrize("cell",CELLS)
def test_all_fixed_pairs_integrity_and_digest(cell):
    doc = json.loads((OUTPUT/f"n{cell[0]}_d{cell[1]}.json").read_text())
    assert replay_digest(doc["scenario"]) == doc["summary"]["scenario_sha256"]
    assert len(doc["scenario"]["tasks"]) == cell[0]
    assert doc["greedy"]["traffic"] == doc["alns"]["traffic"]
    for name in ("greedy","alns"):
        result = doc[name]
        # Instrumentation/runtime are intentionally outside operational digest.
        keys = ("baseline_version","algorithm","objective_contract","configuration","simulation","decisions","solution_history",
                "search_history","search_totals","estimated_solution_score_U_L_T","traffic","invariants","counts")
        assert replay_digest({k:result[k] for k in keys if k in result}) == result["replay_sha256"]
        assert all(doc["summary"]["integrity"][name].values())
        assert result["counts"]["invalid_plan_submissions"] == 0
        if cell in REPEATS:
            assert len(set(doc["summary"]["repeats"][name]["operational_digests"])) == 1
    for search,solution in zip(doc["alns"]["search_history"],doc["alns"]["solution_history"]):
        assert search["best_score"] == solution["estimated_solution_score_U_L_T"]
        assert search["attempted_iterations"] <= 40 and search["evaluation_requests"] <= 4000


def test_complete_matrix_and_protected_inputs():
    summary = json.loads((OUTPUT/"summary.json").read_text())
    assert summary["status"] == "PASS" and not summary["full_300_pairs_run"]
    assert [(r["tasks"],r["deadline_minutes"]) for r in summary["pairs"]] == list(CELLS)
    assert sum(summary["outcomes"].values()) == 12
    for path,digest in summary["protected_sha256"].items():
        assert sha256(ROOT/path) == digest
    for path,digest in summary["artifact_sha256"].items():
        assert sha256(OUTPUT/path) == digest
