"""Checkpoint/provenance guards and every cell of the locked 48-case subset."""
import copy
import json

import pytest

from ml.preprocess import ROOT, sha256
from simulation import run_alns as ar
from simulation.checks import replay_digest
from simulation.scenarios import serialize_scenario
from simulation import validate_alns_multiseed as ms


def historical_doc():
    return json.loads((ms.HISTORY/"n60_d15.json").read_text())


def test_runtime_and_measurements_do_not_enter_operational_digest():
    result = historical_doc()["alns"]
    expected = ms.operational_digest(result)
    result["runtime"]["planner_seconds"] += 10000
    result["instrumentation"]["per_dispatch"][0]["seconds"] += 10000
    assert ms.operational_digest(result) == expected
    result["simulation"]["kpi"]["unserved_tasks"] += 1
    assert ms.operational_digest(result) != expected


@pytest.mark.parametrize("corruption",["scenario","operational","summary","config"])
def test_reuse_rejects_changed_provenance(corruption):
    doc = historical_doc()
    config = json.loads(ar.CONFIG.read_text())
    model,graph,traffic = doc["summary"]["model_sha256"],doc["summary"]["graph_sha256"],copy.deepcopy(doc["alns"]["traffic"])
    if corruption == "scenario": doc["scenario"]["tasks"][0]["quantity"] += 1
    if corruption == "operational": doc["alns"]["simulation"]["kpi"]["unserved_tasks"] += 1
    if corruption == "summary": doc["summary"]["greedy"]["runtime"]["planner_seconds"] += 1
    if corruption == "config": config["search_seed"] += 1
    with pytest.raises(AssertionError):
        ms.check_document(doc,(60,15,11001,7301),config,model,graph,traffic)


def test_atomic_checkpoint_preserves_previous_file_until_replace(tmp_path):
    target = tmp_path/"checkpoint.json"
    ms.atomic_json(target,{"completed":["first"]})
    target.with_name(target.name+".tmp").write_text('{"interrupted":',encoding="utf-8")
    assert json.loads(target.read_text()) == {"completed":["first"]}
    ms.atomic_json(target,{"completed":["first","second"]})
    assert json.loads(target.read_text()) == {"completed":["first","second"]}


def test_exact_matrix_and_demand_invariance():
    assert len(ms.CELLS) == len(set(ms.CELLS)) == 48
    assert sum(c[2:] == (11001,7301) for c in ms.CELLS) == 12
    assert ms.CONTROLS == ((60,30,11002,7302),(100,60,11001,7301),(180,30,11002,7302))
    config = json.loads(ar.CONFIG.read_text())
    scenarios = [serialize_scenario(ms.scenario_for(c,config)) for c in ((60,15,11001,7301),(60,15,11001,7302),(60,60,11001,7301),(60,15,11002,7301))]
    stripped = lambda scenario:[{k:v for k,v in t.items() if k != "deadline"} for t in scenario["tasks"]]
    assert stripped(scenarios[0]) == stripped(scenarios[1]) == stripped(scenarios[2])
    assert stripped(scenarios[0]) != stripped(scenarios[3])


def test_verify_resume_does_not_launch_workers_or_overwrite_history(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs): raise AssertionError("Verify-only launched benchmark")
    monkeypatch.setattr(ms,"ProcessPoolExecutor",forbidden)
    before = sha256(ms.HISTORY/"summary.json")
    ms.run(tmp_path,verify_only=True)
    first = json.loads((tmp_path/"checkpoint.json").read_text())
    ms.run(tmp_path,verify_only=True)
    assert json.loads((tmp_path/"checkpoint.json").read_text()) == first
    assert sum(v["status"] == "REUSED" for v in first["pairs"].values()) == 12
    assert sha256(ms.HISTORY/"summary.json") == before


@pytest.mark.parametrize("cell",ms.CELLS)
def test_each_completed_case_hash_digest_and_integrity(cell):
    checkpoint = json.loads((ms.OUTPUT/"checkpoint.json").read_text())
    entry = checkpoint["pairs"][ms.cell_id(cell)]
    assert entry["status"] in ("REUSED","COMPLETED")
    path = ROOT/entry["path"]
    assert sha256(path) == entry["sha256"]
    doc = json.loads(path.read_text())
    row = doc["summary"]
    ms.check_document(doc,cell,json.loads(ar.CONFIG.read_text()),sha256(ROOT/"ml/artifacts/edge_speed_lightgbm.txt"),
                      sha256(ROOT/"data/road/manhattan_working.graphml"),row["traffic"])
    assert doc["greedy"]["traffic"]["seed"] == cell[-1]
    assert row["traffic"]["calibration_sha256"] == sha256(ROOT/"data/simulation/traffic_v2/calibration.json")
    assert replay_digest(doc["scenario"]) == row["scenario_sha256"]
    for name in ("greedy","alns"):
        kpi = doc[name]["simulation"]["kpi"]
        assert doc[name]["estimated_solution_score_U_L_T"][:2] == pytest.approx([kpi["unserved_tasks"],kpi["total_lateness_seconds"]],abs=1e-6)


def test_completed_subset_and_serial_control_replays():
    summary = json.loads((ms.OUTPUT/"summary.json").read_text())
    assert summary["status"] == "PASS"
    assert summary["completed_pairs"] == 48 and summary["historical_reused"] == 12 and summary["new_completed"] == 36
    assert sum(summary["outcomes"].values()) == 48 and not summary["full_300_pairs_run"]
    for control in summary["controls"].values():
        assert control["status"] == "COMPLETED"
        assert sha256(ROOT/control["path"]) == control["sha256"]
        orders = control["row"]["orders"]
        assert [o["order"] for o in orders] == [["greedy","alns"],["alns","greedy"]]
        for name in ("greedy","alns"):
            assert orders[0]["runs"][name]["replay_sha256"] == orders[1]["runs"][name]["replay_sha256"]
    manifest = json.loads((ms.OUTPUT/"manifest.json").read_text())
    ms.ensure_frozen(manifest["protected_sha256"])
