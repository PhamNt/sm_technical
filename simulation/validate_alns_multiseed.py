"""Resumable fixed 48-pair validation, reusing verified historical 12 pairs.

python -m simulation.validate_alns_multiseed
python -m simulation.validate_alns_multiseed --verify-only

Two process-isolated workers; no planner/traffic/model parameter changes.
Three predeclared sequential GA/AG controls run after the workers finish.
"""
import argparse
import csv
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import osmnx as ox

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from simulation import run_alns as ar
from simulation.checks import replay_digest
from simulation.run_greedy import make_traffic
from simulation.scenarios import serialize_scenario
from simulation.validate_alns_experiments import OUTPUT as HISTORY, check_run, compact, timed_run

OUTPUT = ROOT/"data/simulation/phase7_multiseed"
CELLS = tuple((n,d,g,t) for n in (60,100,140,180) for d in (15,30,60) for g in (11001,11002) for t in (7301,7302))
CONTROLS = ((60,30,11002,7302),(100,60,11001,7301),(180,30,11002,7302))
WORKERS = 2
OPERATIONAL_KEYS = ("baseline_version","algorithm","objective_contract","configuration","simulation","decisions","solution_history",
                    "search_history","search_totals","estimated_solution_score_U_L_T","traffic","invariants","counts")


def atomic_json(path, document):
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("w",encoding="utf-8") as stream:
        json.dump(document,stream,allow_nan=False,separators=(",",":"))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def cell_id(cell):
    n,d,g,t = cell
    return f"n{n}_d{d}_g{g}_t{t}"


def scenario_for(cell, configuration):
    n,d,g,t = cell
    local = {**configuration,"pilot_additional_cases":[{"tasks":n,"deadline_minutes":d,"demand_seed":g,"traffic_seed":t}]}
    return ar.pilot_scenarios(local)[-1]


def operational_digest(result):
    return replay_digest({k:result[k] for k in OPERATIONAL_KEYS if k in result})


def check_document(doc, cell, configuration, model_hash, graph_hash, traffic_info):
    scenario = scenario_for(cell,configuration)
    expected = serialize_scenario(scenario)
    assert doc["scenario"] == expected, "Scenario mismatch"
    assert doc["summary"]["scenario_sha256"] == replay_digest(expected)
    assert doc["summary"]["model_sha256"] == model_hash
    assert doc["summary"]["graph_sha256"] == graph_hash
    for name in ("greedy","alns"):
        result = doc[name]
        assert operational_digest(result) == result["replay_sha256"], "Operational digest mismatch"
        assert result["traffic"] == traffic_info, "Traffic realization mismatch"
        check_run(result,scenario,configuration)
        assert doc["summary"][name] == compact(result), "Summary/result mismatch"
    assert doc["alns"]["configuration"] == configuration
    assert doc["summary"]["search_seed"] == 9101
    n,d,g,t = cell
    for key,value in (("tasks",n),("deadline_minutes",d),("demand_seed",g),("traffic_seed",t)):
        assert doc["summary"][key] == value
    return scenario


def pair_row(scenario, cell, g, a, routing):
    n,d,demand,traffic = cell
    gi,ai = check_run(g,scenario,json.loads(ar.CONFIG.read_text())),check_run(a,scenario,json.loads(ar.CONFIG.read_text()))
    assert g["traffic"] == a["traffic"]
    gk,ak = g["simulation"]["kpi"],a["simulation"]["kpi"]
    go,ao = tuple(gk["objective_lex_U_L_T"]),tuple(ak["objective_lex_U_L_T"])
    return {"tasks":n,"deadline_minutes":d,"total_parcels":sum(t.quantity for t in scenario.tasks),
            "scenario_id":scenario.scenario_id,"scenario_sha256":replay_digest(serialize_scenario(scenario)),
            "demand_seed":demand,"traffic_seed":traffic,"search_seed":9101,"model_sha256":routing.model_sha256,
            "graph_sha256":routing.graph_sha256,"traffic":a["traffic"],"greedy":compact(g),"alns":compact(a),
            "delta_alns_minus_greedy":{k:ak[k]-v for k,v in gk.items() if type(v) in (int,float) and type(ak[k]) in (int,float)},
            "alns_lexicographic_outcome":"win" if ao < go else "loss" if ao > go else "tie",
            "integrity":{"greedy":gi,"alns":ai}}


def worker_pair(cell, configuration, output_string, manifest_id):
    output = Path(output_string)
    progress = output/"progress"/(cell_id(cell)+".json")
    def update(stage, **extra):
        atomic_json(progress,{"cell":list(cell),"stage":stage,"utc":datetime.now(timezone.utc).isoformat(),**extra})
    try:
        update("initializing")
        routing = RoutingService.from_artifacts()
        graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
        scenario = scenario_for(cell,configuration)
        original_hash = replay_digest(serialize_scenario(scenario))
        update("greedy_running")
        g = timed_run(scenario,routing,graph,configuration,"greedy")
        check_run(g,scenario,configuration)
        update("alns_running",completed_greedy_digest=g["replay_sha256"],greedy_runtime=g["runtime"])
        a = timed_run(scenario,routing,graph,configuration,"alns")
        row = pair_row(scenario,cell,g,a,routing)
        assert original_hash == replay_digest(serialize_scenario(scenario))
        document = {"manifest_id":manifest_id,"scenario":serialize_scenario(scenario),"summary":row,"greedy":g,"alns":a,
                    "execution":"new pair, two process-isolated workers; fresh RoutingService per pair, shared within G then A"}
        path = output/"pairs"/(cell_id(cell)+".json")
        atomic_json(path,document)
        update("pair_completed",path=path.relative_to(ROOT).as_posix(),sha256=sha256(path))
        return {"path":path.relative_to(ROOT).as_posix(),"sha256":sha256(path),"row":row}
    except BaseException as error:
        update("failed",error=repr(error))
        raise


def flat_rows(entries):
    rows = []
    for key,entry in entries.items():
        if entry["status"] not in ("REUSED","COMPLETED"):
            continue
        row = entry["row"]
        record = {"case_id":key,"origin":entry["origin"],"artifact_path":entry["path"],"artifact_sha256":entry["sha256"],
                  **{k:row[k] for k in ("tasks","deadline_minutes","demand_seed","traffic_seed","search_seed","total_parcels","scenario_sha256","model_sha256","graph_sha256","alns_lexicographic_outcome")},
                  "calibration_sha256":row["traffic"]["calibration_sha256"],"traffic_realization_id":row["traffic"]["realization_id"]}
        for name in ("greedy","alns"):
            result = row[name]
            for group in ("kpi","runtime","counts"):
                record.update({f"{name}_{k}":v for k,v in result[group].items() if type(v) in (int,float)})
            record.update({f"{name}_decision_{k}_seconds":v for k,v in result["latency"]["planning_decision_latency_seconds"].items()})
            record[f"{name}_planning_decisions"] = result["latency"]["planning_decisions"]
        record.update({"delta_"+k:v for k,v in row["delta_alns_minus_greedy"].items()})
        for k,v in row["greedy"]["runtime"].items():
            if k in row["alns"]["runtime"]: record["delta_"+k] = row["alns"]["runtime"][k]-v
        record.update({"alns_search_"+k:v for k,v in row["alns"]["search_totals"].items() if type(v) in (int,float)})
        rows.append(record)
    return rows


def export(output, checkpoint, manifest):
    entries = checkpoint["pairs"]
    rows = flat_rows(entries)
    if rows:
        csv_path = output/"pairs.csv"
        temporary = csv_path.with_name("pairs.csv.tmp")
        with temporary.open("w",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader(); writer.writerows(rows)
        temporary.replace(csv_path)
    complete = sum(e["status"] in ("REUSED","COMPLETED") for e in entries.values())
    controls_done = sum(e.get("status") == "COMPLETED" for e in checkpoint["controls"].values())
    summary = {"status":"PASS" if complete == 48 and controls_done == len(CONTROLS) else checkpoint["status"],
               "completed_pairs":complete,"expected_pairs":48,"historical_reused":sum(e["status"] == "REUSED" for e in entries.values()),
               "new_completed":sum(e["status"] == "COMPLETED" for e in entries.values()),
               "pair_statuses":dict(Counter(e["status"] for e in entries.values())),
               "outcomes":dict(Counter(r["alns_lexicographic_outcome"] for r in rows)),
               "pairs":[{"case_id":k,**e["row"],"origin":e["origin"],"path":e["path"],"artifact_sha256":e["sha256"]}
                        for k,e in entries.items() if e["status"] in ("REUSED","COMPLETED")],
               "controls":checkpoint["controls"],"manifest_id":replay_digest(manifest),"full_300_pairs_run":False,
               "statistical_scope":"48 crossed cases; two demand and two traffic seeds, correlated repeated scenarios, no 48-independent-sample or significance claim"}
    atomic_json(output/"summary.json",summary)
    atomic_json(output/"checkpoint.json",checkpoint)


def run_control(cell, entry, configuration, output, manifest_id):
    primary = json.loads((ROOT/entry["path"]).read_text())
    scenario = scenario_for(cell,configuration)
    graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    orders = []
    for order in (("greedy","alns"),("alns","greedy")):
        # Fresh independent service for each order, same cold cache at start.
        routing = RoutingService.from_artifacts()
        runs = {}
        for name in order:
            before = routing.cached_snapshot_count
            result = timed_run(scenario,routing,graph,configuration,name)
            check_run(result,scenario,configuration)
            assert result["replay_sha256"] == primary[name]["replay_sha256"], "Control replay mismatch"
            runs[name] = {**compact(result),"cache_snapshots_before":before,"cache_snapshots_after":routing.cached_snapshot_count}
        orders.append({"order":list(order),"runs":runs})
    doc = {"manifest_id":manifest_id,"cell":list(cell),"scenario_sha256":primary["summary"]["scenario_sha256"],
           "orders":orders,"operational_replays_match_primary":True,
           "protocol":"Serial controls after primary worker pool exits; fresh service/cold snapshot cache at each order start; shared service within order; fixed GA then AG, not randomized, one replicate per order"}
    path = output/"controls"/(cell_id(cell)+".json")
    atomic_json(path,doc)
    return {"status":"COMPLETED","path":path.relative_to(ROOT).as_posix(),"sha256":sha256(path),"row":doc}


def ensure_frozen(protected):
    for path,digest in protected.items():
        assert sha256(ROOT/path) == digest, f"Protected file changed: {path}"


def run(output=OUTPUT, verify_only=False):
    for sub in ("pairs","progress","controls"):
        (output/sub).mkdir(parents=True,exist_ok=True)
    configuration = json.loads(ar.CONFIG.read_text())
    exp = json.loads((ROOT/"config/dispatch_experiments.json").read_text())
    assert exp["additional_workloads"] == [60,100,140,180] and exp["ready_to_deadline_minutes"] == [15,30,60]
    assert set((11001,11002)) <= set(exp["task_generation_seeds"]) and set((7301,7302)) <= set(exp["traffic_seeds"])
    assert configuration["search_seed"] == 9101
    historical = json.loads((HISTORY/"summary.json").read_text())
    assert historical["status"] == "PASS" and len(historical["pairs"]) == 12
    protected = {**historical["protected_sha256"],**{p.relative_to(ROOT).as_posix():sha256(p) for p in HISTORY.iterdir() if p.is_file()}}
    protected["simulation/validate_alns_multiseed.py"] = sha256(ROOT/"simulation/validate_alns_multiseed.py")
    ensure_frozen(historical["protected_sha256"])
    for filename,digest in historical["artifact_sha256"].items():
        assert sha256(HISTORY/filename) == digest
    manifest = {"version":"phase7_multiseed_48_v1","cells":[list(c) for c in CELLS],"controls":[list(c) for c in CONTROLS],
                "configuration":configuration,"workers":WORKERS,"protected_sha256":protected,
                "runtime_policy":"Historical 12 are reused serial timings. New 36 run with two isolated processes, fresh RoutingService per pair, shared G then A within each pair. Do not pool these as controlled speedup estimates. Sequential GA/AG controls follow after all primary workers finish.",
                "resource_policy":"At most two active pairs; atomic checkpoint per completed pair; interrupted partial pairs explicitly recorded and may rerun, verified completed pairs never rerun; stop submitting on any exception/correctness failure.",
                "full_300_pairs_run":False}
    manifest_path = output/"manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, "Resume provenance/config changed"
    else:
        atomic_json(manifest_path,manifest)
    manifest_id = replay_digest(manifest)
    checkpoint_path = output/"checkpoint.json"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        assert checkpoint["manifest_id"] == manifest_id
    else:
        checkpoint = {"manifest_id":manifest_id,"status":"RUNNING","pairs":{cell_id(c):{"status":"PENDING","attempts":0} for c in CELLS},
                      "controls":{cell_id(c):{"status":"PENDING"} for c in CONTROLS}}
    graph = ox.load_graphml(ROOT/"data/road/manhattan_working.graphml")
    traffic_infos = {t:make_traffic(graph,"v2",t)[1] for t in (7301,7302)}
    model_hash,graph_hash = sha256(ROOT/"ml/artifacts/edge_speed_lightgbm.txt"),sha256(ROOT/"data/road/manhattan_working.graphml")
    for cell in CELLS:
        key = cell_id(cell)
        entry = checkpoint["pairs"][key]
        is_historical = cell[2:] == (11001,7301)
        path = HISTORY/f"n{cell[0]}_d{cell[1]}.json" if is_historical else output/"pairs"/(key+".json")
        if path.exists():
            digest = sha256(path)
            if entry.get("sha256"): assert entry["sha256"] == digest, "Completed artifact changed"
            if is_historical: assert digest == historical["artifact_sha256"][path.name]
            doc = json.loads(path.read_text())
            check_document(doc,cell,configuration,model_hash,graph_hash,traffic_infos[cell[3]])
            if not is_historical: assert doc["manifest_id"] == manifest_id
            checkpoint["pairs"][key] = {"status":"REUSED" if is_historical else "COMPLETED","origin":"historical" if is_historical else "new",
                "path":path.relative_to(ROOT).as_posix(),"sha256":digest,"row":doc["summary"],"attempts":entry["attempts"]}
        elif entry["status"] in ("REUSED","COMPLETED"):
            raise AssertionError("Verified completed pair artifact missing")
        elif entry["status"] == "RUNNING":
            entry.update(status="INCOMPLETE",reason="Interrupted prior invocation; no complete artifact")
    for cell in CONTROLS:
        key = cell_id(cell)
        path = output/"controls"/(key+".json")
        if path.exists():
            doc = json.loads(path.read_text())
            assert doc["manifest_id"] == manifest_id and doc["operational_replays_match_primary"]
            old = checkpoint["controls"][key]
            if old.get("sha256"): assert old["sha256"] == sha256(path)
            checkpoint["controls"][key] = {"status":"COMPLETED","path":path.relative_to(ROOT).as_posix(),"sha256":sha256(path),"row":doc}
    export(output,checkpoint,manifest)
    pending = [c for c in CELLS if checkpoint["pairs"][cell_id(c)]["status"] not in ("REUSED","COMPLETED")]
    print(json.dumps({"verified_completed":48-len(pending),"pending":len(pending),"verify_only":verify_only}),flush=True)
    if verify_only:
        return
    assert shutil.disk_usage(output).free > 2_000_000_000, "Insufficient output disk space"
    if pending:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            active = {}
            def submit(cell):
                entry = checkpoint["pairs"][cell_id(cell)]
                entry.update(status="RUNNING",attempts=entry["attempts"]+1)
                export(output,checkpoint,manifest)
                active[pool.submit(worker_pair,cell,configuration,str(output),manifest_id)] = cell
                print(json.dumps({"starting":list(cell)}),flush=True)
            remaining = iter(pending)
            for _ in range(min(WORKERS,len(pending))): submit(next(remaining))
            while active:
                done,_ = wait(active,timeout=30,return_when=FIRST_COMPLETED)
                if not done:
                    print(json.dumps({"heartbeat_active":[list(c) for c in active.values()]}),flush=True)
                    continue
                for future in done:
                    cell = active.pop(future)
                    key = cell_id(cell)
                    try:
                        result = future.result()
                        ensure_frozen(protected)
                        entry = checkpoint["pairs"][key]
                        entry.update(status="COMPLETED",origin="new",**result)
                        export(output,checkpoint,manifest)
                        print(json.dumps({"completed":list(cell),"outcome":result["row"]["alns_lexicographic_outcome"],"G":result["row"]["greedy"]["kpi"]["objective_lex_U_L_T"],"A":result["row"]["alns"]["kpi"]["objective_lex_U_L_T"]}),flush=True)
                    except BaseException as error:
                        checkpoint["pairs"][key].update(status="FAILED",error=repr(error))
                        checkpoint["status"] = "PARTIAL"
                        export(output,checkpoint,manifest)
                        for queued in active: queued.cancel()
                        raise
                for _ in done:
                    cell = next(remaining,None)
                    if cell is not None: submit(cell)
    checkpoint["status"] = "RUNNING"
    for cell in CONTROLS:
        key = cell_id(cell)
        if checkpoint["controls"][key]["status"] == "COMPLETED": continue
        print(json.dumps({"sequential_control_start":list(cell)}),flush=True)
        checkpoint["controls"][key] = {"status":"RUNNING"}
        export(output,checkpoint,manifest)
        try:
            checkpoint["controls"][key] = run_control(cell,checkpoint["pairs"][key],configuration,output,manifest_id)
            ensure_frozen(protected)
        except BaseException as error:
            checkpoint["controls"][key] = {"status":"FAILED","error":repr(error)}
            checkpoint["status"] = "PARTIAL"
            export(output,checkpoint,manifest)
            raise
        export(output,checkpoint,manifest)
        print(json.dumps({"sequential_control_completed":list(cell)}),flush=True)
    checkpoint["status"] = "PASS"
    export(output,checkpoint,manifest)
    print(json.dumps({"status":"PASS","pairs":48,"new_pairs":36,"controls":3}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    run(verify_only=args.verify_only)
