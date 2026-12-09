"""Small paired predictor/optimizer ablation; default is one 30-task smoke case."""
import argparse
import copy
import json
import math
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.routing.service import RoutingService
from ml.edge_speed import edge_seconds, feature_frame, local_departure, support_flags
from ml.preprocess import ROOT, sha256
from simulation import run_alns as ar
from simulation import run_greedy_fleet as gr
from simulation.checks import replay_digest
from simulation.domain import utc_time
from simulation.engine import PlanningAPI
from simulation.scenarios import generate_scenario, load_scenarios, serialize_scenario
from simulation.traffic_v2 import IndependentTrafficV2
from simulation.validate_alns_experiments import check_run, timed_run


OUTPUT = ROOT / "data/simulation/extended_evaluation/ablation"
METADATA = ROOT / "ml/artifacts/edge_speed_metadata.json"
PILOT_DEMAND_SEEDS = (11001, 11002)
PILOT_TRAFFIC_SEEDS = (7301,)


class ConstantTrainPredictor:
    """Constant TRAIN median; shared feature-support diagnostics, no fitted model."""

    def __init__(self, metadata):
        self.speed = float(metadata["protocols"]["temporal"]["baseline_mph"])
        assert self.speed == 14.253 and np.isfinite(self.speed) and self.speed > 0
        self.names = list(metadata["feature_names"])
        self.profile = copy.deepcopy(metadata["protocols"]["temporal"]["train_support"])
        self.bbox = copy.deepcopy(metadata["bbox"])
        specification = {
            "predictor": "constant_train_median_v1", "speed_mph": self.speed,
            "source": "ml/artifacts/edge_speed_metadata.json:protocols.temporal.baseline_mph",
            "source_metadata_sha256": sha256(METADATA), "feature_names": self.names,
            "temporal_training_calendar_range": metadata["temporal_training_calendar_range"],
            "conversion": "length_m / (speed_mph * 0.44704)",
            "ood_policy": "Shared TRAIN feature/class/location/calendar diagnostics; constant speed unchanged",
            "train_support": self.profile, "bbox": self.bbox,
        }
        # Routing's model_sha256 field identifies this specification, not a LightGBM file.
        self.metadata = {**specification, "model_sha256": replay_digest(specification),
                         "identity_basis": "SHA256 of canonical constant predictor specification"}

    def predict_batch(self, edges, departure_datetime):
        edges = pd.DataFrame(edges).reset_index(drop=True)
        assert "edge_id" in edges and not edges.edge_id.duplicated().any()
        if isinstance(departure_datetime, (list, tuple, pd.Series, pd.DatetimeIndex)):
            times = [local_departure(t) for t in departure_datetime]
        else:
            times = [local_departure(departure_datetime)] * len(edges)
        features = feature_frame(edges, times, self.names)
        flags = support_flags(features, self.profile, self.bbox)
        low, high = self.metadata["temporal_training_calendar_range"]
        for i, time in enumerate(times):
            if not pd.Timestamp(low) <= time <= pd.Timestamp(high):
                flags[i].append("outside_training_calendar_range")
        speeds = np.full(len(edges), self.speed)
        return pd.DataFrame({"edge_id": edges.edge_id,
                             "predicted_speed_mph": speeds,
                             "predicted_travel_time_seconds": edge_seconds(features.length_m.to_numpy(), speeds),
                             "ood_flags": flags})


def frozen_files():
    """Hash code and persisted experiment results, never parse large pair documents."""
    paths = []
    for folder in ("backend", "simulation", "ml", "config", "research"):
        paths.extend(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".json", ".txt", ".joblib"))
    paths.extend((ROOT / "data/scenarios").glob("*.json"))
    for folder in ("final_validation", "phase7_multiseed", "phase7_validation"):
        paths.extend(p for p in (ROOT / "data/simulation" / folder).rglob("*") if p.is_file())
    paths.extend((ROOT / "data/simulation/traffic_v2").glob("*.json"))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(paths))}


def guarded_run(scenario, routing, graph, configuration, algorithm):
    """Exercise unchanged runners while rejecting execution-field reads in dispatch."""
    cls = gr.FleetGreedyDispatcher if algorithm == "greedy" else ar.ALNSOnlineDispatcher
    dispatch, state = cls.dispatch, PlanningAPI.state
    planning = [False]
    counts = {"dispatch_calls": 0, "observation_checks": 0, "execution_field_reads_during_dispatch": 0}

    def guarded_dispatch(self):
        assert not planning[0]
        counts["dispatch_calls"] += 1
        planning[0] = True
        try:
            return dispatch(self)
        finally:
            planning[0] = False

    def observed_state(self):
        result = state(self)
        counts["observation_checks"] += 1
        assert all(utc_time(t["release_time"]) <= utc_time(result["now"])
                   and t["status"] != "UNRELEASED" for t in result["tasks"])
        assert len({t["task_id"] for t in result["tasks"]}) == len(result["tasks"])
        return result

    def guarded_traffic(method):
        def call(self, *args, **kwargs):
            if planning[0]:
                counts["execution_field_reads_during_dispatch"] += 1
                raise AssertionError("Planner read independent execution traffic")
            return method(self, *args, **kwargs)
        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(cls, "dispatch", guarded_dispatch))
        stack.enter_context(patch.object(PlanningAPI, "state", observed_state))
        for name in ("traverse_seconds", "distance_during", "speed_mps", "mean_speed_mps", "_knot"):
            stack.enter_context(patch.object(IndependentTrafficV2, name,
                                           guarded_traffic(getattr(IndependentTrafficV2, name))))
        result = timed_run(scenario, routing, graph, configuration, algorithm)
    validation = check_run(result, scenario, configuration)
    tasks = result["simulation"]["state"]["tasks"]
    assert len({t["task_id"] for t in tasks}) == len(scenario.tasks)
    objective = result["simulation"]["kpi"]["objective_lex_U_L_T"]
    assert len(objective) == 3 and all(np.isfinite(v) and v >= 0 for v in objective)
    assert objective[0] == int(objective[0]) <= len(scenario.tasks)
    assert counts["dispatch_calls"] > 0 and counts["observation_checks"] > 0
    return result, {**validation, **counts, "valid_U_L_T": True}


def run(task_counts=(30,), output=OUTPUT):
    output = Path(output).resolve()
    assert output.is_relative_to(OUTPUT.resolve()), "Output must stay inside ablation directory"
    assert not output.exists(), "Refuse to overwrite existing ablation output"
    before = frozen_files()
    source = RoutingService.from_artifacts()  # Existing model/input/location hash checks.
    metadata = json.loads(METADATA.read_text())
    for name, digest in metadata["input_sha256"].items():
        assert sha256(ROOT / name) == digest, f"Locked input mismatch: {name}"
    verification_path = ROOT / "data/simulation/final_validation/verification.json"
    verification = json.loads(verification_path.read_text())
    assert verification["status"] == "PASS" and verification["completed_pairs"] == 300
    for name, digest in verification["output_sha256"].items():
        assert sha256(verification_path.parent / name) == digest
    baseline = ConstantTrainPredictor(metadata)
    assert baseline.metadata["model_sha256"] != source.model_sha256
    configuration = json.loads(ar.CONFIG.read_text())
    originals = {len(s.tasks): s for s in load_scenarios()}
    assert len(task_counts) == len(set(task_counts)) and set(task_counts) <= set(originals)
    simulation_config = json.loads((ROOT / "config/simulation.json").read_text())

    def service(predictor):
        provenance = {"graph_sha256": source.graph_sha256, "feature_sha256": source.feature_sha256,
                      "model_sha256": predictor.metadata["model_sha256"]}
        return RoutingService(source._graph, source._features, predictor, source.list_locations(),
                              source.graph_sha256, source.feature_sha256, provenance)

    # Feature/conversion/OOD/snapshot smoke before any full scenario execution.
    departure = originals[task_counts[0]].start_time
    base_prediction = baseline.predict_batch(source._features, departure)
    ml_prediction = source.predictor.predict_batch(source._features, departure)
    assert base_prediction.edge_id.tolist() == source._features.edge_id.tolist() == ml_prediction.edge_id.tolist()
    assert base_prediction.ood_flags.tolist() == ml_prediction.ood_flags.tolist()
    assert np.allclose(base_prediction.predicted_travel_time_seconds,
                       source._features.length_m.to_numpy() / (14.253 * .44704), rtol=1e-12)
    probe_base, probe_ml = service(baseline), service(source.predictor)
    assert probe_base._cache is not probe_ml._cache
    assert probe_base.snapshot(departure).snapshot_id != probe_ml.snapshot(departure).snapshot_id
    output.mkdir(parents=True)
    summary = {"status": "RUNNING", "tasks": list(task_counts), "configuration": configuration,
               "predictors": {"constant_train": baseline.metadata,
                              "lightgbm": {"model_sha256": source.model_sha256, "metadata_sha256": sha256(METADATA)}},
               "protected_sha256_before": before, "cases": [],
               "preflight": {"artifact_hashes_valid": True, "original_300_verification_valid": True,
                             "edge_schema_conversion_ood_valid": True, "separate_cache_and_identity": True},
               "historical_comparison": "Not performed; no equivalence assumed",
               "timing_policy": "Serial A/B/C/D, fresh empty RoutingService cache per configuration; replay A uses its warm cache. Runtime is descriptive, no controlled speedup claim.",
               "scope": "Small ablation only; Traffic V2 synthetic execution; no stress test or batch expansion"}
    def save():
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    save()
    for n in task_counts:
        original = originals[n]
        demand = serialize_scenario(original)
        demand.pop("provenance")
        demand_hash = replay_digest(demand)
        scenario_hash = replay_digest(serialize_scenario(original))
        case = {"tasks": n, "scenario_id": original.scenario_id, "demand_sha256": demand_hash,
                "source_scenario_sha256": scenario_hash,
                "effective_demand_seed": simulation_config["scenario_seed"] + n,
                "traffic_seed": original.traffic_seed, "runs": {}}
        world = None
        for label, optimizer, kind in (("A", "greedy", "constant_train"), ("B", "greedy", "lightgbm"),
                                        ("C", "alns", "constant_train"), ("D", "alns", "lightgbm")):
            predictor = baseline if kind == "constant_train" else source.predictor
            routing = service(predictor)
            assert routing.cached_snapshot_count == 0
            scenario = replace(copy.deepcopy(original), provenance={**original.provenance,
                               "model_sha256": routing.model_sha256})
            physical = serialize_scenario(scenario)
            physical.pop("provenance")
            assert replay_digest(physical) == demand_hash
            result, validation = guarded_run(scenario, routing, source._graph, configuration, optimizer)
            if world is None:
                world = result["traffic"]
            assert result["traffic"] == world and world["seed"] == original.traffic_seed
            filename = f"{original.scenario_id}_{label}.json"
            document = {"label": label, "optimizer": optimizer, "predictor": kind,
                        "predictor_identity": routing.model_sha256,
                        "demand_sha256": demand_hash, "scenario": serialize_scenario(scenario),
                        "validation": validation, "result": result}
            (output / filename).write_text(json.dumps(document, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            row = {"optimizer": optimizer, "predictor": kind, "predictor_identity": routing.model_sha256,
                   "objective_U_L_T": result["simulation"]["kpi"]["objective_lex_U_L_T"],
                   "estimated_U_L_T": result["estimated_solution_score_U_L_T"],
                   "validation": validation, "traffic": world, "path": filename,
                   "sha256": sha256(output / filename), "replay_sha256": result["replay_sha256"],
                   "runtime": result["runtime"]}
            if label == "A":
                repeated, repeated_validation = guarded_run(copy.deepcopy(scenario), routing, source._graph,
                                                            configuration, optimizer)
                assert repeated["replay_sha256"] == result["replay_sha256"]
                row["warm_cache_replay"] = {"verified": True, "replay_sha256": repeated["replay_sha256"],
                                            "validation": repeated_validation}
            case["runs"][label] = row
            print(json.dumps({"tasks": n, "label": label, "U_L_T": row["objective_U_L_T"],
                              "validation": "PASS"}), flush=True)
        assert replay_digest(serialize_scenario(original)) == scenario_hash
        summary["cases"].append(case)
        save()
    after = frozen_files()
    assert before == after, "Protected code, inputs or original results changed"
    summary.update(status="PASS", protected_unchanged=True, protected_file_count=len(before))
    save()
    print(json.dumps({"status": "PASS", "cases": len(summary["cases"]),
                      "protected_files": len(before), "output": str(output)}), flush=True)


def demand_digest(scenario):
    physical = serialize_scenario(scenario)
    for key in ("provenance", "scenario_id", "traffic_seed"):
        physical.pop(key)
    return replay_digest(physical)


def seeded_scenarios(task_counts, demand_seeds, traffic_seeds, deadline_minutes):
    """Use the existing generator and its effective-seed convention, without simulation."""
    assert deadline_minutes > 0
    for values in (task_counts, demand_seeds, traffic_seeds):
        assert values and len(values) == len(set(values))
    base = json.loads((ROOT / "config/simulation.json").read_text())
    cases = []
    for n in task_counts:
        for g in demand_seeds:
            for t in traffic_seeds:
                config = {**base, "scenario_seed": g - n, "traffic_seed": t}
                original = generate_scenario(n, config)
                tasks = tuple(replace(task, deadline=task.ready_time + timedelta(minutes=deadline_minutes))
                              for task in original.tasks)
                original = replace(original, scenario_id=f"ablation_n{n}_d{deadline_minutes}_g{g}_t{t}", tasks=tasks)
                assert all((task.deadline - task.ready_time).total_seconds() == deadline_minutes * 60
                           for task in original.tasks)
                cases.append({"scenario_id": original.scenario_id, "workload": n, "deadline_minutes": deadline_minutes,
                              "demand_seed": g, "traffic_seed": t, "scenario": original,
                              "demand_sha256": demand_digest(original),
                              "tasks_sha256": replay_digest(serialize_scenario(original)["tasks"])})
    return cases


def generation_smoke(task_counts, demand_seeds, traffic_seeds, deadline_minutes):
    cases = seeded_scenarios(task_counts, demand_seeds, traffic_seeds, deadline_minutes)
    repeated = seeded_scenarios(task_counts, demand_seeds, traffic_seeds, deadline_minutes)
    assert [replay_digest(serialize_scenario(c["scenario"])) for c in cases] == [
        replay_digest(serialize_scenario(c["scenario"])) for c in repeated]
    for n in task_counts:
        # Check task contents, not an ID or seed field that merely changes a hash.
        assert len({c["tasks_sha256"] for c in cases if c["workload"] == n}) == len(demand_seeds)
        for g in demand_seeds:
            assert len({c["demand_sha256"] for c in cases
                        if c["workload"] == n and c["demand_seed"] == g}) == 1
    return cases


def commit_forecast(scenario, result):
    deadlines = {task.task_id: task.deadline for task in scenario.tasks}
    forecasts = {tid: utc_time(at) for decision in result["decisions"]
                 for tid, at in decision["predicted_pickup_completions"].items()}
    assert len(forecasts) == sum(len(d["predicted_pickup_completions"]) for d in result["decisions"])
    assert set(forecasts) <= set(deadlines)
    served = {tid: at for tid, at in forecasts.items() if at <= scenario.horizon}
    score = [len(deadlines) - len(served),
             math.fsum(max(0., (at - deadlines[tid]).total_seconds()) for tid, at in served.items()),
             math.fsum(d["predicted_travel_seconds"] for d in result["decisions"])]
    assert math.isclose(score[1], math.fsum(d["predicted_lateness_seconds"] for d in result["decisions"]), abs_tol=1e-6)
    assert math.isclose(score[2], result["estimated_solution_score_U_L_T"][2], abs_tol=1e-6)
    return score


def paired_effects(rows):
    groups = {}
    for row in rows:
        if row["validation_status"] == "PASS":
            groups.setdefault(row["scenario_id"], {})[row["label"]] = row

    def score(row):
        return tuple(row[k] for k in ("executed_U", "executed_L_seconds", "executed_T_seconds"))

    def same_ul(a, b):
        return a[0] == b[0] and math.isclose(a[1], b[1], rel_tol=0, abs_tol=1e-6)

    effects = {}
    for name, first, second in (("predictor_greedy", "A", "B"), ("predictor_alns", "C", "D"),
                                 ("optimizer_constant", "A", "C"), ("optimizer_lightgbm", "B", "D")):
        item = {"first": first, "second": second, "win_tie_loss_second_vs_first": [0, 0, 0],
                "T_effects_only_when_U_L_equivalent": []}
        for scenario_id, group in groups.items():
            if first not in group or second not in group:
                continue
            a, b = score(group[first]), score(group[second])
            index = 0 if b < a else 1 if b == a else 2
            item["win_tie_loss_second_vs_first"][index] += 1
            if same_ul(a, b):
                item["T_effects_only_when_U_L_equivalent"].append({
                    "scenario_id": scenario_id, "delta_seconds_second_minus_first": b[2] - a[2],
                    "reduction_percent": 100 * (a[2] - b[2]) / a[2] if a[2] else None})
        effects[name] = item
    interactions = []
    for scenario_id, group in groups.items():
        if set(group) != set("ABCD"):
            continue
        a, b, c, d = (score(group[label]) for label in "ABCD")
        comparable = all(same_ul(a, value) for value in (b, c, d))
        interactions.append({"scenario_id": scenario_id, "U_L_equivalent_all_four": comparable,
                             "T_difference_in_differences_seconds": (d[2] - c[2]) - (b[2] - a[2]) if comparable else None})
    return {"pairs": effects, "interaction": interactions,
            "interaction_definition": "(T_D - T_C) - (T_B - T_A); descriptive only when all four U/L equivalent",
            "comparison_policy": "Exact lexicographic executed U,L,T. T interpretation requires same U and |delta L|<=1e-6 seconds. No tuple sums/means."}


def run_multiseed(task_counts, demand_seeds, traffic_seeds, deadline_minutes, output):
    started = time.perf_counter()
    output = Path(output).resolve()
    assert output.is_relative_to(OUTPUT.resolve()) and not output.exists(), "Refuse overwrite or output outside ablation"
    cases = generation_smoke(task_counts, demand_seeds, traffic_seeds, deadline_minutes)
    plan = {"workloads": list(task_counts), "demand_seeds_per_workload": list(demand_seeds),
            "traffic_seeds": list(traffic_seeds), "deadline_after_ready_minutes": deadline_minutes,
            "scenarios": len(cases), "runs": 4 * len(cases), "configuration_order": list("ABCD"),
            "selection": "Fixed before execution; reused registered experiment seeds, not fresh held-out seeds",
            "generation": "generate_scenario(n, scenario_seed=demand_seed-n); replace deadline with ready+offset",
            "replays": 0}
    before = frozen_files()
    # Protect previous extended artifacts as well, without embedding their hashes in summaries.
    previous = {p.relative_to(ROOT).as_posix(): sha256(p) for p in OUTPUT.rglob("*") if p.is_file()}
    source = RoutingService.from_artifacts()
    metadata = json.loads(METADATA.read_text())
    for name, digest in metadata["input_sha256"].items():
        assert sha256(ROOT / name) == digest, f"Locked input mismatch: {name}"
    verification_path = ROOT / "data/simulation/final_validation/verification.json"
    verification = json.loads(verification_path.read_text())
    assert verification["status"] == "PASS" and verification["completed_pairs"] == 300
    for name, digest in verification["output_sha256"].items():
        assert sha256(verification_path.parent / name) == digest
    baseline = ConstantTrainPredictor(metadata)
    assert baseline.metadata["model_sha256"] != source.model_sha256
    configuration = json.loads(ar.CONFIG.read_text())
    identities = {"constant_train": baseline.metadata["model_sha256"], "lightgbm": source.model_sha256}
    output.mkdir(parents=True)
    (output / "runs").mkdir()
    rows = []
    summary = {"status": "RUNNING", "plan": plan, "plan_sha256": replay_digest(plan),
               "locked_at_utc": datetime.now(timezone.utc).isoformat(), "generation_smoke": "PASS",
               "completed_runs": 0, "completed_scenarios": 0, "configuration": configuration,
               "predictor_identity": identities, "baseline_mph": baseline.speed,
               "provenance": {"graph_sha256": source.graph_sha256, "feature_sha256": source.feature_sha256,
                              "metadata_sha256": sha256(METADATA), "runner_sha256": sha256(Path(__file__)),
                              "simulation_config_sha256": sha256(ROOT / "config/simulation.json"),
                              "alns_config_sha256": sha256(ar.CONFIG),
                              "traffic_calibration_sha256": sha256(ROOT / "data/simulation/traffic_v2/calibration.json"),
                              "protected_file_count": len(before), "protected_manifest_sha256": replay_digest(before),
                              "previous_extended_file_count": len(previous), "previous_extended_manifest_sha256": replay_digest(previous)},
               "cases": [{k: v for k, v in case.items() if k != "scenario"} for case in cases],
               "forecast_definition": "Commit-time U: tasks without a committed predicted pickup by horizon; L: sum positive predicted pickup minus deadline; T: sum original committed-trip travel predictions. Terminal runner score is retained separately in run artifacts and is not a pure forecast.",
               "dependence": "Paired A/B/C/D; shared demand across traffic seeds and shared generator prefixes across workloads. One traffic world seed; graph/model/locations/calibration shared. Descriptive pilot, no independent-sample or significance claim.",
               "timing_policy": "Serial runs; fresh empty RoutingService cache for every run; shared immutable predictors. No replays or controlled speedup claim."}

    def save():
        passed = [r for r in rows if r["validation_status"] == "PASS"]
        summary["completed_runs"] = len(passed)
        summary["completed_scenarios"] = sum(sum(r["scenario_id"] == c["scenario"].scenario_id for r in passed) == 4 for c in cases)
        summary["elapsed_seconds"] = time.perf_counter() - started
        summary["effects"] = paired_effects(rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        if rows:
            pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)

    save()  # Persist the design before the first simulation/outcome.
    current = None
    try:
        for case in cases:
            original = case["scenario"]
            world = None
            for label, optimizer, kind in (("A", "greedy", "constant_train"), ("B", "greedy", "lightgbm"),
                                            ("C", "alns", "constant_train"), ("D", "alns", "lightgbm")):
                current = {k: v for k, v in case.items() if k != "scenario"}
                current.update(scenario_id=original.scenario_id, label=label, optimizer=optimizer,
                               predictor=kind, predictor_identity=identities[kind])
                predictor = baseline if kind == "constant_train" else source.predictor
                provenance = {**original.provenance, "model_sha256": identities[kind]}
                routing = RoutingService(source._graph, source._features, predictor, source.list_locations(),
                                         source.graph_sha256, source.feature_sha256, provenance)
                assert routing.cached_snapshot_count == 0
                scenario = replace(copy.deepcopy(original), provenance=provenance)
                assert demand_digest(scenario) == case["demand_sha256"]
                result, validation = guarded_run(scenario, routing, source._graph, configuration, optimizer)
                assert demand_digest(original) == case["demand_sha256"]
                if world is None:
                    world = result["traffic"]
                assert result["traffic"] == world and world["seed"] == case["traffic_seed"]
                forecast = commit_forecast(scenario, result)
                actual = result["simulation"]["kpi"]["objective_lex_U_L_T"]
                filename = f"runs/{original.scenario_id}_{label}.json"
                document = {**current, "plan_sha256": summary["plan_sha256"], "scenario": serialize_scenario(scenario),
                            "estimated_at_commit_U_L_T": forecast, "validation": validation, "result": result}
                (output / filename).write_text(json.dumps(document, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                row = {**current, "validation_status": "PASS", "path": filename,
                       "artifact_sha256": sha256(output / filename), "replay_sha256": result["replay_sha256"],
                       "traffic_realization_id": world["realization_id"],
                       "executed_U": actual[0], "executed_L_seconds": actual[1], "executed_T_seconds": actual[2],
                       "estimated_at_commit_U": forecast[0], "estimated_at_commit_L_seconds": forecast[1],
                       "estimated_at_commit_T_seconds": forecast[2], "trips": len(result["decisions"]),
                       "runtime_seconds": result["runtime"]["total_execution_seconds"],
                       "planner_seconds": result["runtime"]["planner_seconds"],
                       "alns_search_seconds": result["runtime"].get("alns_search_seconds"),
                       "greedy_initialization_seconds": result["runtime"].get("greedy_initialization_seconds"),
                       **{f"search_{k}": result.get("search_totals", {}).get(k) for k in
                          ("attempted_iterations", "evaluation_requests", "shared_evaluations", "evaluation_cache_hits", "best_improvements")}}
                rows.append(row)
                current = None
                save()
                print(json.dumps({"scenario": original.scenario_id, "label": label,
                                  "executed_U_L_T": actual, "status": "PASS"}), flush=True)
        assert len(rows) == plan["runs"]
        assert frozen_files() == before, "Protected source or original results changed"
        assert all(sha256(ROOT / name) == digest for name, digest in previous.items()), "Previous extended artifact changed"
        assert all(sha256(ROOT / name) == digest for name, digest in metadata["input_sha256"].items()), "Routing input changed"
        summary.update(status="PASS", protected_unchanged=True, previous_extended_unchanged=True,
                       routing_inputs_unchanged=True, sum_run_runtime_seconds=math.fsum(r["runtime_seconds"] for r in rows))
        save()
    except Exception as error:
        if current is not None:
            rows.append({**current, "validation_status": "FAIL", "error": f"{type(error).__name__}: {error}"})
        summary.update(status="FAIL", blocker=f"{type(error).__name__}: {error}")
        save()
        raise
    print(json.dumps({"status": summary["status"], "scenarios": summary["completed_scenarios"],
                      "runs": summary["completed_runs"], "seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, nargs="+", choices=(30, 60, 100))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--multiseed-pilot", action="store_true")
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--demand-seeds", type=int, nargs="+")
    parser.add_argument("--traffic-seeds", type=int, nargs="+", default=list(PILOT_TRAFFIC_SEEDS))
    parser.add_argument("--deadline-minutes", type=int, default=30)
    args = parser.parse_args()
    if args.multiseed_pilot or args.demand_seeds is not None:
        tasks = tuple(args.tasks or (60, 100))
        seeds = tuple(args.demand_seeds or PILOT_DEMAND_SEEDS)
        traffic = tuple(args.traffic_seeds)
        if args.multiseed_pilot:
            assert (tasks, seeds, traffic, args.deadline_minutes) == ((60, 100), PILOT_DEMAND_SEEDS, PILOT_TRAFFIC_SEEDS, 30)
        if args.generation_only:
            cases = generation_smoke(tasks, seeds, traffic, args.deadline_minutes)
            print(json.dumps({"generation_smoke": "PASS", "scenarios": len(cases), "planned_runs": 4 * len(cases),
                              "demand_seeds": seeds, "traffic_seeds": traffic, "simulation_runs": 0}))
        else:
            run_multiseed(tasks, seeds, traffic, args.deadline_minutes,
                          args.output or OUTPUT / ("multiseed_pilot" if args.multiseed_pilot else "multiseed"))
    else:
        assert not args.generation_only, "Generation-only requires explicit demand seeds or pilot mode"
        run(tuple(args.tasks or (30,)), args.output or OUTPUT / "smoke_30")
