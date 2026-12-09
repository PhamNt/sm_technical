"""Paired stress smoke and fixed multi-seed pilot with validated historical reuse."""
import argparse
import copy
import json
import math
import shutil
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from backend.routing.service import RoutingService
from ml.preprocess import ROOT, sha256
from research.ablation_study import commit_forecast, demand_digest, frozen_files, guarded_run, seeded_scenarios
from simulation import run_alns as ar
from simulation.checks import replay_digest
from simulation.scenarios import serialize_scenario
from simulation.validate_alns_experiments import check_run


OUTPUT = ROOT / "data/simulation/extended_evaluation/stress/smoke"
BURST_WINDOW_SECONDS = 3600
PILOT_SEEDS = (11001, 11002, 11003)


def make_scenarios(demand_seed=11001):
    base = seeded_scenarios((60,), (demand_seed,), (7301,), 30)[0]["scenario"]
    assert len(base.shippers) == 4 and all(s.capacity == 10 for s in base.shippers)
    config = json.loads((ROOT / "config/simulation.json").read_text())
    window = int(config["release_window_seconds"])
    assert window == 21600 and 0 < BURST_WINDOW_SECONDS < window
    variants = []
    for count in (4, 3, 2):
        name = "baseline_4" if count == 4 else f"fewer_{count}"
        scenario = replace(copy.deepcopy(base), scenario_id=f"stress_n60_d30_g{demand_seed}_t7301_{name}",
                           shippers=tuple(copy.deepcopy(base.shippers[:count])))
        variants.append((name, scenario))
    burst_tasks = []
    for task in base.tasks:
        offset = (task.release_time - base.start_time).total_seconds()
        assert 0 <= offset <= window
        release = base.start_time + timedelta(seconds=offset * BURST_WINDOW_SECONDS / window)
        shift = release - task.release_time
        changed = replace(copy.deepcopy(task), release_time=release,
                          ready_time=task.ready_time + shift, deadline=task.deadline + shift)
        assert changed.ready_time - changed.release_time == task.ready_time - task.release_time
        assert changed.deadline - changed.ready_time == task.deadline - task.ready_time
        burst_tasks.append(changed)
    burst = replace(copy.deepcopy(base), scenario_id=f"stress_n60_d30_g{demand_seed}_t7301_burst_4",
                    tasks=tuple(burst_tasks))
    variants.append(("burst_4", burst))
    baseline_tasks = serialize_scenario(base)["tasks"]
    identity = lambda scenario: replay_digest([
        {"task_id": t.task_id, "shop_id": t.shop_id, "quantity": t.quantity} for t in scenario.tasks])
    common_identity = identity(base)
    total_quantity = sum(t.quantity for t in base.tasks)
    cases = []
    for name, scenario in variants:
        assert len(scenario.tasks) == len({t.task_id for t in scenario.tasks}) == 60
        assert sum(t.quantity for t in scenario.tasks) == total_quantity
        assert identity(scenario) == common_identity
        assert scenario.start_time == base.start_time and scenario.horizon == base.horizon
        assert scenario.service == base.service and scenario.traffic_seed == base.traffic_seed == 7301
        assert scenario.provenance == base.provenance
        assert all(s.capacity == 10 for s in scenario.shippers)
        assert all(scenario.start_time <= t.release_time <= t.ready_time <= t.deadline <= scenario.horizon
                   for t in scenario.tasks)
        tasks = serialize_scenario(scenario)["tasks"]
        if name != "burst_4":
            assert tasks == baseline_tasks
        else:
            assert tasks != baseline_tasks and scenario.shippers == base.shippers
            assert all((t.release_time - scenario.start_time).total_seconds() <= BURST_WINDOW_SECONDS
                       for t in scenario.tasks)
        cases.append({"variant": name, "scenario": scenario, "workload": 60, "demand_seed": demand_seed,
                      "traffic_seed": 7301, "deadline_after_ready_minutes": 30,
                      "shipper_count": len(scenario.shippers), "capacity_per_shipper": 10,
                      "total_quantity": total_quantity, "task_identity_sha256": common_identity,
                      "tasks_sha256": replay_digest(tasks), "physical_sha256": demand_digest(scenario),
                      "scenario_sha256": replay_digest(serialize_scenario(scenario))})
    assert len({c["scenario_sha256"] for c in cases}) == len({c["physical_sha256"] for c in cases}) == 4
    return cases, {
        "selection": "Fixed transformation before outcomes; identical for both optimizers",
        "original_release_window_seconds": window, "burst_release_window_seconds": BURST_WINDOW_SECONDS,
        "release_formula": "start + (original_release - start) * 3600 / 21600, rounded to datetime microseconds",
        "ready_deadline_formula": "original timestamp + (new_release - original_release)",
        "changed_fields": ["release_time", "ready_time", "deadline"],
        "preserved_fields": ["task_id", "shop_id", "quantity", "ready-minus-release", "deadline-minus-ready",
                             "shipper_count=4", "capacity=10", "locations", "service", "traffic_seed", "start_time", "horizon"],
        "traffic_note": "Same absolute-time Traffic V2 world; shifted releases naturally sample different clock times"}


def comparisons(rows):
    result = {}
    for variant in ("baseline_4", "fewer_3", "fewer_2", "burst_4"):
        pair = {r["optimizer"]: r for r in rows if r["variant"] == variant and r["validation_status"] == "PASS"}
        if set(pair) != {"greedy", "alns"}:
            continue
        g, a = (tuple(pair[name][k] for k in ("executed_U", "executed_L_seconds", "executed_T_seconds"))
                for name in ("greedy", "alns"))
        equivalent = g[0] == a[0] and math.isclose(g[1], a[1], rel_tol=0, abs_tol=1e-6)
        result[variant] = {"greedy_U_L_T": g, "alns_U_L_T": a,
                           "winner": "alns" if a < g else "greedy" if g < a else "tie",
                           "first_differing_component": next((k for k, x, y in zip(("U", "L", "T"), g, a) if x != y), None),
                           "U_L_equivalent": equivalent,
                           "T_delta_alns_minus_greedy_seconds": a[2] - g[2] if equivalent else None}
    return result


def pilot_analysis(rows):
    passed = [r for r in rows if r["validation_status"] == "PASS"]
    seeds = sorted({r["demand_seed"] for r in passed})
    per_seed = {str(seed): comparisons([r for r in passed if r["demand_seed"] == seed]) for seed in seeds}
    wins, degradation, groups = {}, [], {}
    for variant in ("baseline_4", "fewer_3", "fewer_2", "burst_4"):
        counts = [0, 0, 0]
        for pairs in per_seed.values():
            if variant in pairs:
                counts[{"alns": 0, "tie": 1, "greedy": 2}[pairs[variant]["winner"]]] += 1
        wins[variant] = {"alns_win_tie_loss_vs_greedy": counts}
        groups[variant] = {}
        for optimizer in ("greedy", "alns"):
            selected = sorted([r for r in passed if r["variant"] == variant and r["optimizer"] == optimizer],
                              key=lambda r: r["demand_seed"])
            groups[variant][optimizer] = {"demand_seeds": [r["demand_seed"] for r in selected],
                "U_by_seed": [r["executed_U"] for r in selected],
                "total_lateness_seconds_by_seed": [r["executed_L_seconds"] for r in selected],
                "sum_total_lateness_seconds_over_fixed_seeds": math.fsum(r["executed_L_seconds"] for r in selected),
                "T_seconds_by_seed_report_only": [r["executed_T_seconds"] for r in selected]}
    for seed in seeds:
        for optimizer in ("greedy", "alns"):
            available = {r["variant"]: r for r in passed if r["demand_seed"] == seed and r["optimizer"] == optimizer}
            if "baseline_4" not in available:
                continue
            baseline = available["baseline_4"]
            for variant, row in available.items():
                if variant == "baseline_4":
                    continue
                a, b = (tuple(value[k] for k in ("executed_U", "executed_L_seconds", "executed_T_seconds"))
                        for value in (baseline, row))
                same_u = a[0] == b[0]
                same_ul = same_u and math.isclose(a[1], b[1], rel_tol=0, abs_tol=1e-6)
                degradation.append({"demand_seed": seed, "optimizer": optimizer, "condition": variant,
                    "lexicographic_change_vs_4_shippers": "worse" if b > a else "better" if b < a else "tie",
                    "delta_U": b[0] - a[0], "delta_total_lateness_seconds": b[1] - a[1],
                    "same_U": same_u, "L_multiplier_vs_baseline": b[1] / a[1] if same_u and a[1] > 0 else None,
                    "L_multiplier_unavailable_reason": None if same_u and a[1] > 0 else "different_U_or_zero_baseline_L",
                    "T_change_interpretable": same_ul, "T_delta_seconds": b[2] - a[2] if same_ul else None})
    return {"per_seed_comparisons": per_seed, "win_tie_loss_by_condition": wins,
            "degradation_vs_4_shippers_within_seed": degradation, "grouped_descriptive_results": groups,
            "lateness_definition": "L is TOTAL completed-task pickup lateness in seconds, not average lateness. Cross-seed sums are descriptive totals over the fixed design.",
            "dependence": "Conditions within a demand seed share tasks; all seeds share one traffic world, locations, model and calibration. Not IID; no significance or population robustness claim."}


def validated_smoke(cases, burst_policy, configuration, source, protected):
    """Validate all historical rows and execution inputs before reusing any of them."""
    folder = OUTPUT
    summary_path = folder / "summary.json"
    saved = json.loads(summary_path.read_text())
    assert saved["status"] == "PASS" and saved["completed_runs"] == 8 and saved["completed_scenarios"] == 4
    assert saved["protected_unchanged"] and saved["previous_extended_unchanged"] and saved["routing_inputs_unchanged"]
    assert saved["configuration"] == configuration and saved["plan"]["burst_policy"] == burst_policy
    expected_plan = {"scenarios": 4, "runs": 8, "workload": 60, "demand_seed": 11001, "traffic_seed": 7301,
                     "deadline_after_ready_minutes": 30, "variants": [c["variant"] for c in cases],
                     "predictor": "LightGBM", "algorithm_order": ["greedy", "alns"], "replays": 0,
                     "burst_policy": burst_policy}
    assert saved["plan"] == expected_plan and saved["plan_sha256"] == replay_digest(expected_plan)
    assert saved["cases"] == [{k: v for k, v in c.items() if k != "scenario"} for c in cases]
    prov = saved["provenance"]
    # The wrapper is extended here; every other historical source/input/result hash must match exactly.
    historical_manifest = dict(protected)
    historical_manifest["research/stress_study.py"] = prov["runner_sha256"]
    assert len(historical_manifest) == prov["protected_file_count"]
    assert replay_digest(historical_manifest) == prov["protected_manifest_sha256"], "Historical execution core/input manifest mismatch"
    expected_provenance = {"helpers_sha256": sha256(ROOT / "research/ablation_study.py"),
        "model_sha256": source.model_sha256, "graph_sha256": source.graph_sha256,
        "feature_sha256": source.feature_sha256,
        "model_metadata_sha256": sha256(ROOT / "ml/artifacts/edge_speed_metadata.json"),
        "simulation_config_sha256": sha256(ROOT / "config/simulation.json"),
        "alns_config_sha256": sha256(ar.CONFIG),
        "traffic_calibration_sha256": sha256(ROOT / "data/simulation/traffic_v2/calibration.json")}
    assert all(prov[k] == v for k, v in expected_provenance.items())
    records = pd.read_csv(folder / "summary.csv").to_dict("records")
    assert len(records) == 8 and all(r["validation_status"] == "PASS" for r in records)
    indexed = {(r["variant"], r["optimizer"]): r for r in records}
    assert set(indexed) == {(c["variant"], optimizer) for c in cases for optimizer in ("greedy", "alns")}
    documents = {}
    world = None
    for case in cases:
        for optimizer in ("greedy", "alns"):
            row = indexed[(case["variant"], optimizer)]
            path = (folder / row["path"]).resolve()
            assert path.is_relative_to(folder.resolve()) and sha256(path) == row["artifact_sha256"]
            doc = json.loads(path.read_text())
            assert all(doc[k] == v for k, v in case.items() if k != "scenario")
            assert doc["optimizer"] == optimizer and doc["predictor_identity"] == source.model_sha256
            assert doc["plan_sha256"] == saved["plan_sha256"]
            assert replay_digest(doc["scenario"]) == case["scenario_sha256"]
            assert doc["scenario"] == serialize_scenario(case["scenario"])
            assert all(v for v in doc["validation"].values() if isinstance(v, bool))
            assert doc["validation"]["execution_field_reads_during_dispatch"] == 0
            check_run(doc["result"], case["scenario"], configuration)
            assert doc["estimated_at_commit_U_L_T"] == commit_forecast(case["scenario"], doc["result"])
            result = doc["result"]
            actual = result["simulation"]["kpi"]["objective_lex_U_L_T"]
            assert all(math.isfinite(v) and v >= 0 for v in actual)
            assert all(math.isclose(a, row[k], rel_tol=1e-12, abs_tol=1e-6)
                       for a, k in zip(actual, ("executed_U", "executed_L_seconds", "executed_T_seconds")))
            assert result["replay_sha256"] == row["replay_sha256"]
            if world is None:
                world = result["traffic"]
            assert result["traffic"] == world and world["seed"] == 7301
            documents[(11001, case["variant"], optimizer)] = {"path": path, "document": doc,
                                                            "sha256": row["artifact_sha256"]}
    return documents, {"status": "VALIDATED", "reused_runs": 8, "source_summary_sha256": sha256(summary_path),
                       "historical_runner_sha256": prov["runner_sha256"],
                       "extended_runner_sha256": sha256(Path(__file__)),
                       "exact_core_input_manifest_and_scenario_hashes": True,
                       "wrapper_change": "CLI/seed loop/aggregation extended; historical runner identity retained separately"}


def plot_lateness(rows, path, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    variants = ("baseline_4", "fewer_3", "fewer_2", "burst_4")
    fig, axes = plt.subplots(1, len(seeds), figsize=(14, 4.8), sharey=True, squeeze=False)
    for ax, seed in zip(axes[0], seeds):
        for offset, optimizer, color in ((-.19, "greedy", "#4477AA"), (.19, "alns", "#EE7733")):
            values = [next(r["executed_L_seconds"] for r in rows if r["demand_seed"] == seed
                           and r["variant"] == variant and r["optimizer"] == optimizer) for variant in variants]
            bars = ax.bar([i + offset for i in range(4)], values, width=.36, label=optimizer.upper(), color=color)
            ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], fontsize=7, padding=3, rotation=60)
        ax.set_title(f"Demand seed {seed}")
        ax.set_xticks(range(4), ["4 shippers", "3 shippers", "2 shippers", "Burst / 4"], rotation=25)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.margins(y=.25)
        ax.grid(axis="y", alpha=.2)
    axes[0][0].set_ylabel("TOTAL pickup lateness L (seconds)")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("Stress pilot: 60 tasks, deadline offset 30 min, Traffic V2 seed 7301")
    fig.text(.5, .015, "Paired conditions and shared traffic world; descriptive, non-IID. Bars show total lateness, not mean lateness.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(output=OUTPUT, demand_seeds=(11001,), reuse_smoke=False):
    started = time.perf_counter()
    output = Path(output).resolve()
    assert output.is_relative_to(OUTPUT.parent.resolve()) and not output.exists(), "Refuse overwrite or output outside stress"
    assert demand_seeds and len(demand_seeds) == len(set(demand_seeds))
    cases = [case for seed in demand_seeds for case in make_scenarios(seed)[0]]
    burst_policy = make_scenarios(demand_seeds[0])[1]
    assert [c["scenario_sha256"] for c in cases] == [c["scenario_sha256"] for seed in demand_seeds for c in make_scenarios(seed)[0]]
    assert len({c["tasks_sha256"] for c in cases if c["variant"] == "baseline_4"}) == len(demand_seeds)
    before = frozen_files()
    extended = ROOT / "data/simulation/extended_evaluation"
    previous = {p.relative_to(ROOT).as_posix(): sha256(p) for p in extended.rglob("*") if p.is_file()}
    source = RoutingService.from_artifacts()
    metadata_path = ROOT / "ml/artifacts/edge_speed_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    for name, digest in metadata["input_sha256"].items():
        assert sha256(ROOT / name) == digest, f"Locked input mismatch: {name}"
    configuration = json.loads(ar.CONFIG.read_text())
    historical, reuse_info = {}, {"status": "NOT_REQUESTED", "reused_runs": 0}
    if reuse_smoke:
        try:
            historical, reuse_info = validated_smoke([c for c in cases if c["demand_seed"] == 11001],
                                                     burst_policy, configuration, source, before)
        except Exception as error:
            reuse_info = {"status": "INCOMPATIBLE_RERUN_IN_SEPARATE_OUTPUT", "reused_runs": 0,
                          "reason": f"{type(error).__name__}: {error}"}
        print(json.dumps({"reuse": reuse_info["status"], "reused_runs": len(historical),
                          "new_runs": 2 * len(cases) - len(historical), "reason": reuse_info.get("reason")}), flush=True)
    plan = {"scenarios": len(cases), "runs": 2 * len(cases), "workload": 60, "demand_seeds": list(demand_seeds), "traffic_seed": 7301,
            "planned_reused_runs": len(historical), "planned_new_runs": 2 * len(cases) - len(historical),
            "deadline_after_ready_minutes": 30, "variants": ["baseline_4", "fewer_3", "fewer_2", "burst_4"],
            "predictor": "LightGBM", "algorithm_order": ["greedy", "alns"], "replays": 0,
            "burst_policy": burst_policy}
    output.mkdir(parents=True)
    (output / "runs").mkdir()
    rows = []
    summary = {"status": "RUNNING", "plan": plan, "plan_sha256": replay_digest(plan),
               "locked_at_utc": datetime.now(timezone.utc).isoformat(), "generation_validation": "PASS",
               "configuration": configuration, "reuse": reuse_info,
               "cases": [{k: v for k, v in c.items() if k != "scenario"} for c in cases],
               "provenance": {"runner_sha256": sha256(Path(__file__)), "helpers_sha256": sha256(ROOT / "research/ablation_study.py"),
                              "model_sha256": source.model_sha256, "graph_sha256": source.graph_sha256,
                              "feature_sha256": source.feature_sha256, "model_metadata_sha256": sha256(metadata_path),
                              "simulation_config_sha256": sha256(ROOT / "config/simulation.json"),
                              "alns_config_sha256": sha256(ar.CONFIG),
                              "traffic_calibration_sha256": sha256(ROOT / "data/simulation/traffic_v2/calibration.json"),
                              "protected_file_count": len(before), "protected_manifest_sha256": replay_digest(before),
                              "previous_extended_file_count": len(previous), "previous_extended_manifest_sha256": replay_digest(previous)},
               "units": {"U": "tasks not completed at horizon", "L": "completed-task pickup lateness seconds",
                         "T": "actual simulated travel seconds, including partial edges at horizon"},
               "validation_policy": "U>0 is an observed stress outcome, not a software failure; task identity/accounting, capacity, committed plans, observation boundary and search budgets must still pass.",
               "comparison_policy": "Exact executed lexicographic U,L,T; T-only interpretation requires same U and |delta L|<=1e-6 seconds. Commit forecasts stored separately.",
               "timing_policy": "Serial runs, fresh RoutingService and empty cache per run; immutable LightGBM reused; no controlled speedup claim.",
               "scope": "Fixed demand seeds and one shared traffic world; descriptive paired pilot, no IID or broad robustness claim."}

    def save():
        passed = [r for r in rows if r["validation_status"] == "PASS"]
        summary["completed_runs"] = len(passed)
        summary["completed_scenarios"] = sum(sum(r["scenario_sha256"] == c["scenario_sha256"] for r in passed) == 2 for c in cases)
        summary["reused_runs"] = sum(r.get("origin") == "reused_smoke" for r in passed)
        summary["new_runs"] = len(passed) - summary["reused_runs"]
        summary["analysis"] = pilot_analysis(rows)
        summary["elapsed_seconds"] = time.perf_counter() - started
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        if rows:
            pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)

    save()  # Store the full design before any simulation/outcome.
    current = None
    common_world = None
    try:
        for case in cases:
            original = case["scenario"]
            for optimizer in ("greedy", "alns"):
                current = {k: v for k, v in case.items() if k != "scenario"}
                current.update(optimizer=optimizer, predictor="lightgbm", predictor_identity=source.model_sha256)
                scenario = copy.deepcopy(original)
                assert replay_digest(serialize_scenario(scenario)) == case["scenario_sha256"]
                saved = historical.get((case["demand_seed"], case["variant"], optimizer))
                if saved:
                    result = saved["document"]["result"]
                    validation = copy.deepcopy(saved["document"]["validation"])
                    current.update(origin="reused_smoke", source_artifact_path=saved["path"].relative_to(ROOT).as_posix())
                else:
                    routing = RoutingService(source._graph, source._features, source.predictor, source.list_locations(),
                                             source.graph_sha256, source.feature_sha256, original.provenance)
                    assert routing.cached_snapshot_count == 0
                    result, validation = guarded_run(scenario, routing, source._graph, configuration, optimizer)
                    current.update(origin="new")
                assert replay_digest(serialize_scenario(original)) == case["scenario_sha256"]
                tasks = result["simulation"]["state"]["tasks"]
                assert len(tasks) == len({t["task_id"] for t in tasks}) == 60
                assert sum(t["quantity"] for t in tasks) == case["total_quantity"]
                kpi = result["simulation"]["kpi"]
                actual = kpi["objective_lex_U_L_T"]
                assert actual == [kpi["unserved_tasks"], kpi["total_lateness_seconds"], kpi["total_simulated_actual_travel_seconds"]]
                assert 0 <= actual[0] <= 60  # Incomplete tasks are retained, never rejected as a stress failure.
                if common_world is None:
                    common_world = result["traffic"]
                assert result["traffic"] == common_world and common_world["seed"] == 7301
                forecast = commit_forecast(scenario, result)
                validation.update(task_count_and_quantity_preserved=True, scenario_hash_and_provenance=True,
                                  shared_traffic_world=True, executed_units_and_accounting=True)
                filename = f"runs/g{case['demand_seed']}_{case['variant']}_{optimizer}.json"
                document = {**current, "plan_sha256": summary["plan_sha256"], "scenario": serialize_scenario(scenario),
                            "estimated_at_commit_U_L_T": forecast, "validation": validation, "result": result}
                if saved:
                    shutil.copyfile(saved["path"], output / filename)
                    assert sha256(output / filename) == saved["sha256"]
                else:
                    (output / filename).write_text(json.dumps(document, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                stats = result.get("search_totals", {})
                rows.append({**current, "validation_status": "PASS", "path": filename,
                             "artifact_sha256": sha256(output / filename), "replay_sha256": result["replay_sha256"],
                             "traffic_realization_id": common_world["realization_id"],
                             "executed_U": actual[0], "executed_L_seconds": actual[1], "executed_T_seconds": actual[2],
                             "estimated_at_commit_U": forecast[0], "estimated_at_commit_L_seconds": forecast[1],
                             "estimated_at_commit_T_seconds": forecast[2], "trips": len(result["decisions"]),
                             "runtime_seconds": result["runtime"]["total_execution_seconds"],
                             "alns_search_seconds": result["runtime"].get("alns_search_seconds"),
                             "search_evaluations": stats.get("shared_evaluations"),
                             "search_best_improvements": stats.get("best_improvements")})
                current = None
                save()
                print(json.dumps({"demand_seed": case["demand_seed"], "variant": case["variant"], "optimizer": optimizer,
                                  "origin": rows[-1]["origin"],
                                  "executed_U_L_T": actual, "status": "PASS"}), flush=True)
        assert len(rows) == plan["runs"]
        if len(demand_seeds) > 1:
            plot_lateness(rows, output / "total_lateness.png", demand_seeds)
            summary["plot_sha256"] = sha256(output / "total_lateness.png")
        assert frozen_files() == before, "Protected code or original 300-pair results changed"
        assert all(sha256(ROOT / name) == digest for name, digest in previous.items()), "Existing extended artifact changed"
        assert all(sha256(ROOT / name) == digest for name, digest in metadata["input_sha256"].items()), "Routing input changed"
        summary.update(status="PASS", protected_unchanged=True, previous_extended_unchanged=True,
                       routing_inputs_unchanged=True, sum_run_runtime_seconds=math.fsum(r["runtime_seconds"] for r in rows),
                       new_execution_runtime_seconds=math.fsum(r["runtime_seconds"] for r in rows if r["origin"] == "new"),
                       historical_recorded_runtime_seconds=math.fsum(r["runtime_seconds"] for r in rows if r["origin"] == "reused_smoke"))
        save()
    except Exception as error:
        if current is not None:
            rows.append({**current, "validation_status": "FAIL", "error": f"{type(error).__name__}: {error}"})
        summary.update(status="FAIL", blocker=f"{type(error).__name__}: {error}")
        save()
        raise
    print(json.dumps({"status": summary["status"], "scenarios": summary["completed_scenarios"],
                      "runs": summary["completed_runs"], "reused": summary["reused_runs"],
                      "new": summary["new_runs"], "seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--multiseed-pilot", action="store_true")
    args = parser.parse_args()
    seeds = PILOT_SEEDS if args.multiseed_pilot else (11001,)
    if args.generation_only:
        cases = [c for seed in seeds for c in make_scenarios(seed)[0]]
        assert [c["scenario_sha256"] for c in cases] == [c["scenario_sha256"] for seed in seeds for c in make_scenarios(seed)[0]]
        assert len({c["tasks_sha256"] for c in cases if c["variant"] == "baseline_4"}) == len(seeds)
        print(json.dumps({"generation_validation": "PASS", "scenarios": len(cases), "planned_runs": 2 * len(cases),
                          "simulation_runs": 0, "burst_window_seconds": BURST_WINDOW_SECONDS}))
    else:
        run(args.output or (OUTPUT.parent / "multiseed_pilot" if args.multiseed_pilot else OUTPUT),
            seeds, reuse_smoke=args.multiseed_pilot)
