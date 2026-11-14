"""Fixed-seed demand scenarios and an explicitly scripted integration example."""

import json
import random
from datetime import timedelta
from zoneinfo import ZoneInfo

from backend.routing.locations import LOCATION_PATH
from ml.preprocess import ROOT, sha256
from simulation.domain import Scenario, ServiceDurations, Shipper, StopPlan, Task, TripPlan, utc_time

SCENARIO_PATH = ROOT / "data/scenarios/logistics_scenarios.json"


def provenance():
    document = json.loads(LOCATION_PATH.read_text())
    return {**document["provenance"], "locations_sha256": sha256(LOCATION_PATH)}


def generate_scenario(task_count, config):
    rng = random.Random(config["scenario_seed"] + task_count)
    locations = json.loads(LOCATION_PATH.read_text())["locations"]
    shops = sorted(r["id"] for r in locations if r["type"] == "shop")
    start = utc_time(f"{config['day']} {config['start_hour']:02}:00:00")
    horizon = utc_time(f"{config['day']} {config['horizon_hour']:02}:00:00")
    tasks = []
    for index in range(task_count):
        release = start + timedelta(seconds=rng.randint(0, config["release_window_seconds"]))
        ready = release + timedelta(seconds=rng.randint(*config["ready_delay_seconds"]))
        deadline = ready + timedelta(seconds=rng.randint(*config["deadline_after_ready_seconds"]))
        quantity = rng.randint(*config["quantity_range"])
        if quantity > config["capacity"]:
            raise ValueError("Generated task exceeds default capacity")
        tasks.append(Task(f"task_{index+1:03}", rng.choice(shops), quantity, release, ready, deadline))
    return Scenario(f"load_{task_count}", start, horizon, tuple(tasks),
                    tuple(Shipper(f"shipper_{i+1}", config["capacity"]) for i in range(config["shipper_count"])),
                    ServiceDurations(**config["service"]), config["traffic_seed"], provenance())


def scripted_demo(config):
    # Explicit appointments, not an online dispatch heuristic or optimizer.
    def at(value): return utc_time("2019-03-04 " + value)
    tasks = (
        Task("demo_1", "shop_01", 3, at("08:00:00"), at("08:20:00"), at("08:35:00")),
        Task("demo_2", "shop_01", 4, at("08:00:00"), at("08:10:00"), at("08:35:00")),
        Task("demo_3", "shop_03", 5, at("09:00:00"), at("09:45:00"), at("10:15:00")),
        Task("demo_4", "shop_04", 2, at("10:15:00"), at("10:15:00"), at("10:25:00")),
        Task("demo_future", "shop_05", 2, at("12:30:00"), at("12:30:00"), at("13:30:00")),
    )
    scenario = Scenario("scripted_demo", at("08:00:00"), at("12:00:00"), tasks,
                        tuple(Shipper(f"shipper_{i+1}", 10) for i in range(4)), ServiceDurations(**config["service"]), config["traffic_seed"], provenance())
    actions = [(at("08:00:00"), TripPlan("shipper_1", (StopPlan("shop_01", ("demo_1", "demo_2")),))),
               (at("09:30:00"), TripPlan("shipper_1", (StopPlan("shop_03", ("demo_3",)),))),
               (at("10:30:00"), TripPlan("shipper_2", (StopPlan("shop_04", ("demo_4",)),)))]
    return scenario, actions


def serialize_scenario(scenario):
    iso = lambda time: time.astimezone(ZoneInfo("America/New_York")).isoformat()
    return {"scenario_id": scenario.scenario_id, "start_time": iso(scenario.start_time), "horizon": iso(scenario.horizon),
            "traffic_seed": scenario.traffic_seed, "service": scenario.service.__dict__, "provenance": scenario.provenance,
            "shippers": [{"shipper_id": s.shipper_id, "capacity": s.capacity} for s in scenario.shippers],
            "tasks": [{"task_id": t.task_id, "shop_id": t.shop_id, "quantity": t.quantity,
                       "release_time": iso(t.release_time), "ready_time": iso(t.ready_time), "deadline": iso(t.deadline)} for t in scenario.tasks]}


def load_scenarios(path=SCENARIO_PATH):
    bundle = json.loads(path.read_text())
    if bundle["locations_sha256"] != sha256(LOCATION_PATH):
        raise ValueError("Locked Phase 4 locations changed")
    if bundle["config_sha256"] != sha256(ROOT / "config/simulation.json"):
        raise ValueError("Scenario/config hash mismatch")
    scenarios = []
    for data in bundle["scenarios"]:
        scenarios.append(Scenario(data["scenario_id"], data["start_time"], data["horizon"], tuple(Task(**t) for t in data["tasks"]),
                                  tuple(Shipper(**s) for s in data["shippers"]), ServiceDurations(**data["service"]), data["traffic_seed"], data["provenance"]))
    return scenarios


def main():
    config_path = ROOT / "config/simulation.json"
    config = json.loads(config_path.read_text())
    bundle = {"scenario_seed_base": config["scenario_seed"], "generation_seed_rule": "scenario_seed_base + task_count",
              "traffic_source": config["traffic"]["source"], "locations_sha256": sha256(LOCATION_PATH), "config_sha256": sha256(config_path),
              "scenarios": [serialize_scenario(generate_scenario(n, config)) for n in config["task_counts"]]}
    SCENARIO_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(json.dumps({"task_counts": config["task_counts"], "shippers": config["shipper_count"], "capacity": config["capacity"], "path": str(SCENARIO_PATH)}))


if __name__ == "__main__":
    main()
