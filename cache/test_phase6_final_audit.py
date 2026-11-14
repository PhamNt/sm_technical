"""Audit-only counterexamples. Tiny fixtures, never replacement workloads."""
import json
from datetime import timedelta

from simulation.domain import Scenario, ServiceDurations, Shipper, StopPlan, Task, TripPlan, utc_time
from simulation.engine import SimulationEngine
from simulation.greedy import GreedyDispatcher
from simulation.run_greedy import drive

START = utc_time("2019-03-04 08:00:00")


class Router:
    def __init__(self, positions):
        self.positions = positions
        self.nodes = {name: i + 1 for i, name in enumerate(positions)}

    def list_locations(self):
        return [{"id": name, "name": name, "type": "depot" if name == "depot" else "shop", "road_node_id": self.nodes[name],
                 "latitude": 40.75, "longitude": -73.99} for name in self.positions]

    def length(self, edge):
        positions = {self.nodes[name]: x for name, x in self.positions.items()}
        return abs(positions[edge[0]] - positions[edge[1]])

    def route(self, a, b, departure):
        locations = {r["id"]: r for r in self.list_locations()}
        edge = (self.nodes[a], self.nodes[b], 0)
        length = self.length(edge)
        return {"origin": locations[a], "destination": locations[b], "road_nodes": [self.nodes[a]] if a == b else [self.nodes[a], self.nodes[b]],
                "directed_edge_keys": [] if a == b else [edge],
                "selected_edges": [] if a == b else [{"u": edge[0], "v": edge[1], "key": 0, "road_distance_m": length, "predicted_edge_time_seconds": length}],
                "predicted_travel_time_seconds": length, "road_distance_m": length, "snapshot_id": "audit_unit_fixture"}


class World:
    def __init__(self, router, speed=1.):
        self.router, self.speed = router, speed

    def length(self, edge):
        return self.router.length(edge)

    def traverse_seconds(self, edge, departure):
        return self.length(edge) / self.speed

    def distance_during(self, edge, departure, until):
        return min(self.length(edge), (until-departure).total_seconds() * self.speed)


def task(tid, shop, quantity, deadline=100):
    return Task(tid, shop, quantity, START, START, START+timedelta(seconds=deadline))


def setup(tasks, positions, horizon, capacity, shippers=1, speed=1.):
    router = Router(positions)
    scenario = Scenario("audit_unit_fixture", START, START+timedelta(seconds=horizon), tuple(tasks),
                        tuple(Shipper(f"s{i+1}", capacity) for i in range(shippers)), ServiceDurations(0,0,0,0))
    engine = SimulationEngine(scenario, router, World(router, speed))
    planner = GreedyDispatcher(engine.planner(), "depot", scenario.service)
    return engine, planner


def plan(shipper, *visits):
    return TripPlan(shipper, tuple(StopPlan(shop, tuple(ids)) for shop, ids in visits))


def test_irreversible_seed_misses_feasible_better_U():
    tasks = [task("A", "a", 10), task("B", "b", 5), task("C", "b", 5)]
    args = (tasks, {"depot":0, "a":2, "b":3}, 6, 10)
    engine, greedy = setup(*args)
    drive(engine, greedy)
    alternative, _ = setup(*args)
    alternative.planner().submit_trip(plan("s1", ("b", ["B", "C"])))
    alternative.run()
    assert greedy.decisions[0]["task_ids"] == ["A"]
    assert engine.objective() == (2, 0., 4.)
    assert alternative.objective() == (1, 0., 6.)
    assert alternative.objective() < engine.objective()
    print(json.dumps({"case":"seed_U", "greedy": engine.objective(), "feasible_alternative":alternative.objective()}))


def test_scoring_selected_lateness_defers_already_late_task():
    tasks = [task("urgent", "a", 1, 5), task("later", "b", 1, 100)]
    args = (tasks, {"depot":0, "a":10, "b":-10}, 50, 1)
    engine, greedy = setup(*args)
    drive(engine, greedy)
    alternative, _ = setup(*args)
    alternative.planner().submit_trip(plan("s1", ("a", ["urgent"])))
    alternative.advance(START+timedelta(seconds=20))
    alternative.planner().submit_trip(plan("s1", ("b", ["later"])))
    alternative.run()
    assert greedy.decisions[0]["task_ids"] == ["later"]
    assert engine.objective() == (0,25.,40.)
    assert alternative.objective() == (0,5.,40.)
    print(json.dumps({"case":"deferring_late_task", "greedy":engine.objective(), "feasible_alternative":alternative.objective()}))


def test_local_U_forces_late_batch_despite_idle_shipper():
    tasks = [task("A", "a", 1, 10), task("B", "b", 1, 10)]
    args = (tasks, {"depot":0, "a":10, "b":-10}, 50, 2, 2)
    engine, greedy = setup(*args)
    drive(engine, greedy)
    alternative, _ = setup(*args)
    alternative.planner().submit_trip(plan("s1", ("a", ["A"])))
    alternative.planner().submit_trip(plan("s2", ("b", ["B"])))
    alternative.run()
    assert len(greedy.decisions) == 1
    assert engine.objective() == (0,20.,40.)
    assert alternative.objective() == (0,0.,40.)
    print(json.dumps({"case":"local_U_bias", "greedy":engine.objective(), "feasible_parallel_alternative":alternative.objective()}))


def test_estimated_U_omits_assigned_unfinished_task_at_horizon():
    engine, greedy = setup([task("A","a",1,20)], {"depot":0,"a":10}, 50, 1, speed=.01)
    drive(engine, greedy)
    assert engine.result()["state"]["tasks"][0]["status"] == "ASSIGNED"
    assert greedy.estimated_objective() == [0,0.,20.]
    assert engine.objective() == (1,0.,50.)
    print(json.dumps({"case":"stale_assigned_U", "estimated":greedy.estimated_objective(), "realized":engine.objective()}))
