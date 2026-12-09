"""Bounded, process-local live sessions. The protected Engine is unmodified."""
import copy
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from datetime import timedelta

import osmnx as ox

from backend.app.replay import RoadGeometry
from backend.routing.service import RoutingService
from backend.sandbox.events import prepare_task
from backend.sandbox.road_overlay import RoadOverlay, RoadBlockCommand, CongestionCommand, ExecutionTraffic, prepare_road
from backend.sandbox.road_routing import OverlayRouting
from backend.sandbox.shipper_events import ShipperCommand, ShipperOverlay, prepare_shipper
from backend.sandbox.shipper_engine import ShipperEventEngine, ShipperEvaluator
from backend.sandbox.snapshot import snapshot
from ml.preprocess import ROOT
from simulation.alns import ALNSOnlineDispatcher
from simulation.greedy_fleet import FleetGreedyDispatcher
from simulation.run_greedy import make_traffic
from simulation.scenarios import load_scenarios

LIMITS = {"max_sessions": 2, "max_advance_seconds": 300, "max_events_per_advance": 512,
          "max_event_log": 25000, "max_queue": 256, "max_commands": 2048,
          "cached_responses": 32, "idle_timeout_seconds": 1200, "max_lifecycle_requests": 64,
          "max_new_tasks": 64, "max_road_events": 64, "max_shipper_events": 64}


class SandboxError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code = status, code
        super().__init__(message)


class LiveSession:
    def __init__(self, scenario, routing, traffic, geometry, algorithm, configuration=None, limits=None):
        self.id = str(uuid.uuid4())
        self.limits = dict(LIMITS if limits is None else limits)
        if len(scenario.tasks) > 100 or len(scenario.shippers) > 4 or any(s.capacity > 10 for s in scenario.shippers):
            raise SandboxError(422, "scenario_too_large", "Live slice allows at most 100 tasks, 4 shippers and capacity 10")
        self.road_overlay = RoadOverlay()
        self.shipper_overlay = ShipperOverlay()
        self.engine = ShipperEventEngine(scenario, OverlayRouting(routing,geometry,self.road_overlay),
                                         ExecutionTraffic(traffic,self.road_overlay), self.road_overlay,self.shipper_overlay)
        self.geometry, self.algorithm = geometry, algorithm
        planner_args = (self.engine.planner(), self.engine.depot.location_id, scenario.service)
        if algorithm == "greedy_fleet_v2":
            self.dispatcher = FleetGreedyDispatcher(*planner_args)
        elif algorithm == "alns_online_v1":
            self.dispatcher = ALNSOnlineDispatcher(*planner_args, configuration=copy.deepcopy(configuration))
        else:
            raise SandboxError(422, "invalid_algorithm", "Unsupported live algorithm")
        self.dispatcher.evaluator = ShipperEvaluator(*planner_args,overlay=self.shipper_overlay)
        self.lock = threading.RLock()
        self.revision, self.previous = 0, None
        self.status, self.closed = "active", False
        self.last_used = time.monotonic()
        self.requests, self.responses = {}, OrderedDict()
        self._settle()

    def _settle(self):
        """Same trigger cadence as drive(): dispatch, then drain current-time events.

        Never dispatch at an arbitrary API cutoff merely because time changed.
        Advance(timestamp) drains the entire batch, including newly queued events.
        """
        while not self.engine.finished:
            current = (self.dispatcher.trigger_key(self.dispatcher.observe()),self.road_overlay.revision,self.shipper_overlay.revision)
            if current != self.previous:
                self.dispatcher.dispatch()
                self.previous = (self.dispatcher.trigger_key(self.dispatcher.observe()),self.road_overlay.revision,self.shipper_overlay.revision)
            if self.engine._events and self.engine._events[0][0] <= self.engine._clock:
                self.engine.advance(self.engine.now)
            else:
                break

    def _open(self):
        if self.closed:
            raise SandboxError(404, "session_closed", "Session has been closed or expired")

    def _within_limits(self):
        return len(self.engine._event_log) < self.limits["max_event_log"] and len(self.engine._events) <= self.limits["max_queue"]

    def read(self, requested_until=None):
        with self.lock:
            self._open()
            self.last_used = time.monotonic()
            view, routes = snapshot(self)
            return {"id": self.id, "scenario_id": self.engine._scenario.scenario_id, "algorithm": self.algorithm,
                    "revision": self.revision, "status": "finished" if self.engine.finished else self.status,
                    "snapshot": view, "routes": routes, "events": copy.deepcopy(self.engine._event_log[-120:]),
                    "event_count": len(self.engine._event_log), "queue_size": len(self.engine._events),
                    # Authoring metadata only; never passed to PlanningAPI or a dispatcher.
                    "event_schedule": [e.model_dump(mode="json") for e in sorted(self.engine.task_events.values(), key=lambda e: (e.scheduled_at, e.sequence))],
                    "road_events": [e.model_dump(mode="json") for e in sorted(self.road_overlay.events.values(), key=lambda e:(e.scheduled_at,e.sequence))],
                    "road_overlay": self.road_overlay.view(),
                    "shipper_events": [e.model_dump(mode="json") for e in sorted(self.shipper_overlay.events.values(),key=lambda e:(e.scheduled_at,e.sequence))],
                    "shipper_overlay": self.shipper_overlay.view(self.engine),
                    "requested_until": (requested_until or self.engine.now).isoformat(),
                    "reached_target": requested_until is None or self.engine.now >= requested_until,
                    "limits": dict(self.limits)}

    def _check_command(self, request_id, fingerprint, expected_revision):
        self._open()
        if request_id in self.requests:
            if self.requests[request_id] != fingerprint:
                raise SandboxError(409, "idempotency_conflict", "Request ID was used with a different command")
            if request_id not in self.responses:
                raise SandboxError(409, "idempotency_expired", "Result expired; GET the session; this command will not run twice")
            self.last_used = time.monotonic()
            return copy.deepcopy(self.responses[request_id])
        if expected_revision != self.revision:
            raise SandboxError(409, "revision_conflict", "Session revision changed; refresh before submitting")
        if len(self.requests) >= self.limits["max_commands"]:
            raise SandboxError(429, "command_limit", "Session command budget exhausted; close this session")
        if self.status != "active" or not self._within_limits():
            raise SandboxError(409, "session_not_advanceable", "Session failed or reached its resource limit")
        if self.engine.finished:
            raise SandboxError(409, "session_finished", "Session is already at its horizon")
        return None

    def _remember(self, request_id, result):
        self.responses[request_id] = copy.deepcopy(result)
        while len(self.responses) > self.limits["cached_responses"]:
            self.responses.popitem(last=False)

    def submit_event(self, command):
        with self.lock:
            fields = command.model_dump(mode="json", exclude={"request_id"})
            if command.scheduled_at is not None:
                try: fields["scheduled_at"] = command.scheduled_at.astimezone(self.engine.now.tzinfo).isoformat()
                except (ValueError,OverflowError): raise SandboxError(422,"invalid_event_time","Event time is outside simulation horizon") from None
            fingerprint = ("event", json.dumps(fields, sort_keys=True))
            known = self._check_command(command.request_id, fingerprint, command.expected_revision)
            if known is not None:
                return known
            road = isinstance(command,(RoadBlockCommand,CongestionCommand))
            shipper = isinstance(command,ShipperCommand)
            try:
                if road: start,end = prepare_road(self.engine,command,self.geometry.graph)
                elif shipper: start,end = prepare_shipper(self.engine,command)
                else: task = prepare_task(self.engine, command)
            except (ValueError,OverflowError) as error:
                raise SandboxError(422, "invalid_shipper_event" if shipper else "invalid_road_event" if road else "invalid_new_task", str(error)) from None
            if road:
                if len(self.road_overlay.events) >= self.limits["max_road_events"]:
                    raise SandboxError(429,"road_event_limit","Session road event budget exhausted")
            elif shipper:
                if len(self.shipper_overlay.events) >= self.limits["max_shipper_events"]:
                    raise SandboxError(429,"shipper_event_limit","Session shipper event budget exhausted")
            else:
                if command.task_id in self.engine._tasks:
                    raise SandboxError(409, "duplicate_task_id", "Task ID already exists, including unreleased tasks")
                if len(self.engine.task_events) >= self.limits["max_new_tasks"]:
                    raise SandboxError(429, "task_event_limit", "Session NEW_TASK budget exhausted")
            if len(self.engine._events)+(2 if road or shipper else 1) > self.limits["max_queue"] or len(self.engine._event_log)+4 >= self.limits["max_event_log"]:
                raise SandboxError(429, "event_resource_limit", "Insufficient queue or event log capacity")
            if not road and not shipper and command.task_id is None:
                number = len(self.engine.task_events) + 1
                task.task_id = f"live_task_{number:04d}"
                while task.task_id in self.engine._tasks:
                    number += 1
                    task.task_id = f"live_task_{number:04d}"
            # All validation precedes every mutation, including revision and ledger.
            self.requests[command.request_id] = fingerprint
            try:
                if road: event = self.engine.schedule_road(command,start,end)
                elif shipper: event = self.engine.schedule_shipper(command,start,end)
                else: event = self.engine.schedule_task(task, "sandbox" if command.scheduled_at is None else "scenario")
                self.engine.advance(self.engine.now)  # Immediate and scheduled commands share the release pipeline.
                self._settle()
                if not self._within_limits(): self.status = "resource_limit"
                self.revision += 1
                result = {"session": self.read(), "event": event.model_dump(mode="json")}
                self._remember(command.request_id, result)
                return result
            except Exception:
                self.revision += 1
                self.status = "failed"
                logging.getLogger(__name__).exception("Live event failed: %s", self.id)
                raise SandboxError(503, "event_failed", "Session failed while applying event; inspect or close it") from None

    def advance(self, seconds, expected_revision, request_id):
        with self.lock:
            fingerprint = ("advance", seconds, expected_revision)
            known = self._check_command(request_id, fingerprint, expected_revision)
            if known is not None:
                return known
            if isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= self.limits["max_advance_seconds"]:
                raise SandboxError(422, "invalid_advance", "Advance must be between 1 and 300 simulation seconds")
            target = min(self.engine.now + timedelta(seconds=seconds), self.engine._scenario.horizon)
            initial_events = len(self.engine._event_log)
            self.requests[request_id] = fingerprint
            try:
                while not self.engine.finished:
                    next_at = self.engine._scenario.start_time + timedelta(seconds=self.engine._events[0][0])
                    if next_at > target:
                        self.engine.advance(target)
                        break
                    if not self._within_limits():
                        self.status = "resource_limit"
                        break
                    if len(self.engine._event_log) - initial_events >= self.limits["max_events_per_advance"]:
                        break  # Return a complete timestamp batch, never half an event batch.
                    self.engine.advance(next_at)
                    self._settle()
                if not self._within_limits() and not self.engine.finished:
                    self.status = "resource_limit"
                self.revision += 1
                result = self.read(target)
                self._remember(request_id, result)
                return result
            except Exception:
                self.revision += 1
                self.status = "failed"
                logging.getLogger(__name__).exception("Live session advance failed: %s", self.id)
                raise SandboxError(503, "advance_failed", "Live session failed; inspect or close it before creating another") from None


def create_live_session(scenario_id, algorithm):
    scenarios = {s.scenario_id: s for s in load_scenarios()}
    if scenario_id not in scenarios:
        raise SandboxError(422, "unknown_scenario", "Choose load_30, load_60 or load_100")
    # Each session loads its own graph, model, routing LRU and traffic knot cache.
    routing = RoutingService.from_artifacts()
    graph = ox.load_graphml(ROOT / "data/road/manhattan_working.graphml")
    traffic = make_traffic(graph, "v2", scenarios[scenario_id].traffic_seed)[0]
    configuration = json.loads((ROOT / "config/alns.json").read_text())
    return LiveSession(scenarios[scenario_id], routing, traffic, RoadGeometry(graph), algorithm, configuration)


class SessionRegistry:
    """One process only; no shared Engine, dispatcher, routing or traffic state."""
    def __init__(self, factory=create_live_session, limits=None):
        self.factory, self.limits = factory, dict(LIMITS if limits is None else limits)
        self.lock, self.sessions, self.lifecycle = threading.RLock(), {}, {}
        self.closed = False

    def _prune(self):
        now = time.monotonic()
        for sid, session in list(self.sessions.items()):
            with session.lock:
                if now - session.last_used >= self.limits["idle_timeout_seconds"]:
                    session.closed = True
                    del self.sessions[sid]
        self.lifecycle = {k: v for k, v in self.lifecycle.items() if now-v[0] < self.limits["idle_timeout_seconds"]}

    def _known(self, key, fingerprint):
        previous = self.lifecycle.get(key)
        if previous:
            if previous[1] != fingerprint:
                raise SandboxError(409, "idempotency_conflict", "Request ID was used for a different lifecycle operation")
            return previous
        if len(self.lifecycle) >= self.limits["max_lifecycle_requests"]:
            raise SandboxError(429, "lifecycle_limit", "Lifecycle request budget exhausted; retry after expiry")
        return None

    def create(self, scenario_id, algorithm, request_id):
        with self.lock:
            self._prune()
            if self.closed:
                raise SandboxError(503, "registry_closed", "Live sessions are closed")
            fingerprint = ("create", scenario_id, algorithm)
            known = self._known(request_id, fingerprint)
            if known:
                if known[2]["id"] not in self.sessions:
                    raise SandboxError(410, "created_session_closed", "Original session closed; use a new request ID")
                return copy.deepcopy(known[2])
            if len(self.sessions) >= self.limits["max_sessions"]:
                raise SandboxError(429, "session_limit", "At most two live sessions; close one first")
            if len(self.lifecycle) >= self.limits["max_lifecycle_requests"] - self.limits["max_sessions"]:
                raise SandboxError(429, "lifecycle_limit", "Lifecycle budget exhausted; capacity is reserved for closing sessions")
            session = self.factory(scenario_id, algorithm)
            self.sessions[session.id] = session
            result = session.read()
            self.lifecycle[request_id] = (time.monotonic(), fingerprint, copy.deepcopy(result))
            return result

    def get(self, sid):
        with self.lock:
            self._prune()
            if sid not in self.sessions:
                raise SandboxError(404, "session_not_found", "Unknown or expired live session")
            return self.sessions[sid]

    def delete(self, sid, expected_revision, request_id):
        with self.lock:
            self._prune()
            fingerprint = ("delete", sid, expected_revision)
            if self._known(request_id, fingerprint):
                return
            session = self.get(sid)
            with session.lock:
                session._open()
                if session.revision != expected_revision:
                    raise SandboxError(409, "revision_conflict", "Session revision changed; refresh before closing")
                session.closed = True
                del self.sessions[sid]
                self.lifecycle[request_id] = (time.monotonic(), fingerprint, None)

    def close(self):
        with self.lock:
            self.closed = True
            for session in self.sessions.values():
                with session.lock:
                    session.closed = True
            self.sessions.clear()
            self.lifecycle.clear()
