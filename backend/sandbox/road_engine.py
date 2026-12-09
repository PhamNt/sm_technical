"""Road events, safe node rerouting and waiting, outside the protected Engine."""
import heapq
from datetime import timedelta

import networkx as nx

from backend.sandbox.events import TaskEventEngine
from simulation.solution import SolutionEvaluator


class RoadEvaluator(SolutionEvaluator):
    def evaluate(self, ctx, plans=()):
        try: return super().evaluate(ctx,plans)
        except nx.NetworkXNoPath: return None  # An infeasible candidate, not a failed session.

    def context(self, observation=None):
        ctx = super().context(observation)
        for ship in ctx.shippers.values():
            if ship["state"] == "WAITING_ROAD":
                ctx.available_at[ship["shipper_id"]] = ctx.horizon+timedelta(seconds=1)
                for tid,task in ctx.tasks.items():
                    if task["assigned_trip"] == ship["active_trip"] and task["status"] != "COMPLETED":
                        ctx.completions.pop(tid,None)
        return ctx


class RoadEventEngine(TaskEventEngine):
    def __init__(self, scenario, routing, traffic, overlay):
        self.road_overlay, self.road_waiters = overlay, {}
        self._road_retry_at = None
        super().__init__(scenario,routing,traffic)

    def _push(self, when, kind, payload):
        priority = {"ROAD_END":-20,"ROAD_START":-10,"ROAD_RETRY":5}
        if kind not in priority: return super()._push(when,kind,payload)
        when = round(float(when),6)
        if when < self._clock: raise ValueError("Cannot schedule past road events")
        self._sequence += 1
        heapq.heappush(self._events,(when,priority[kind],self._sequence,kind,payload))

    def schedule_road(self, command, start, end):
        self._command_sequence += 1
        event = self.road_overlay.schedule(command,start,end,self.now,self._command_sequence)
        for at,kind in [(start,"ROAD_START"),(end,"ROAD_END")]:
            self._push((at-self._scenario.start_time).total_seconds(),kind,event.event_id)
        self._log(event.type+"_SCHEDULED",event_id=event.event_id,edge_id=event.edge_id,
                  scheduled_at=start.isoformat(),ends_at=end.isoformat(),command_sequence=event.sequence)
        return event

    def _dispatch(self, kind, payload):
        if kind in ("ROAD_START","ROAD_END"):
            event = self.road_overlay.events[payload]
            if kind == "ROAD_START":
                event.status, event.applied_at = "active", self.now
            else:
                event.status, event.expired_at = "expired", self.now
            self.road_overlay.revision += 1
            self._routing.invalidate()
            self._log(event.type+("_STARTED" if kind=="ROAD_START" else "_EXPIRED"),event_id=payload,edge_id=event.edge_id,
                      multiplier=event.multiplier,overlay_revision=self.road_overlay.revision)
            if self._road_retry_at != self._clock:
                self._road_retry_at = self._clock
                self._push(self._clock,"ROAD_RETRY",None)
        elif kind == "ROAD_RETRY":
            self._road_retry_at = None
            if self._clock >= self._horizon_seconds: return
            for sid,mode in list(self.road_waiters.items()):
                del self.road_waiters[sid]
                self._shippers[sid].state = "READY_TO_DEPART" if mode=="depart" else "TRAVELLING"
                if mode == "depart": self._depart(sid)
                else:
                    self._shippers[sid].current_location = None
                    self._enter_edge(sid)
                if sid not in self.road_waiters:
                    waited = self._clock-self._waiting.pop(sid)
                    ship = self._shippers[sid]
                    ship.waiting_seconds += waited
                    self._trips[ship.active_trip].waiting_seconds += waited
                    self._log("ROAD_RESUMED",shipper_id=sid,trip_id=ship.active_trip,waiting_seconds=waited)
        else: super()._dispatch(kind,payload)

    def _wait_road(self, sid, mode):
        ship = self._shippers[sid]
        ship.state = "WAITING_ROAD"
        self.road_waiters[sid] = mode
        if sid not in self._waiting:
            self._waiting[sid] = self._clock
            self._log("ROAD_WAITING",shipper_id=sid,trip_id=ship.active_trip,road_node_id=ship.road_node_id)
        leg = self._legs.get(sid)
        if leg:
            origin = leg["route"]["origin"]
            if origin["id"] in self._locations and origin["road_node_id"] == ship.road_node_id:
                ship.current_location = origin["id"]

    def _depart(self, sid):
        ship = self._shippers[sid]
        first = self._first_routes.get(ship.active_trip)
        if first and any(self.road_overlay.effect(e)["blocked"] for e in first["directed_edge_keys"]):
            self._first_routes.pop(ship.active_trip)
        try: super()._depart(sid)
        except nx.NetworkXNoPath: self._wait_road(sid,"depart")

    def _enter_edge(self, sid):
        leg, ship = self._legs[sid], self._shippers[sid]
        remaining = leg["route"]["directed_edge_keys"][leg["edge_index"]:]
        changed = leg.get("checked_overlay_revision",leg["route"].get("overlay_revision",0)) != self.road_overlay.revision
        if remaining and self._clock < self._horizon_seconds and (changed or any(self.road_overlay.effect(e)["blocked"] for e in remaining)):
            try:
                route = self._routing.from_node(ship.road_node_id,leg["destination"],self.now)
            except nx.NetworkXNoPath:
                self._wait_road(sid,"edge")
                return
            if list(map(tuple,remaining)) != list(map(tuple,route["directed_edge_keys"])):
                leg["route"],leg["edge_index"] = route,0
                self._log("ROAD_REROUTED",shipper_id=sid,trip_id=ship.active_trip,road_node_id=ship.road_node_id,
                          edge_ids=[":".join(map(str,e)) for e in route["directed_edge_keys"]],overlay_revision=self.road_overlay.revision)
            leg["checked_overlay_revision"] = self.road_overlay.revision
        super()._enter_edge(sid)
        if sid in self._moving:
            move = self._moving[sid]
            move["traffic_multiplier"] = self.road_overlay.effect(move["edge"])["multiplier"]

    def distance_for_move(self, move):
        start = self._scenario.start_time+timedelta(seconds=move["entered"])
        return self._traffic.move_distance(move,start,self.now)

    def kpis(self):
        result = super().kpis()
        # The base method's elapsed travel time is already correct. Correct only
        # active-edge distance/prediction using each move's frozen entry profile.
        for move in self._moving.values():
            if move.get("traffic_multiplier",1.) == 1: continue
            start = self._scenario.start_time+timedelta(seconds=move["entered"])
            delta = self.distance_for_move(move)-self._traffic.distance_during(move["edge"],start,self.now)
            result["total_travel_distance_m"] += delta
            result["total_predicted_travel_seconds"] += move["predicted_seconds"]*delta/self._traffic.length(move["edge"])
        return result
