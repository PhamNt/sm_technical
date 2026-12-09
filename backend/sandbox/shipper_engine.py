"""Pause only at safe execution boundaries; retain committed plans and queued service."""
import heapq
from datetime import timedelta

from backend.sandbox.road_engine import RoadEventEngine, RoadEvaluator
from simulation.engine import PlanRejected


class ShipperEvaluator(RoadEvaluator):
    def __init__(self, *args, overlay):
        super().__init__(*args)
        self.overlay = overlay

    def context(self, observation=None):
        ctx = super().context(observation)
        unavailable = {e.shipper_id for e in self.overlay.active()}
        for sid in unavailable:
            ctx.available_at[sid] = ctx.horizon+timedelta(seconds=1)
            trip = ctx.shippers[sid]["active_trip"]
            if trip is not None:
                for tid,task in ctx.tasks.items():
                    if task["assigned_trip"] == trip and task["status"] != "COMPLETED":
                        ctx.completions.pop(tid,None)
        return ctx


class ShipperEventEngine(RoadEventEngine):
    def __init__(self, scenario, routing, traffic, road_overlay, shipper_overlay):
        self.shipper_overlay, self.shipper_holds = shipper_overlay, {}
        self._shipper_retry_at = None
        super().__init__(scenario,routing,traffic,road_overlay)

    def _push(self, when, kind, payload):
        priority = {"SHIPPER_END":-19,"SHIPPER_START":-9,"SHIPPER_RETRY":6}
        if kind not in priority: return super()._push(when,kind,payload)
        when = round(float(when),6)
        if when < self._clock: raise ValueError("Cannot schedule past shipper events")
        self._sequence += 1
        heapq.heappush(self._events,(when,priority[kind],self._sequence,kind,payload))

    def schedule_shipper(self, command, start, end):
        self._command_sequence += 1
        event = self.shipper_overlay.schedule(command,start,end,self.now,self._command_sequence)
        for at,kind in [(start,"SHIPPER_START"),(end,"SHIPPER_END")]:
            self._push((at-self._scenario.start_time).total_seconds(),kind,event.event_id)
        self._log(event.type+"_SCHEDULED",event_id=event.event_id,shipper_id=event.shipper_id,
                  scheduled_at=start.isoformat(),ends_at=end.isoformat(),command_sequence=event.sequence)
        return event

    def _hold(self, sid, continuation):
        if sid in self.shipper_holds: return
        ship = self._shippers[sid]
        self.shipper_holds[sid] = {"state":ship.state,"continuation":continuation,"at":self._clock,
                                   "count_waiting":ship.active_trip is not None and sid not in self._waiting}
        ship.state = "SHIPPER_UNAVAILABLE"
        self._log("SHIPPER_STOPPED",shipper_id=sid,trip_id=ship.active_trip,road_node_id=ship.road_node_id,
                  continuation=continuation)

    def _stop_if_safe(self, sid):
        if sid in self.shipper_holds or sid in self._moving: return
        ship = self._shippers[sid]
        # Already started pickup/unload completes atomically. WAITING has no work
        # in progress: intercept its single PICKUP_STARTED callback instead.
        if ship.state in ("PICKING","UNLOADING"): return
        mode = "road" if sid in self.road_waiters else "idle" if ship.state == "IDLE" else (
            "pickup" if ship.state == "WAITING" else "depart" if ship.state in ("RESERVED","READY_TO_DEPART") else "edge")
        self._hold(sid,mode)

    def _dispatch(self, kind, payload):
        if kind in ("SHIPPER_START","SHIPPER_END"):
            event = self.shipper_overlay.events[payload]
            if kind == "SHIPPER_START":
                event.status,event.applied_at = "active",self.now
                self._stop_if_safe(event.shipper_id)
            else: event.status,event.expired_at = "expired",self.now
            self.shipper_overlay.revision += 1
            self._log(event.type+("_STARTED" if kind=="SHIPPER_START" else "_EXPIRED"),
                      event_id=payload,shipper_id=event.shipper_id,availability_revision=self.shipper_overlay.revision)
            if self._shipper_retry_at != self._clock:
                self._shipper_retry_at = self._clock
                self._push(self._clock,"SHIPPER_RETRY",None)
        elif kind == "SHIPPER_RETRY":
            self._shipper_retry_at = None
            if self._clock >= self._horizon_seconds: return
            for sid,hold in list(self.shipper_holds.items()):
                if self.shipper_overlay.active(sid): continue
                del self.shipper_holds[sid]
                ship = self._shippers[sid]
                ship.state = hold["state"]
                if hold["count_waiting"]:
                    waited = self._clock-hold["at"]
                    ship.waiting_seconds += waited
                    self._trips[ship.active_trip].waiting_seconds += waited
                self._log("SHIPPER_RECOVERED",shipper_id=sid,trip_id=ship.active_trip,continuation=hold["continuation"])
                mode = hold["continuation"]
                if mode == "road": self._push(self._clock,"ROAD_RETRY",None)
                elif mode == "edge": self._enter_edge(sid)
                elif mode == "depart": self._push(self._clock,"SHIPPER_DEPARTED",sid)
                elif mode == "pickup":
                    # Consume the original queued callback below if it has not
                    # fired yet (e.g. readiness later than the recovery clock).
                    if hold.get("callback_consumed"):
                        self._push(self._clock,"PICKUP_STARTED",sid)
        elif kind == "ROAD_RETRY":
            # Road recovery must never restart a vehicle still held by an outage.
            held = {sid:mode for sid,mode in self.road_waiters.items() if sid in self.shipper_holds}
            for sid in held: del self.road_waiters[sid]
            try: super()._dispatch(kind,payload)
            finally: self.road_waiters.update(held)
        elif kind == "PICKUP_STARTED" and payload in self.shipper_holds:
            self.shipper_holds[payload]["callback_consumed"] = True
        else: super()._dispatch(kind,payload)

    def submit_trip(self, plan):
        if self.shipper_overlay.active(getattr(plan,"shipper_id",None)):
            raise PlanRejected("Shipper is unavailable under current session overlay")
        return super().submit_trip(plan)

    def _depart(self, sid):
        if self.shipper_overlay.active(sid) and self._clock < self._horizon_seconds:
            self._hold(sid,"depart")
            return
        super()._depart(sid)

    def _enter_edge(self, sid):
        if self.shipper_overlay.active(sid) and self._clock < self._horizon_seconds:
            self._hold(sid,"edge")
            return
        super()._enter_edge(sid)

    def _unload_completed(self, sid):
        super()._unload_completed(sid)
        if self.shipper_overlay.active(sid): self._hold(sid,"idle")

    def kpis(self):
        result = super().kpis()
        result["waiting_seconds"] += sum(self._clock-h["at"] for h in self.shipper_holds.values() if h["count_waiting"])
        return result
