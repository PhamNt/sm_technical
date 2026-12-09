"""UI projection of the live Engine; never reconstructs an archived replay."""
from datetime import timedelta
from fastapi.encoders import jsonable_encoder


def snapshot(session):
    engine, geometry = session.engine, session.geometry
    state, kpi = engine.planning_state(), engine.kpis()
    iso = lambda value: value.isoformat() if value is not None else None
    ships, trips, tasks, routes = [], [], [], []
    partial = {}
    for ship in state["shippers"]:
        sid = ship["shipper_id"]
        move = engine._moving.get(sid)
        position = {"coordinates": geometry.node(ship["road_node_id"]), "basis": "road_node"}
        if move:
            entered = engine._scenario.start_time + timedelta(seconds=move["entered"])
            covered = engine.distance_for_move(move)
            fraction = min(1., max(0., covered / engine._traffic.length(move["edge"])))
            position = {"coordinates": geometry.point(move["edge"], fraction), "basis": "traffic_v2_edge_interpolation",
                        "edge_id": ":".join(map(str, move["edge"])), "fraction": fraction}
            partial[ship["active_trip"]] = ((engine.now-entered).total_seconds(), covered)
        ships.append({"shipper_id": sid, "capacity_parcels": ship["capacity"], "current_load_parcels": ship["current_load"],
                      "state": ship["state"], "current_location": ship["current_location"],
                      "last_road_node_id": ship["road_node_id"], "active_trip": ship["active_trip"], "position": position})
        leg = engine._legs.get(sid)
        if leg:
            route = leg["route"]
            routes.append({"type": "Feature", "id": f"{ship['active_trip']}:{sid}", "geometry": jsonable_encoder(route["geometry"]),
                           "properties": {"trip_id": ship["active_trip"], "shipper_id": sid,
                                          "destination_location_id": leg["destination"],
                                          "overlay_revision": route.get("overlay_revision",0), "basis":"active_engine_leg",
                                          "edge_ids": [":".join(map(str, e)) for e in route["directed_edge_keys"]]}})
    decisions = {d["trip_id"]: d for d in session.dispatcher.decisions}
    for tid, trip in engine._trips.items():
        decision = decisions[tid]
        elapsed, covered = partial.get(tid, (0., 0.))
        trips.append({"trip_id": tid, "shipper_id": trip.shipper_id, "task_ids": list(decision["task_ids"]),
                      "stops": [{"location_id": s.location_id, "task_ids": list(s.task_ids)} for s in trip.stops],
                      "status": trip.status, "submitted_at": decision["now"], "started_at": iso(trip.started_at),
                      "completed_at": iso(trip.completed_at), "depot_arrived_at": None,
                      "predicted_return_at": decision["predicted_return_at"], "predicted_unloaded_at": decision["predicted_unloaded_at"],
                      "executed_travel_seconds": trip.actual_travel_seconds + elapsed,
                      "executed_distance_meters": trip.travel_distance_m + covered})
    # Arrival is a recorded fact, not a forecast or an inferred completion.
    depot_arrivals = {e["trip_id"]: e["time"] for e in engine._event_log if e["event"] == "DEPOT_ARRIVED"}
    for trip in trips:
        trip["depot_arrived_at"] = depot_arrivals.get(trip["trip_id"])
    for task in state["tasks"]:
        trip = engine._trips.get(task["assigned_trip"])
        unloaded = trip is not None and trip.status == "COMPLETED"
        tasks.append({"task_id": task["task_id"], "shop_id": task["shop_id"], "quantity_parcels": task["quantity"],
                      **{k: task[k] for k in ("release_time", "ready_time", "deadline", "status", "assigned_trip", "pickup_completed_at")},
                      "pickup_completed": task["status"] == "COMPLETED", "depot_unloaded": unloaded,
                      "depot_unloaded_at": iso(trip.completed_at) if unloaded else None})
    metrics = {"released_tasks": kpi["released_tasks"], "pickup_completed_tasks": kpi["completed_tasks"],
               "unpicked_released_tasks": kpi["released_uncompleted_tasks"], "realized_objective_U_L_T": kpi["objective_lex_U_L_T"],
               "on_time_pickup_tasks": kpi["on_time_completed_tasks"], "late_pickup_tasks": kpi["late_completed_tasks"],
               "pickup_lateness_seconds": kpi["total_lateness_seconds"], "executed_travel_seconds": kpi["total_simulated_actual_travel_seconds"],
               "executed_distance_meters": kpi["total_travel_distance_m"], "picked_parcels": kpi["picked_quantity"],
               "depot_unloaded_parcels": kpi["delivered_quantity"], "onboard_parcels": kpi["onboard_quantity"],
               "started_trips": kpi["number_of_trips"], "completed_trips": kpi["completed_trips"], "unfinished_trips": kpi["unfinished_trips"],
               "committed_predicted_leg_seconds": kpi["committed_predicted_leg_seconds"],
               "predicted_executed_travel_seconds": kpi["total_predicted_travel_seconds"]}
    return {"session_id": session.id, "at": engine.now.isoformat(), "horizon": state["horizon"],
            "elapsed_simulation_seconds": engine._clock, "finished": engine.finished,
            "objective_contract": "released-fleet-v1", "tasks": tasks, "shippers": ships, "trips": trips, "metrics": metrics}, {
                "type": "FeatureCollection", "features": routes}
