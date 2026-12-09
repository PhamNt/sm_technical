"""Predicted routes on a read-only model snapshot plus currently active overlays."""
import copy
import math
from collections import OrderedDict

import networkx as nx


class OverlayRouting:
    def __init__(self, base, geometry, overlay):
        self.base, self.geometry, self.overlay = base, geometry, overlay
        self._cache, self._revision = OrderedDict(), 0

    def __getattr__(self, name): return getattr(self.base,name)

    def invalidate(self):
        self._cache.clear()
        self._revision = self.overlay.revision

    def route(self, origin, destination, departure):
        # Preserve the original path, identity and accounting with no active effect.
        if not self.overlay.effects():
            return self.base.route(origin,destination,departure)
        locations = {p["id"]:p for p in self.base.list_locations()}
        return self._route(locations[origin],locations[destination],departure)

    def from_node(self, node, destination, departure):
        locations = {p["id"]:p for p in self.base.list_locations()}
        source = {"id":f"road_node:{node}","road_node_id":node}
        return self._route(source,locations[destination],departure)

    def _route(self, origin, destination, departure):
        if self._revision != self.overlay.revision: self.invalidate()
        snapshot = self.base.snapshot(departure)
        key = (origin["id"],destination["id"],snapshot.snapshot_id,self.overlay.revision)
        if key in self._cache:
            value = self._cache[key]; self._cache.move_to_end(key)
            if value is None: raise nx.NetworkXNoPath("No path under current road overlay")
            return copy.deepcopy(value)
        effects = self.overlay.effects()  # Copy of active state, never the schedule.
        graph = snapshot.graph
        view = nx.subgraph_view(graph,filter_edge=lambda u,v,k:not effects.get((u,v,k),{}).get("blocked",False))
        def cost(u,v,data):
            return min(float(d["predicted_edge_time_seconds"])*effects.get((u,v,k),{}).get("multiplier",1.) for k,d in data.items())
        try:
            nodes = nx.astar_path(view,origin["road_node_id"],destination["road_node_id"],heuristic=lambda a,b:0.,weight=cost)
            selected, edges = [], []
            for u,v in zip(nodes,nodes[1:]):
                k = min(view[u][v],key=lambda k:(float(view[u][v][k]["predicted_edge_time_seconds"])*effects.get((u,v,k),{}).get("multiplier",1.),k))
                data = view[u][v][k]; factor = effects.get((u,v,k),{}).get("multiplier",1.)
                edges.append((u,v,k))
                selected.append({"u":u,"v":v,"key":k,"road_distance_m":float(data["length"]),
                                 "predicted_edge_time_seconds":float(data["predicted_edge_time_seconds"])*factor,
                                 "predicted_speed_mph":float(data.get("predicted_speed_mph",1.))/factor,
                                 "ood_flags":list(data.get("ood_flags",()))})
            result = {"origin":dict(origin),"destination":dict(destination),"road_nodes":nodes,"directed_edge_keys":edges,
                      "selected_edges":selected,"geometry":self.geometry.route(edges,nodes[0]),
                      "road_distance_m":math.fsum(d["road_distance_m"] for d in selected),
                      "predicted_travel_time_seconds":math.fsum(d["predicted_edge_time_seconds"] for d in selected),
                      "snapshot_id":f"{snapshot.snapshot_id}:overlay:{self.overlay.revision}","overlay_revision":self.overlay.revision,
                      "cost_basis":"Model forecast x currently active multiplier; no scheduled future events"}
        except nx.NetworkXNoPath:
            self._cache[key] = None
            while len(self._cache)>128: self._cache.popitem(last=False)
            raise
        self._cache[key] = copy.deepcopy(result)
        while len(self._cache)>128: self._cache.popitem(last=False)
        return result
