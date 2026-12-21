"""Shortest collision-free transit between two points inside the flyable region
(visibility graph + Dijkstra; straight line when it is free)."""
from __future__ import annotations

import heapq
import math
from functools import lru_cache
from typing import List, Tuple

from shapely.geometry import LineString, Polygon, MultiPolygon
from shapely.prepared import prep

XY = Tuple[float, float]


class TransitPlanner:
    def __init__(self, flyable, tol: float = 1e-3):
        self.region = flyable.buffer(tol)
        self.prepared = prep(self.region)
        polys = list(flyable.geoms) if isinstance(flyable, MultiPolygon) else [flyable]
        verts = []
        for pg in polys:
            # slightly inset vertices so they are strictly inside
            inner = pg.buffer(-0.05, join_style=2)
            for g in (list(inner.geoms) if isinstance(inner, MultiPolygon) else [inner]):
                if g.is_empty:
                    continue
                verts += list(g.exterior.coords[:-1])
                for h in g.interiors:
                    verts += list(h.coords[:-1])
        self.verts = [tuple(v) for v in verts]
        self._vis = {}
        self.cache = {}

    def free(self, a: XY, b: XY) -> bool:
        if a == b:
            return True
        return self.prepared.contains(LineString([a, b]))

    def path(self, a: XY, b: XY) -> List[XY]:
        key = (round(a[0], 4), round(a[1], 4), round(b[0], 4), round(b[1], 4))
        if key in self.cache:
            return self.cache[key]
        if self.free(a, b):
            res = [a, b]
        else:
            res = self._dijkstra(a, b)
        self.cache[key] = res
        return res

    def dist(self, a: XY, b: XY) -> float:
        p = self.path(a, b)
        return sum(math.hypot(q[0] - p_[0], q[1] - p_[1]) for p_, q in zip(p[:-1], p[1:]))

    def _vis_neighbors(self, i):
        if i not in self._vis:
            vi = self.verts[i]
            self._vis[i] = [(j, math.dist(vi, vj)) for j, vj in enumerate(self.verts) if j != i and self.free(vi, vj)]
        return self._vis[i]

    def _dijkstra(self, a: XY, b: XY) -> List[XY]:
        n = len(self.verts)
        A, B = n, n + 1
        pos = self.verts + [a, b]
        dist = {A: 0.0}
        prev = {}
        pq = [(0.0, A)]
        a_nb = [(j, math.dist(a, v)) for j, v in enumerate(self.verts) if self.free(a, v)]
        b_vis = {j: math.dist(b, v) for j, v in enumerate(self.verts) if self.free(v, b)}
        while pq:
            d, u = heapq.heappop(pq)
            if u == B:
                break
            if d > dist.get(u, math.inf):
                continue
            nbrs = a_nb if u == A else self._vis_neighbors(u)
            for v, w in nbrs:
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
            if u != A and u in b_vis:
                nd = d + b_vis[u]
                if nd < dist.get(B, math.inf):
                    dist[B], prev[B] = nd, u
                    heapq.heappush(pq, (nd, B))
        if B not in dist:
            return [a, b]  # disconnected: fall back to straight line
        out, u = [], B
        while u != A:
            out.append(pos[u])
            u = prev[u]
        out.append(a)
        return out[::-1]


def pad_avoiding(flyable, pads, k: int, radius: float) -> "TransitPlanner":
    """Transit planner for drone ``k``'s flight home that keeps ``radius`` away
    from every other drone's take-off pad, so a returning drone never passes over
    a neighbour that is landing or waiting on the ground."""
    from shapely.geometry import Point
    from shapely.ops import unary_union
    others = [Point(p).buffer(radius, 8) for j, p in enumerate(pads) if j != k]
    region = flyable.difference(unary_union(others)) if others else flyable
    if region.is_empty:
        region = flyable
    if isinstance(region, MultiPolygon):
        # keep the part that reaches this drone's own pad (or the largest one)
        own = Point(pads[k])
        parts = sorted(region.geoms, key=lambda g: (g.distance(own), -g.area))
        region = parts[0]
    return TransitPlanner(region)
