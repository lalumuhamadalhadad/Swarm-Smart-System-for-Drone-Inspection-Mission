"""Start positions. For the thesis buildings the original DroneSwarm formation
code is reused so that comparisons start from identical positions."""
from __future__ import annotations

import math
from typing import List, Tuple

from shapely.geometry import Point
from shapely.ops import nearest_points

from .geometry import Building

XY = Tuple[float, float]
FORMATIONS = ["corner", "edge", "single_point", "opposite_corners", "perimeter", "center"]


def start_positions(building: Building, n: int, formation: str = "corner", margin: float = 0.6) -> List[XY]:
    if building.legacy_shape is not None and not building.obstacles:
        from .baselines.legacy_loader import load_legacy, quiet
        mod = load_legacy()
        shape, w, h = building.legacy_shape
        with quiet():
            sw = mod.DroneSwarm(n, (w, h), start_formation=formation, area_shape=shape)
        return [(d["start_position"]["x"], d["start_position"]["y"]) for d in sw.drones]
    # generic fallback for arbitrary polygons
    fly = building.flyable(max(margin, 1.0))
    minx, miny, maxx, maxy = fly.bounds
    cx, cy = fly.centroid.x, fly.centroid.y
    if formation in ("center", "single_point"):
        r = 1.5 if formation == "center" else 0.8
        pts = [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    else:
        corners = [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)]
        pts = [corners[k % 4] for k in range(n)]
    out = []
    for p in pts:
        q = Point(p)
        if not fly.contains(q):
            q = nearest_points(fly, q)[0]
        out.append((q.x, q.y))
    return out
