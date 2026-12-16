"""Approximation of the thesis manual baseline (Sec. III.6): the floor is split
into equal strips (one per drone) along its long axis and each drone flies a
lawnmower pattern in its strip with lanes along the long axis, spaced by the
camera footprint with 10 % overlap. The exact thesis baseline waypoints exist
only as figures, so this is a faithful re-creation of the rule, not a copy."""
from __future__ import annotations

import math
from typing import List, Tuple

from shapely.geometry import box

from ..camera import Camera
from ..decomposition import make_lanes
from ..geometry import Building

XY = Tuple[float, float]


def manual_lawnmower(building: Building, starts: List[XY], camera: Camera = None, overlap: float = 0.10,
                     wall_margin: float = 1.5) -> List[List[XY]]:
    camera = camera or Camera()
    minx, miny, maxx, maxy = building.bounds
    n = len(starts)
    along_x = (maxx - minx) >= (maxy - miny)
    strips = []
    for k in range(n):
        if along_x:
            x0 = minx + (maxx - minx) * k / n
            x1 = minx + (maxx - minx) * (k + 1) / n
            strips.append(box(x0, miny, x1, maxy))
        else:
            y0 = miny + (maxy - miny) * k / n
            y1 = miny + (maxy - miny) * (k + 1) / n
            strips.append(box(minx, y0, maxx, y1))
    # each strip: lanes along the strip's long side
    out = [None] * n
    used = set()
    plans = []
    for k, st in enumerate(strips):
        sub = Building(building.name + f"_strip{k}", building.outline.intersection(st), building.obstacles)
        sw, sh = st.bounds[2] - st.bounds[0], st.bounds[3] - st.bounds[1]
        heading = 0.0 if sw >= sh else 90.0
        lanes = make_lanes(sub, camera, heading, overlap, wall_margin)
        lanes.sort(key=lambda l: (l.row, l.col))
        pts = []
        for i, ln in enumerate(lanes):
            a, b = (ln.a, ln.b) if i % 2 == 0 else (ln.b, ln.a)
            pts += [a, b]
        plans.append(pts)
    # give each drone the strip whose first point is nearest (greedy)
    for k, s in enumerate(starts):
        best, bd, flip = None, math.inf, False
        for j, pts in enumerate(plans):
            if j in used or not pts:
                continue
            for f, p in ((False, pts[0]), (True, pts[-1])):
                d = math.dist(s, p)
                if d < bd:
                    best, bd, flip = j, d, f
        if best is None:
            out[k] = [s]
            continue
        used.add(best)
        pts = plans[best][::-1] if flip else plans[best]
        out[k] = [tuple(s)] + pts
    return out
