"""Boustrophedon lane decomposition clipped to an arbitrary polygon.

Lanes are parallel to ``heading``. Their spacing is the camera swath across
track times ``(1 - overlap)``, so consecutive strips tile the floor. Each lane
is extended or trimmed so that its imaged strip reaches the walls, then
clipped to the flyable region (outline shrunk by the wall margin, minus the
inflated obstacles), which splits lanes around columns and in concave shapes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon, box, GeometryCollection, MultiPolygon, Point

from .camera import Camera
from .geometry import Building

XY = Tuple[float, float]


@dataclass
class Lane:
    a: XY            # one end (world frame)
    b: XY            # other end
    row: int         # sweep-row index (ordering across track)
    col: int         # index along the row (for split lanes)

    @property
    def length(self) -> float:
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])


def _parts(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, (MultiPolygon, MultiLineString, GeometryCollection)):
        return [g for g in geom.geoms if not g.is_empty]
    return [geom]


def make_lanes(building: Building, camera: Camera, heading_deg: float, overlap: float = 0.0,
               wall_margin: float = 0.6, min_lane: float = 0.0, splits: int = 1) -> List[Lane]:
    """``splits`` > 1 cuts every lane into that many equal pieces, which lets the
    min-max allocator balance work between drones at a finer granularity."""
    th = math.radians(heading_deg)
    swath = camera.swath(th)
    hl = camera.half_length(th)
    spacing = swath * (1.0 - overlap)
    # rotate world by -heading so lanes become horizontal
    rot = lambda g: affinity.rotate(g, -heading_deg, origin=(0, 0))
    unrot = lambda g: affinity.rotate(g, heading_deg, origin=(0, 0))
    outline = rot(building.outline)
    flyable = rot(building.flyable(wall_margin))
    if flyable.is_empty:
        return []
    minx, miny, maxx, maxy = outline.bounds
    fminy, fmaxy = flyable.bounds[1], flyable.bounds[3]
    span = (maxy - miny) - swath
    n_rows = max(1, int(math.ceil(span / spacing - 1e-9)) + 1) if span > 0 else 1
    if n_rows == 1:
        ys = [0.5 * (miny + maxy)]
    else:
        ys = list(np.linspace(miny + swath / 2, maxy - swath / 2, n_rows))
    lanes: List[Lane] = []
    row = 0
    for y in ys:
        y = min(max(y, fminy + 1e-6), fmaxy - 1e-6)
        strip = box(minx - 1, y - swath / 2, maxx + 1, y + swath / 2).intersection(outline)
        segs = []
        for comp in _parts(strip):
            if not isinstance(comp, Polygon):
                continue
            a, b = comp.bounds[0] + hl, comp.bounds[2] - hl
            if a > b:
                a = b = 0.5 * (comp.bounds[0] + comp.bounds[2])
            line = LineString([(a - 1e-6, y), (b + 1e-6, y)]) if b - a > 1e-6 else None
            if line is None:
                if flyable.contains(Point(a, y)):
                    segs.append((a, a))
                continue
            for part in _parts(line.intersection(flyable)):
                if isinstance(part, LineString):
                    xs = [c[0] for c in part.coords]
                    segs.append((min(xs), max(xs)))
        segs.sort()
        if not segs:
            continue
        col = 0
        for (a, b) in segs:
            if b - a < min_lane and len(segs) > 1:
                continue
            k = max(1, int(splits)) if b - a > 4.0 * max(1, int(splits)) else 1
            for s_ in range(k):
                a_ = a + (b - a) * s_ / k
                b_ = a + (b - a) * (s_ + 1) / k
                pa = unrot(Point(a_, y))
                pb = unrot(Point(b_, y))
                lanes.append(Lane((pa.x, pa.y), (pb.x, pb.y), row, col))
                col += 1
        row += 1
    return lanes
