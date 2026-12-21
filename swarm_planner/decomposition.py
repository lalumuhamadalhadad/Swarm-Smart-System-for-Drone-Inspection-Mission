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
from typing import List, Optional, Sequence, Tuple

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
               wall_margin: float = 0.6, min_lane: float = 0.0, splits: int = 1,
               region: Optional[Polygon] = None, row_offset: int = 0) -> List[Lane]:
    """``splits`` > 1 cuts every lane into that many equal pieces, which lets the
    min-max allocator balance work between drones at a finer granularity.
    ``region`` restricts the lanes to one cell of the floor (its cut edges are
    not walls, so no wall margin is applied there)."""
    th = math.radians(heading_deg)
    swath = camera.swath(th)
    hl = camera.half_length(th)
    spacing = swath * (1.0 - overlap)
    # rotate world by -heading so lanes become horizontal
    rot = lambda g: affinity.rotate(g, -heading_deg, origin=(0, 0))
    unrot = lambda g: affinity.rotate(g, heading_deg, origin=(0, 0))
    cell = building.outline if region is None else region
    outline = rot(cell)
    flyable = rot(building.flyable(wall_margin) if region is None else
                  region.buffer(1e-6).intersection(building.flyable(wall_margin)))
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
    row = row_offset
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


# ---------------------------------------------------------------------------
# Region layouts: per-cell sweep directions for non-convex floors
# ---------------------------------------------------------------------------

def _reflex_vertices(poly: Polygon):
    cs = list(poly.exterior.coords)[:-1]
    ccw = poly.exterior.is_ccw
    out = []
    n = len(cs)
    for i in range(n):
        a, v, b = cs[i - 1], cs[i], cs[(i + 1) % n]
        cross = (v[0] - a[0]) * (b[1] - v[1]) - (v[1] - a[1]) * (b[0] - v[0])
        if (cross < -1e-9) if ccw else (cross > 1e-9):
            out.append((a, v, b))
    return out


def _cuts(poly: Polygon, min_frac: float = 0.05) -> List[List[Polygon]]:
    """Ways to split ``poly`` in two by extending a wall through a reflex vertex."""
    from shapely.ops import split
    res = []
    L = 4 * math.hypot(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])
    for a, v, b in _reflex_vertices(poly):
        for d in ((v[0] - a[0], v[1] - a[1]), (v[0] - b[0], v[1] - b[1])):
            n_ = math.hypot(*d)
            if n_ < 1e-9:
                continue
            ux, uy = d[0] / n_, d[1] / n_
            ray = LineString([(v[0] - ux * 1e-6, v[1] - uy * 1e-6), (v[0] + ux * L, v[1] + uy * L)])
            inter = ray.intersection(poly)
            # keep only the piece of the ray that starts at the vertex
            from shapely.ops import linemerge
            if isinstance(inter, MultiLineString):
                inter = linemerge(inter)
            seg = None
            for part in _parts(inter):
                if isinstance(part, LineString) and Point(v).distance(part) < 1e-5:
                    if seg is None or part.length > seg.length:
                        seg = part
            if seg is None or seg.length < 1e-3:
                continue
            seg = affinity.scale(seg, 1.0 + 1e-4 / max(seg.length, 1e-6), 1.0 + 1e-4 / max(seg.length, 1e-6), origin="centroid")
            pieces = [g.simplify(1e-3) for g in _parts(split(poly, seg)) if isinstance(g, Polygon)]
            if len(pieces) == 2 and min(g.area for g in pieces) > min_frac * poly.area:
                res.append(pieces)
    return res


def region_layouts(building: Building, max_cuts: int = 2) -> List[List[Polygon]]:
    """Candidate decompositions of the floor into cells: the whole floor first,
    then every split obtained by extending walls through reflex (inward) corners,
    recursively up to ``max_cuts`` cuts. Convex floors have only the first."""
    layouts = [[building.outline]]
    seen = set()

    def key(cells):
        return tuple(sorted((round(c.centroid.x, 2), round(c.centroid.y, 2), round(c.area, 1)) for c in cells))

    seen.add(key(layouts[0]))
    frontier = [layouts[0]]
    for _ in range(max_cuts):
        nxt = []
        for cells in frontier:
            for i, c in enumerate(cells):
                for pieces in _cuts(c):
                    new = cells[:i] + pieces + cells[i + 1:]
                    k = key(new)
                    if k not in seen:
                        seen.add(k)
                        layouts.append(new)
                        nxt.append(new)
        frontier = nxt
    return layouts


def best_cell_heading(cell: Polygon, candidates: Sequence[float], camera: Camera) -> float:
    """Heading (deg) giving the fewest lanes in ``cell`` (fewest turns), ties to
    the longest lanes."""
    best = None
    for h in candidates:
        r = affinity.rotate(cell, -h, origin=(0, 0))
        minx, miny, maxx, maxy = r.bounds
        rows = math.ceil(max(0.0, (maxy - miny) - camera.swath(math.radians(h))) / camera.swath(math.radians(h)))
        k = (rows, -(maxx - minx))
        if best is None or k < best[0]:
            best = (k, h)
    return best[1]


def make_layout_lanes(building: Building, camera: Camera, cells: Sequence[Polygon], headings: Sequence[float],
                      overlap: float = 0.0, wall_margin: float = 0.6, splits: int = 1) -> List[Lane]:
    """Lanes for a multi-cell layout. Cells are visited in a chain (each next cell
    is the nearest unvisited one) and their rows are numbered consecutively, so
    the allocator's boustrophedon order sweeps one cell after the other."""
    order = [0]
    rest = list(range(1, len(cells)))
    # start from the cell at the extreme of the floor's long axis
    minx, miny, maxx, maxy = building.bounds
    axis = 0 if (maxx - minx) >= (maxy - miny) else 1
    first = min(range(len(cells)), key=lambda i: cells[i].centroid.coords[0][axis])
    order, rest = [first], [i for i in range(len(cells)) if i != first]
    while rest:
        last = cells[order[-1]]
        j = min(rest, key=lambda i: last.distance(cells[i]) * 1000 + last.centroid.distance(cells[i].centroid))
        order.append(j)
        rest.remove(j)
    lanes: List[Lane] = []
    row = 0
    for i in order:
        ls = make_lanes(building, camera, headings[i], overlap, wall_margin, splits=splits, region=cells[i],
                        row_offset=row)
        if ls:
            row = max(l.row for l in ls) + 1
        lanes += ls
    return lanes
