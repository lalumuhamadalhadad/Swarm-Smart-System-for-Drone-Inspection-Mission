"""Building geometry: any simple polygon with optional internal obstacles (holes)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

XY = Tuple[float, float]


@dataclass
class Building:
    """Inspection area. ``outline`` is the floor polygon, ``obstacles`` are no-fly
    footprints (columns, furniture). Coverage is measured on ``outline`` only
    (obstacle tops are still imaged by a nadir camera), but flight paths avoid
    ``obstacles`` inflated by the safety margin."""

    name: str
    outline: Polygon
    obstacles: List[Polygon] = field(default_factory=list)
    # (area_shape, area_width, area_height) understood by the thesis optimizer, if any
    legacy_shape: Optional[Tuple[str, float, float]] = None

    @property
    def area(self) -> float:
        return self.outline.area

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return self.outline.bounds

    def flyable(self, margin: float) -> Polygon:
        """Region where the drone centre may be: outline shrunk by ``margin``
        minus obstacles grown by ``margin``."""
        region = self.outline.buffer(-margin, join_style=2)
        if self.obstacles:
            region = region.difference(unary_union([o.buffer(margin, join_style=2) for o in self.obstacles]))
        return region

    def edge_headings(self, tol_deg: float = 1.0) -> List[float]:
        """Distinct wall directions (deg, mod 180). For convex polygons the sweep
        direction that minimises the number of turns is parallel to an edge
        (Huang 2001), and edge-parallel lanes also approach walls head-on, which
        the simulator's potential-field controller handles far better than
        oblique approaches."""
        out: List[float] = []
        cs = list(self.outline.exterior.coords)
        for (x0, y0), (x1, y1) in zip(cs[:-1], cs[1:]):
            h = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0
            if all(min(abs(h - o), 180 - abs(h - o)) > tol_deg for o in out):
                out.append(round(h, 6) % 180.0)
        return sorted(out)

    def contains(self, x: float, y: float) -> bool:
        return self.outline.contains(Point(x, y))

    def with_columns(self, centers: Sequence[XY], size: float = 1.0) -> "Building":
        cols = [box(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2) for cx, cy in centers]
        return Building(self.name + "+columns", self.outline, self.obstacles + cols, self.legacy_shape)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "outline": [list(c) for c in self.outline.exterior.coords[:-1]],
            "obstacles": [[list(c) for c in o.exterior.coords[:-1]] for o in self.obstacles],
            "legacy_shape": list(self.legacy_shape) if self.legacy_shape else None,
        }

    @staticmethod
    def from_dict(d: dict) -> "Building":
        ls = d.get("legacy_shape")
        return Building(d["name"], Polygon(d["outline"]), [Polygon(o) for o in d.get("obstacles", [])],
                        tuple(ls) if ls else None)


def rectangle(width: float = 50.0, height: float = 20.0) -> Building:
    """Axis-aligned rectangle centred at the origin (thesis: 50 x 20 m)."""
    return Building(f"rectangle_{width:g}x{height:g}", box(-width / 2, -height / 2, width / 2, height / 2),
                    legacy_shape=("rectangle", width, height))


def regular_polygon(n: int, circumradius: float, flat_axis_aligned: bool = True, name: str | None = None) -> Building:
    offset = math.pi / n if flat_axis_aligned else 0.0
    pts = [(circumradius * math.cos(offset + 2 * math.pi * k / n), circumradius * math.sin(offset + 2 * math.pi * k / n))
           for k in range(n)]
    return Building(name or f"polygon{n}_R{circumradius:g}", Polygon(pts))


def octagon(circumradius: float = 17.34) -> Building:
    """Regular octagon with flat, axis-aligned sides (same orientation as the
    thesis optimizer's DroneSwarm.point_in_building). Thesis: R = 17.34 m."""
    b = regular_polygon(8, circumradius, True, name=f"octagon_R{circumradius:g}")
    b.legacy_shape = ("octagon", 2 * circumradius, 2 * circumradius)
    return b


def l_shape(width: float = 40.0, height: float = 30.0, notch_w: float = 20.0, notch_h: float = 15.0) -> Building:
    """L-shaped floor (rectangle with the top-right corner removed)."""
    w2, h2 = width / 2, height / 2
    pts = [(-w2, -h2), (w2, -h2), (w2, h2 - notch_h), (w2 - notch_w, h2 - notch_h), (w2 - notch_w, h2), (-w2, h2)]
    return Building(f"lshape_{width:g}x{height:g}", Polygon(pts))


def u_shape(width: float = 50.0, height: float = 30.0, gap_w: float = 20.0, gap_h: float = 15.0) -> Building:
    """U-shaped floor (courtyard open at the top)."""
    w2, h2, g2 = width / 2, height / 2, gap_w / 2
    pts = [(-w2, -h2), (w2, -h2), (w2, h2), (g2, h2), (g2, h2 - gap_h), (-g2, h2 - gap_h), (-g2, h2), (-w2, h2)]
    return Building(f"ushape_{width:g}x{height:g}", Polygon(pts))


def building_from_name(name: str) -> Building:
    name = name.lower()
    if name.startswith("rect"):
        return rectangle()
    if name.startswith("oct"):
        return octagon()
    if name.startswith("l"):
        return l_shape()
    if name.startswith("u"):
        return u_shape()
    raise ValueError(f"unknown building '{name}'")
