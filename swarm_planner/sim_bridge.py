"""Glue between mission files and the PyBullet simulator (MainSim.py).

* ``mainsim_config_from_mission`` returns exactly the tuple that
  ``get_waypoint_configuration`` returns, so no manual copy-paste is needed.
* ``build_building`` creates the walls (any polygon) and internal columns as
  PyBullet collision bodies. The original simulator loaded a room URDF from a
  hard-coded Windows path that is not in the repository, so on any other
  machine the drones flew without walls.
* ``PolygonNadirCoverageTracker`` is a drop-in replacement for
  ``NadirCoverageTracker`` that (a) measures coverage only inside the building
  outline (the original divided by the bounding box, which capped the octagon
  at ~83 %), (b) pre-marks cells outside the building as seen, so the
  post-waypoint exploration never chases unreachable "gaps" outside the walls,
  and (c) optionally rotates the footprint with the drone's heading.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .geometry import Building
from .mission_io import load_mission


def mainsim_config_from_mission(path) -> tuple:
    d = load_mission(path)
    b: Building = d["building_obj"]
    alt = float(d.get("altitude_m", 2.0))
    minx, miny, maxx, maxy = b.bounds
    # MainSim's trackers assume a box centred on the origin
    width = 2 * max(abs(minx), abs(maxx))
    height = 2 * max(abs(miny), abs(maxy))
    wps = [np.array([[w[0], w[1], alt] for w in dr["waypoints"]], dtype=float) for dr in d["drones"]]
    init = np.array([[dr["start"][0], dr["start"][1], 0.1] for dr in d["drones"]], dtype=float)
    info = {"building": b, "delays": [float(dr.get("start_delay_s", 0.0)) for dr in d["drones"]],
            "method": d.get("method", "mission"), "metrics": d.get("metrics", {})}
    return (len(wps), width, height, wps, init, alt), info


def build_building(pyb_client, building: Building, wall_height: float = 3.0, thickness: float = 0.15,
                   rgba=(0.75, 0.75, 0.78, 1.0), column_rgba=(0.45, 0.45, 0.5, 1.0)) -> List[int]:
    import pybullet as p
    ids = []

    def box_body(cx, cy, cz, hx, hy, hz, yaw, color):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=pyb_client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=list(color), physicsClientId=pyb_client)
        return p.createMultiBody(0, col, vis, [cx, cy, cz], p.getQuaternionFromEuler([0, 0, yaw]),
                                 physicsClientId=pyb_client)

    coords = list(building.outline.exterior.coords)
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        # push the wall outward by half its thickness so the inner face is on the outline
        nx, ny = math.sin(yaw), -math.cos(yaw)
        if building.outline.exterior.is_ccw is False:
            nx, ny = -nx, -ny
        cx, cy = (x0 + x1) / 2 + nx * thickness / 2, (y0 + y1) / 2 + ny * thickness / 2
        ids.append(box_body(cx, cy, wall_height / 2, L / 2 + thickness, thickness / 2, wall_height / 2, yaw, rgba))
    for ob in building.obstacles:
        minx, miny, maxx, maxy = ob.bounds
        ids.append(box_body((minx + maxx) / 2, (miny + maxy) / 2, wall_height / 2, (maxx - minx) / 2,
                            (maxy - miny) / 2, wall_height / 2, 0.0, column_rgba))
    # outline on the floor
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        p.addUserDebugLine([x0, y0, 0.02], [x1, y1, 0.02], [0, 0, 0], 3, 0, physicsClientId=pyb_client)
    return ids


class PolygonNadirCoverageTracker:
    """Same public interface as MainSim.NadirCoverageTracker."""

    def __init__(self, building: Building, area_width: float, area_height: float, resolution: float = 0.2,
                 focal_length=4e-3, sensor_width=6.17e-3, sensor_height=4.55e-3, yaw_aligned: bool = True):
        from shapely import contains_xy
        self.building = building
        self.area_width, self.area_height = area_width, area_height
        self.resolution = resolution
        self.grid_width = int(area_width / resolution)
        self.grid_height = int(area_height / resolution)
        self.f, self.sensor_w, self.sensor_h = focal_length, sensor_width, sensor_height
        self.h_fov = 2 * np.arctan(sensor_width / (2 * focal_length))
        self.v_fov = 2 * np.arctan(sensor_height / (2 * focal_length))
        self.yaw_aligned = yaw_aligned
        xs = -area_width / 2 + (np.arange(self.grid_width) + 0.5) * resolution
        ys = -area_height / 2 + (np.arange(self.grid_height) + 0.5) * resolution
        X, Y = np.meshgrid(xs, ys)
        self.inside = contains_xy(building.outline, X, Y)
        self.coverage_map = np.zeros((self.grid_height, self.grid_width), dtype=np.uint8)
        self.coverage_map[~self.inside] = 255  # never a target for exploration
        self._X, self._Y = X, Y
        self._last = {}
        print(f"✅ Polygon coverage tracker: {building.name}, {int(self.inside.sum()):,} cells inside, "
              f"footprint {'yaw-aligned' if yaw_aligned else 'axis-aligned'}")

    def calculate_footprint(self, altitude):
        return (2 * altitude * np.tan(self.h_fov / 2), 2 * altitude * np.tan(self.v_fov / 2))

    def update(self, drone_positions, altitude, headings: Optional[Sequence[float]] = None):
        gw, gh = self.calculate_footprint(altitude)
        r = math.hypot(gw, gh) / 2
        for k, pos in enumerate(drone_positions):
            x, y = float(pos[0]), float(pos[1])
            if headings is not None:
                yaw = headings[k]
            else:  # heading of travel from the last update
                lx, ly, lyaw = self._last.get(k, (x, y, 0.0))
                yaw = math.atan2(y - ly, x - lx) if math.hypot(x - lx, y - ly) > 0.05 else lyaw
            self._last[k] = (x, y, yaw)
            i0 = max(0, int((x - r + self.area_width / 2) / self.resolution))
            i1 = min(self.grid_width, int((x + r + self.area_width / 2) / self.resolution) + 1)
            j0 = max(0, int((y - r + self.area_height / 2) / self.resolution))
            j1 = min(self.grid_height, int((y + r + self.area_height / 2) / self.resolution) + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            dx = self._X[j0:j1, i0:i1] - x
            dy = self._Y[j0:j1, i0:i1] - y
            if self.yaw_aligned:
                c, s = math.cos(yaw), math.sin(yaw)
                m = (np.abs(dx * c + dy * s) <= gh / 2) & (np.abs(-dx * s + dy * c) <= gw / 2)
            else:
                m = (np.abs(dx) <= gw / 2) & (np.abs(dy) <= gh / 2)
            self.coverage_map[j0:j1, i0:i1][m] = 255

    def get_coverage_percentage(self):
        covered = int(np.sum((self.coverage_map > 0) & self.inside))
        total = int(self.inside.sum())
        return {"covered_cells": covered, "total_possible_cells": total,
                "coverage_percentage": covered / max(total, 1) * 100.0,
                "area_covered_m2": covered * self.resolution ** 2, "total_area_m2": self.building.area}

    def visualize_coverage_map(self, window_name="Coverage Map"):
        try:
            import cv2
            img = cv2.cvtColor(np.where(self.inside, self.coverage_map, 60).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.imshow(window_name, cv2.flip(img, 0))
            cv2.waitKey(1)
        except Exception:
            pass
