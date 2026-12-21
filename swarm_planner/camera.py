"""Nadir camera footprint model, identical to MainSim's NadirCoverageTracker."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Camera:
    """Defaults reproduce MainSim.py: f = 4 mm, 6.17 x 4.55 mm sensor, so at 2 m
    the ground footprint is 3.085 m by 2.275 m.

    ``footprint_mode``:
      * ``"yaw"`` (default, physical): the camera is fixed to the body and the
        drone yaws into its direction of travel, so the long side (3.085 m) is
        always across track and the swath does not depend on heading.
      * ``"axis"``: footprint stays world-axis-aligned whatever the heading,
        exactly like MainSim's NadirCoverageTracker. Under this model diagonal
        sweeps look artificially wide (the rectangle's diagonal projects to
        3.8 m), so it is kept only to reproduce the thesis metric.
    """

    focal_length: float = 4.0e-3
    sensor_width: float = 6.17e-3
    sensor_height: float = 4.55e-3
    altitude: float = 2.0
    footprint_mode: str = "yaw"

    @property
    def hfov(self) -> float:
        return 2 * math.atan(self.sensor_width / (2 * self.focal_length))

    @property
    def vfov(self) -> float:
        return 2 * math.atan(self.sensor_height / (2 * self.focal_length))

    @property
    def ground_w(self) -> float:
        return 2 * self.altitude * math.tan(self.hfov / 2)

    @property
    def ground_h(self) -> float:
        return 2 * self.altitude * math.tan(self.vfov / 2)

    def swath(self, heading: float) -> float:
        """Width of the strip imaged while flying along ``heading`` (rad)."""
        if self.footprint_mode == "yaw":
            return self.ground_w
        return abs(self.ground_w * math.sin(heading)) + abs(self.ground_h * math.cos(heading))

    def half_length(self, heading: float) -> float:
        """Half extent of the footprint along the flight direction."""
        if self.footprint_mode == "yaw":
            return self.ground_h / 2
        return (abs(self.ground_w * math.cos(heading)) + abs(self.ground_h * math.sin(heading))) / 2
