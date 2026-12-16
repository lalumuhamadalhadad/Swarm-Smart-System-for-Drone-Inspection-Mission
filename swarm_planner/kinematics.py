"""Point-mass kinematic model used to time-parametrise waypoint paths.

Cruise at ``speed``; every corner of turning angle phi costs an extra
``(speed / accel) * (1 - cos(phi)) / 2`` seconds (0 s when going straight,
speed/accel for a full reversal) which models decelerating into the corner and
re-accelerating out of it. During that time the drone is held at the corner,
which is a good approximation for coverage bookkeeping.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

XY = Tuple[float, float]


@dataclass
class KinematicModel:
    speed: float = 1.0        # m/s, thesis cruise speed
    accel: float = 0.5        # m/s^2, effective accel/decel of the velocity controller
    takeoff_time: float = 3.0  # s spent climbing to altitude before the first leg

    def turn_loss(self, phi: float) -> float:
        return (self.speed / self.accel) * (1.0 - math.cos(phi)) / 2.0

    def path_time(self, pts: Sequence[XY]) -> float:
        """Total time to fly the polyline ``pts`` from rest (excluding takeoff)."""
        if len(pts) < 2:
            return 0.0
        t = self.speed / self.accel  # initial acceleration + final braking (v/2a each)
        prev_dir = None
        for a, b in zip(pts[:-1], pts[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            d = math.hypot(dx, dy)
            if d < 1e-9:
                continue
            t += d / self.speed
            if prev_dir is not None:
                cosang = max(-1.0, min(1.0, (prev_dir[0] * dx + prev_dir[1] * dy) / d))
                t += self.turn_loss(math.acos(cosang))
            prev_dir = (dx / d, dy / d)
        return t

    def timeline(self, pts: Sequence[XY], start_delay: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Return knot times and knot positions (with dwell knots at corners)
        so that positions can be linearly interpolated at any time."""
        pts = [tuple(p) for p in pts]
        if not pts:
            return np.zeros(1), np.zeros((1, 2))
        t = start_delay + self.takeoff_time
        times = [start_delay, t]
        knots = [pts[0], pts[0]]
        # merge consecutive duplicates
        clean = [pts[0]]
        for p in pts[1:]:
            if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-9:
                clean.append(p)
        if len(clean) == 1:
            return np.array(times), np.array(knots, dtype=float)
        t += self.speed / (2 * self.accel)  # initial acceleration lag
        times.append(t)
        knots.append(clean[0])
        prev_dir = None
        for a, b in zip(clean[:-1], clean[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            d = math.hypot(dx, dy)
            if prev_dir is not None:
                cosang = max(-1.0, min(1.0, (prev_dir[0] * dx + prev_dir[1] * dy) / d))
                loss = self.turn_loss(math.acos(cosang))
                if loss > 1e-9:
                    t += loss
                    times.append(t)
                    knots.append(a)
            t += d / self.speed
            times.append(t)
            knots.append(b)
            prev_dir = (dx / d, dy / d)
        t += self.speed / (2 * self.accel)
        times.append(t)
        knots.append(clean[-1])
        return np.array(times), np.array(knots, dtype=float)


def sample_positions(times: np.ndarray, knots: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Linear interpolation of knot positions; holds the last position."""
    x = np.interp(t_query, times, knots[:, 0])
    y = np.interp(t_query, times, knots[:, 1])
    return np.stack([x, y], axis=1)


def path_length(pts: Sequence[XY]) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])))
