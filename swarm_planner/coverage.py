"""Raster coverage evaluator. The camera footprint is stamped continuously
along the flown trajectory (rotated with the direction of travel in ``"yaw"``
mode, world-axis-aligned in ``"axis"`` mode like the thesis simulator), and
coverage % is measured over cells *inside* the building outline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import math

import numpy as np
from shapely import contains_xy

from .camera import Camera
from .geometry import Building
from .kinematics import KinematicModel, sample_positions


@dataclass
class CoverageResult:
    times: np.ndarray                 # evaluation time grid (s)
    curve: np.ndarray                 # coverage % vs time
    first_seen: np.ndarray            # per-cell first time imaged (inf if never), masked cells only
    per_drone_cells: np.ndarray       # (n_drones,) cells first-imaged by each drone
    redundant_pct: float              # % of covered cells imaged by >= 2 drones (within horizon)
    min_separation: float             # min inter-drone distance over the horizon (m)
    extras: Dict = field(default_factory=dict)

    def coverage_at(self, t: float) -> float:
        return float(np.interp(t, self.times, self.curve))

    def time_to(self, pct: float) -> float:
        idx = np.nonzero(self.curve >= pct)[0]
        return float(self.times[idx[0]]) if len(idx) else float("inf")


class CoverageEvaluator:
    def __init__(self, building: Building, camera: Camera, resolution: float = 0.1):
        self.building = building
        self.camera = camera
        self.res = resolution
        minx, miny, maxx, maxy = building.bounds
        self.x0, self.y0 = minx, miny
        self.nx = int(np.ceil((maxx - minx) / resolution))
        self.ny = int(np.ceil((maxy - miny) / resolution))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * resolution
        ys = self.y0 + (np.arange(self.ny) + 0.5) * resolution
        X, Y = np.meshgrid(xs, ys)
        self.mask = contains_xy(building.outline, X, Y)
        self.n_cells = int(self.mask.sum())
        self.hw = int(round(camera.ground_w / 2 / resolution))
        self.hh = int(round(camera.ground_h / 2 / resolution))
        # local cell offsets inside the circumscribed square, for rotated stamps
        r = int(np.ceil(np.hypot(camera.ground_w, camera.ground_h) / 2 / resolution)) + 1
        self.rr = r
        oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
        self.off_x, self.off_y = ox * resolution, oy * resolution

    def evaluate(self, paths: Sequence[Sequence], kin: KinematicModel, horizon: float = 100.0,
                 delays: Optional[Sequence[float]] = None, dt: float = 0.1) -> CoverageResult:
        n = len(paths)
        delays = list(delays) if delays is not None else [0.0] * n
        tq = np.arange(0.0, horizon + 1e-9, dt)
        tracks = []
        for k, pts in enumerate(paths):
            if len(pts) == 0:
                tracks.append(None)
                continue
            times, knots = kin.timeline(pts, delays[k])
            pos = sample_positions(times, knots, tq)
            airborne = tq >= delays[k] + kin.takeoff_time
            # for separation: from the end of the climb to the end of the plan
            tracks.append((pos, airborne, airborne & (tq <= times[-1])))
        return self.evaluate_tracks(tq, tracks)

    def evaluate_tracks(self, tq: np.ndarray, tracks) -> CoverageResult:
        """Score sampled trajectories. ``tracks[k]`` is ``(pos (T,2), imaging (T,), flying (T,))``
        or None: ``imaging`` marks samples where drone k photographs the floor,
        ``flying`` where it counts for the separation metric."""
        n = len(tracks)
        first = np.full((n, self.ny, self.nx), np.inf, dtype=np.float32)
        for k, tr in enumerate(tracks):
            if tr is None:
                continue
            pos, imaging, _ = tr
            self.stamp_track(first[k], pos, tq, imaging)
        global_first = first.min(axis=0)
        fm = global_first[self.mask]
        finite = np.sort(fm[np.isfinite(fm)])
        curve = np.searchsorted(finite, tq, side="right") / max(self.n_cells, 1) * 100.0
        owner = first.argmin(axis=0)[self.mask]
        per_drone = np.array([np.sum((owner == k) & np.isfinite(fm)) for k in range(n)])
        seen_count = np.isfinite(first[:, self.mask]).sum(axis=0)
        covered = seen_count > 0
        redundant = float((seen_count >= 2).sum() / max(covered.sum(), 1) * 100.0)
        min_sep = float("inf")
        valid = [(tr[0], tr[2]) for tr in tracks if tr is not None]
        for a in range(len(valid)):
            for b in range(a + 1, len(valid)):
                both = valid[a][1] & valid[b][1]
                if both.any():
                    d = np.linalg.norm(valid[a][0][both] - valid[b][0][both], axis=1)
                    min_sep = min(min_sep, float(d.min()))
        return CoverageResult(tq, curve, fm, per_drone, redundant, min_sep)

    @staticmethod
    def headings_of(pos: np.ndarray) -> np.ndarray:
        """Direction of travel (rad) per sample; holds the last heading while hovering."""
        vel = np.gradient(pos, axis=0) if len(pos) > 1 else np.zeros_like(pos)
        speed = np.hypot(vel[:, 0], vel[:, 1])
        heading = np.zeros(len(pos))
        moving = np.nonzero(speed > 1e-6)[0]
        h = math.atan2(vel[moving[0], 1], vel[moving[0], 0]) if len(moving) else 0.0
        for i in range(len(pos)):
            if speed[i] > 1e-6:
                h = math.atan2(vel[i, 1], vel[i, 0])
            heading[i] = h
        return heading

    def stamp_track(self, fk: np.ndarray, pos: np.ndarray, tq: np.ndarray, imaging: np.ndarray) -> None:
        heading = self.headings_of(pos)
        last = None
        for i in np.nonzero(imaging)[0]:
            gx = int(math.floor((pos[i, 0] - self.x0) / self.res))
            gy = int(math.floor((pos[i, 1] - self.y0) / self.res))
            key = (gx, gy, round(heading[i], 2) if self.camera.footprint_mode == "yaw" else 0)
            if key == last:
                continue
            last = key
            self.stamp(fk, pos[i, 0], pos[i, 1], heading[i], tq[i], gx, gy)

    def stamp(self, fk: np.ndarray, x: float, y: float, heading: float, t: float,
              gx: Optional[int] = None, gy: Optional[int] = None) -> None:
        """Mark the footprint of a drone at (x, y) as first seen at ``t`` (min with what is there)."""
        if gx is None:
            gx = int(math.floor((x - self.x0) / self.res))
            gy = int(math.floor((y - self.y0) / self.res))
        if self.camera.footprint_mode != "yaw":
            x_lo, x_hi = max(0, gx - self.hw), min(self.nx, gx + self.hw + 1)
            y_lo, y_hi = max(0, gy - self.hh), min(self.ny, gy + self.hh + 1)
            if x_lo < x_hi and y_lo < y_hi:
                sl = fk[y_lo:y_hi, x_lo:x_hi]
                np.minimum(sl, t, out=sl)
            return
        # footprint rotated with the direction of travel (long side across track)
        half_along, half_across = self.camera.ground_h / 2, self.camera.ground_w / 2
        r = self.rr
        c, s_ = math.cos(heading), math.sin(heading)
        cx = self.x0 + (gx + 0.5) * self.res - x
        cy = self.y0 + (gy + 0.5) * self.res - y
        dx, dy = self.off_x + cx, self.off_y + cy
        inside = (np.abs(dx * c + dy * s_) <= half_along) & (np.abs(-dx * s_ + dy * c) <= half_across)
        x_lo, y_lo = gx - r, gy - r
        xs0, ys0 = max(0, -x_lo), max(0, -y_lo)
        xs1 = min(2 * r + 1, self.nx - x_lo)
        ys1 = min(2 * r + 1, self.ny - y_lo)
        if xs0 >= xs1 or ys0 >= ys1:
            return
        sub = fk[y_lo + ys0:y_lo + ys1, x_lo + xs0:x_lo + xs1]
        m = inside[ys0:ys1, xs0:xs1]
        sub[m] = np.minimum(sub[m], t)

    def new_grid(self) -> "CoverageGrid":
        return CoverageGrid(self)

    def coverage_map(self, result: CoverageResult, t: float) -> np.ndarray:
        """2-D array: 1 = covered by time t, 0 = not covered, nan = outside building."""
        img = np.full((self.ny, self.nx), np.nan)
        img[self.mask] = (result.first_seen <= t).astype(float)
        return img


class CoverageGrid:
    """Online coverage raster, updated sample by sample (used while a mission is
    being executed, by the kinematic executor and the PyBullet runner alike)."""

    def __init__(self, evaluator: CoverageEvaluator):
        self.ev = evaluator
        self.first = np.full((evaluator.ny, evaluator.nx), np.inf, dtype=np.float32)

    def stamp(self, x: float, y: float, heading: float, t: float) -> None:
        self.ev.stamp(self.first, x, y, heading, t)

    def stamp_cells(self, iy: np.ndarray, ix: np.ndarray, t: float) -> None:
        """Mark explicit cells (e.g. from a ray-cast camera) as seen at ``t``."""
        sub = self.first[iy, ix]
        self.first[iy, ix] = np.minimum(sub, t)

    def percent(self) -> float:
        return float(np.isfinite(self.first[self.ev.mask]).sum() / max(self.ev.n_cells, 1) * 100.0)

    def covered_xy(self, x: float, y: float) -> bool:
        """True if the cell at (x, y) has been imaged; points outside the raster count as covered."""
        gx = int(math.floor((x - self.ev.x0) / self.ev.res))
        gy = int(math.floor((y - self.ev.y0) / self.ev.res))
        if not (0 <= gx < self.ev.nx and 0 <= gy < self.ev.ny) or not self.ev.mask[gy, gx]:
            return True
        return bool(np.isfinite(self.first[gy, gx]))

    def image(self) -> np.ndarray:
        img = np.full(self.first.shape, np.nan)
        img[self.ev.mask] = np.isfinite(self.first[self.ev.mask]).astype(float)
        return img
