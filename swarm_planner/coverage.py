"""Raster coverage evaluator consistent with MainSim's NadirCoverageTracker:
axis-aligned ground footprint (ground_w x ground_h) stamped continuously along
the flown trajectory, coverage % measured over cells *inside* the building
outline (MainSim measures over the bounding box, which caps non-rectangular
buildings below 100 %)."""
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
        first = np.full((n, self.ny, self.nx), np.inf, dtype=np.float32)
        tracks, flying = [], []
        for k, pts in enumerate(paths):
            if len(pts) == 0:
                tracks.append(None)
                flying.append(None)
                continue
            times, knots = kin.timeline(pts, delays[k])
            pos = sample_positions(times, knots, tq)
            tracks.append(pos)
            airborne = tq >= delays[k] + kin.takeoff_time
            # for separation: only while executing the plan and after leaving the take-off spot
            departed = np.maximum.accumulate(np.linalg.norm(pos - knots[0], axis=1)) >= 0.5
            flying.append(airborne & departed & (tq <= times[-1]))
            gx = np.floor((pos[:, 0] - self.x0) / self.res).astype(int)
            gy = np.floor((pos[:, 1] - self.y0) / self.res).astype(int)
            fk = first[k]
            if self.camera.footprint_mode == "yaw":
                self._stamp_yaw(fk, pos, gx, gy, tq, airborne)
                continue
            last = None
            for i in np.nonzero(airborne)[0]:
                cell = (gx[i], gy[i])
                if cell == last:
                    continue
                last = cell
                x_lo, x_hi = max(0, gx[i] - self.hw), min(self.nx, gx[i] + self.hw + 1)
                y_lo, y_hi = max(0, gy[i] - self.hh), min(self.ny, gy[i] + self.hh + 1)
                if x_lo >= x_hi or y_lo >= y_hi:
                    continue
                sl = fk[y_lo:y_hi, x_lo:x_hi]
                np.minimum(sl, tq[i], out=sl)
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
        valid = [(tr, fl) for tr, fl in zip(tracks, flying) if tr is not None]
        for a in range(len(valid)):
            for b in range(a + 1, len(valid)):
                both = valid[a][1] & valid[b][1]
                if both.any():
                    d = np.linalg.norm(valid[a][0][both] - valid[b][0][both], axis=1)
                    min_sep = min(min_sep, float(d.min()))
        return CoverageResult(tq, curve, fm, per_drone, redundant, min_sep)

    def _stamp_yaw(self, fk, pos, gx, gy, tq, airborne):
        """Footprint rotated with the direction of travel (long side across track)."""
        vel = np.gradient(pos, axis=0)
        speed = np.hypot(vel[:, 0], vel[:, 1])
        heading = np.zeros(len(pos))
        h = None
        moving = np.nonzero(speed > 1e-6)[0]
        if len(moving):
            h = math.atan2(vel[moving[0], 1], vel[moving[0], 0])
        else:
            h = 0.0
        for i in range(len(pos)):
            if speed[i] > 1e-6:
                h = math.atan2(vel[i, 1], vel[i, 0])
            heading[i] = h
        half_along, half_across = self.camera.ground_h / 2, self.camera.ground_w / 2
        r = self.rr
        last = None
        for i in np.nonzero(airborne)[0]:
            key = (gx[i], gy[i], round(heading[i], 2))
            if key == last:
                continue
            last = key
            c, s_ = math.cos(heading[i]), math.sin(heading[i])
            # cell-centre offsets relative to the exact drone position
            cx = self.x0 + (gx[i] + 0.5) * self.res - pos[i, 0]
            cy = self.y0 + (gy[i] + 0.5) * self.res - pos[i, 1]
            dx, dy = self.off_x + cx, self.off_y + cy
            inside = (np.abs(dx * c + dy * s_) <= half_along) & (np.abs(-dx * s_ + dy * c) <= half_across)
            x_lo, y_lo = gx[i] - r, gy[i] - r
            xs0, ys0 = max(0, -x_lo), max(0, -y_lo)
            xs1 = min(2 * r + 1, self.nx - x_lo)
            ys1 = min(2 * r + 1, self.ny - y_lo)
            if xs0 >= xs1 or ys0 >= ys1:
                continue
            sub = fk[y_lo + ys0:y_lo + ys1, x_lo + xs0:x_lo + xs1]
            m = inside[ys0:ys1, xs0:xs1]
            sub[m] = np.minimum(sub[m], tq[i])

    def coverage_map(self, result: CoverageResult, t: float) -> np.ndarray:
        """2-D array: 1 = covered by time t, 0 = not covered, nan = outside building."""
        img = np.full((self.ny, self.nx), np.nan)
        img[self.mask] = (result.first_seen <= t).astype(float)
        return img
