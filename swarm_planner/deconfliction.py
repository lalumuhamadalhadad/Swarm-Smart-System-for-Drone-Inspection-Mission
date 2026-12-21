"""Temporal-spatial deconfliction on time-parametrised trajectories.

Thesis section IV.2 only *measured* temporal overlap; here conflicts (two
airborne drones closer than ``min_sep``) are resolved by delaying the start of
the drone that has the most slack, which keeps the makespan as low as possible.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .kinematics import KinematicModel, sample_positions

# Drones count from the end of their climb to the end of their plan (or to the
# start of the final approach to the landing pad). A drone on the ground (waiting
# for its start delay) is not a conflict; a drone hovering above its take-off
# spot is, so nobody is routed through it.


def find_conflicts(paths, kin: KinematicModel, delays, min_sep: float, dt: float = 0.1, ignore_ground: bool = True):
    tracks, ends = [], []
    t_end = 0.0
    for pts, dl in zip(paths, delays):
        times, knots = kin.timeline(pts, dl)
        tracks.append((times, knots))
        t_end = max(t_end, times[-1])
    tq = np.arange(0.0, t_end + dt, dt)
    pos = [sample_positions(t, k, tq) for t, k in tracks]
    # a drone counts from the end of its climb until the end of its plan; a plan
    # that ends back at its take-off spot stops counting on the final approach
    # (the last ``min_sep`` metres), the mirror image of the climb
    airborne = []
    for pts, (t, k), dl, p in zip(paths, tracks, delays, pos):
        mask = (tq >= dl + kin.takeoff_time) & (tq <= t[-1])
        if len(pts) > 1 and np.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 1e-6:
            far = np.nonzero(mask & (np.linalg.norm(p - np.asarray(pts[-1][:2]), axis=1) >= min_sep))[0]
            if len(far):
                mask &= tq <= tq[far[-1]]
        airborne.append(mask)
    conflicts = []
    min_d = float("inf")
    for a in range(len(paths)):
        for b in range(a + 1, len(paths)):
            both = airborne[a] & airborne[b] if ignore_ground else np.ones_like(tq, bool)
            if not both.any():
                continue
            d = np.linalg.norm(pos[a] - pos[b], axis=1)
            d = np.where(both, d, np.inf)
            min_d = min(min_d, float(d.min()))
            bad = np.nonzero(d < min_sep)[0]
            if len(bad):
                conflicts.append((a, b, float(tq[bad[0]]), float(d[bad].min())))
    return conflicts, min_d


def resolve(paths, kin: KinematicModel, costs: Sequence[float], min_sep: float = 1.0, step: float = 1.0,
            max_delay: float = 60.0) -> Tuple[List[float], List[tuple], float]:
    delays = [0.0] * len(paths)
    for _ in range(int(max_delay / step) * len(paths)):
        conflicts, min_d = find_conflicts(paths, kin, delays, min_sep)
        if not conflicts:
            return delays, [], min_d
        a, b, t, _ = conflicts[0]
        # delay the one that finishes earlier (has slack)
        fa, fb = costs[a] + delays[a], costs[b] + delays[b]
        k = a if fa <= fb else b
        if delays[k] + step > max_delay:
            k = b if k == a else a
            if delays[k] + step > max_delay:
                break
        delays[k] += step
    conflicts, min_d = find_conflicts(paths, kin, delays, min_sep)
    return delays, conflicts, min_d
