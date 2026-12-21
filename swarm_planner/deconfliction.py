"""Temporal-spatial deconfliction on time-parametrised trajectories.

Thesis section IV.2 only *measured* temporal overlap; here conflicts (two
airborne drones closer than ``min_sep``) are resolved by delaying the start of
the drone that has the most slack, which keeps the makespan as low as possible.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .kinematics import KinematicModel, sample_positions

# Drones count from the end of their climb to the end of their plan (plus the
# landing descent when the plan ends at the take-off spot). A drone on the ground (waiting
# for its start delay) is not a conflict; a drone hovering above its take-off
# spot is, so nobody is routed through it.


def find_conflicts(paths, kin: KinematicModel, delays, min_sep: float, dt: float = 0.1, ignore_ground: bool = True,
                   landing_time: Optional[float] = None):
    land = kin.takeoff_time if landing_time is None else landing_time
    tracks, ends = [], []
    t_end = 0.0
    for pts, dl in zip(paths, delays):
        times, knots = kin.timeline(pts, dl)
        tracks.append((times, knots))
        t_end = max(t_end, times[-1])
    tq = np.arange(0.0, t_end + land + dt, dt)   # + the landing descent
    pos = [sample_positions(t, k, tq) for t, k in tracks]
    # a drone counts from the end of its climb until the end of its plan; a plan
    # that ends back at its take-off spot also counts while it descends onto the
    # pad (kin.takeoff_time), so nobody is routed over a landing drone
    airborne = []
    for pts, (t, k), dl, p in zip(paths, tracks, delays, pos):
        home = len(pts) > 1 and np.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 1e-6
        mask = (tq >= dl + kin.takeoff_time) & (tq <= t[-1] + (land if home else 0.0))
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


HOLD_OFFSET = 0.05  # m


def add_hold(path, j: int):
    """Make the drone hover at ``path[j]`` (the end of its last lane) a little longer
    before it flies home: a 5 cm out-and-back step there costs two full reversals
    (2 * speed / accel, 4 s at the defaults) in the kinematic model, during which
    the drone is held in place. Points are inserted after ``j``, so ``j`` stays the
    index of the last lane point."""
    p = path[j]
    q = path[j + 1] if j + 1 < len(path) else path[j - 1]
    d = float(np.hypot(q[0] - p[0], q[1] - p[1])) or 1.0
    off = (p[0] + HOLD_OFFSET * (q[0] - p[0]) / d, p[1] + HOLD_OFFSET * (q[1] - p[1]) / d)
    return list(path[:j + 1]) + [off, tuple(p)] + list(path[j + 1:])


def resolve_with_holds(paths, kin: KinematicModel, costs: Sequence[float], work_end: Sequence[Optional[int]],
                       min_sep: float = 1.0, step: float = 1.0, max_delay: float = 60.0, max_holds: int = 15,
                       landing_time: Optional[float] = None):
    """Like :func:`resolve`, for plans that end with a flight home. A conflict that
    happens while a drone is on its way home (or landing) is solved by holding
    that drone at the end of its last lane, which costs no coverage; conflicts
    during the inspection are solved by start delays as before.
    Returns (paths, delays, unresolved conflicts, min distance)."""
    paths = [list(p) for p in paths]
    delays = [0.0] * len(paths)
    holds = [0] * len(paths)
    for _ in range(int(max_delay / step) * len(paths) + max_holds * len(paths)):
        conflicts, min_d = find_conflicts(paths, kin, delays, min_sep, landing_time=landing_time)
        if not conflicts:
            return paths, delays, [], min_d
        a, b, t, _ = conflicts[0]
        homing = []
        for k in (a, b):
            j = work_end[k]
            if j is not None and j < len(paths[k]) - 1 and holds[k] < max_holds:
                t_work = kin.timeline(paths[k][:j + 1], delays[k])[0][-1]
                if t >= t_work - 1e-6:
                    homing.append(k)
        if homing:
            # hold the drone that is on its way home; if both are, the one that would land later
            k = max(homing, key=lambda i: kin.timeline(paths[i], delays[i])[0][-1])
            paths[k] = add_hold(paths[k], work_end[k])
            holds[k] += 1
            continue
        fa, fb = costs[a] + delays[a], costs[b] + delays[b]
        k = a if fa <= fb else b
        if delays[k] + step > max_delay:
            k = b if k == a else a
            if delays[k] + step > max_delay:
                break
        delays[k] += step
    conflicts, min_d = find_conflicts(paths, kin, delays, min_sep, landing_time=landing_time)
    return paths, delays, conflicts, min_d
