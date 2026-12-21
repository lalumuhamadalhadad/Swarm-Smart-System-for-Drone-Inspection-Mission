"""In-flight execution monitoring and re-planning (closed-loop swarm layer).

The planner produces an offline plan. During the mission the
:class:`MissionExecutor` watches the swarm and re-plans the *remaining* work
when something goes wrong:

* **drone lost** (no heartbeat / crashed): its unfinished lanes are handed to
  the survivors after a detection latency;
* **drone lagging** (behind its schedule by more than ``lag_threshold`` s, e.g.
  degraded motor, headwind, low battery): work is rebalanced using the speed
  measured for that drone;
* **drone idle while others still have work**: rebalancing pulls work forward.

Re-planning reuses the planner's own machinery: the floor is decomposed into
lanes once; at re-plan time the pieces of lanes still unseen on the online
coverage map are re-allocated with the min-max allocator (scaled by each
drone's measured speed), routed, and deconflicted with hover delays.

The executor is simulator-agnostic. :func:`simulate_execution` drives it with
the point-mass kinematic model (fast, used by the optimiser, the benchmark and
the dashboard); ``swarm_sim`` drives the same object from PyBullet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Point
from shapely.ops import nearest_points

from .camera import Camera
from .coverage import CoverageEvaluator, CoverageGrid, CoverageResult
from .decomposition import Lane, make_lanes
from .deconfliction import resolve, resolve_with_holds
from .geometry import Building
from .kinematics import KinematicModel, sample_positions
from .routing import allocate
from .transit import TransitPlanner, pad_avoiding

XY = Tuple[float, float]


@dataclass
class Disturbance:
    """``fail``: drone stops (motor/power loss) at ``time``.
    ``slow``: from ``time`` on the drone can only reach ``factor`` x nominal speed."""
    kind: str
    drone: int
    time: float
    factor: float = 0.5

    def to_dict(self) -> Dict:
        return {"kind": self.kind, "drone": self.drone, "time": self.time, "factor": self.factor}

    @staticmethod
    def parse(spec: str) -> "Disturbance":
        """``fail:0@30`` or ``slow:1@20x0.5``."""
        kind, rest = spec.split(":")
        drone, rest = rest.split("@")
        factor = 0.5
        if "x" in rest:
            rest, f = rest.split("x")
            factor = float(f)
        return Disturbance(kind, int(drone), float(rest), factor)


@dataclass
class ReplanPolicy:
    enabled: bool = True
    detect_latency: float = 1.0     # s before a silent drone is declared lost
    lag_threshold: float = 4.0      # s behind schedule that triggers rebalancing
    idle_threshold: float = 8.0     # s of work left elsewhere when a drone goes idle
    min_interval: float = 5.0       # s between two re-plans
    min_piece: float = 1.0          # m, shortest unseen lane piece worth flying
    sample_step: float = 0.25       # m, lane sampling used to find unseen pieces
    # candidate plans are compared by predicting the rest of the mission with the
    # measured speeds: score = coverage@horizon - makespan_weight * finish time
    #                          - completeness_weight * max(0, target - final coverage)
    horizon: float = 100.0
    makespan_weight: float = 0.02
    completeness_target: float = 99.0
    completeness_weight: float = 1.0
    max_mopups: int = 3             # re-plans allowed once every drone has finished


@dataclass
class DronePlan:
    waypoints: List[XY]
    times: np.ndarray               # absolute knot times
    knots: np.ndarray
    work_end: Optional[float] = None  # time the last lane is done (then the drone flies home and lands)

    @property
    def end(self) -> float:
        return float(self.times[-1])

    @property
    def done_working(self) -> float:
        return self.end if self.work_end is None else self.work_end

    def pos(self, tau: float) -> np.ndarray:
        return sample_positions(self.times, self.knots, np.array([tau]))[0]


@dataclass
class ExecutionLog:
    t: float
    kind: str
    detail: str


class MissionExecutor:
    def __init__(self, building: Building, camera: Camera, kin: KinematicModel, waypoints: Sequence[Sequence[XY]],
                 delays: Optional[Sequence[float]] = None, heading_deg: float = 90.0, overlap: float = 0.05,
                 wall_margin: float = 1.5, min_separation: float = 1.0, policy: Optional[ReplanPolicy] = None,
                 evaluator: Optional[CoverageEvaluator] = None, resolution: float = 0.1,
                 base_lanes: Optional[Sequence[Lane]] = None, return_home: bool = True,
                 work_end_index: Optional[Sequence[Optional[int]]] = None):
        self.building, self.camera, self.kin = building, camera, kin
        self.kin_air = replace(kin, takeoff_time=0.0)
        self.policy = policy or ReplanPolicy()
        self.min_sep = min_separation
        self.wall_margin = wall_margin
        self.ev = evaluator or CoverageEvaluator(building, camera, resolution)
        self.grid = CoverageGrid(self.ev)
        n = len(waypoints)
        delays = list(delays) if delays is not None else [0.0] * n
        flyable = building.flyable(wall_margin)
        self.flyable = flyable
        self.transit = TransitPlanner(flyable)
        self.return_home = return_home
        self.plans: List[DronePlan] = []
        self.starts = [tuple(w[0][:2]) for w in waypoints]
        self._pad_tp: Dict[int, TransitPlanner] = {}
        work_idx = list(work_end_index) if work_end_index is not None else [None] * len(waypoints)
        for k, w in enumerate(waypoints):
            w = [tuple(p[:2]) for p in w]
            j = work_idx[k]
            if j is None:
                j = len(w) - 1
                if return_home and len(w) > 1 and math.dist(w[-1], w[0]) > 1e-6:
                    w = w + self._home_leg(w[-1], w[0])[1:]
            t, kn = kin.timeline(w, delays[k])
            we = kin.timeline(w[:j + 1], delays[k])[0][-1] if (return_home and len(w) > 1) else None
            self.plans.append(DronePlan(w, t, kn, we))
        self.n = n
        self.alive = [True] * n
        self.retired = [False] * n      # finished and landed at home
        self._flown = [False] * n
        self.silent_since: List[Optional[float]] = [None] * n
        self.speed_est = [1.0] * n
        # schedule each drone is expected to keep: progress ~ p0 + rate * (t - t0)
        self._sched = [(0.0, 0.0, 1.0)] * n
        self._hist: List[List[Tuple[float, float]]] = [[] for _ in range(n)]  # (t, progress)
        self._last_xy: List[Optional[np.ndarray]] = [None] * n
        self._heading = [0.0] * n
        self.last_replan = -math.inf
        self._progress_hint: Dict[int, float] = {}
        self._mopups, self._mopup_cov = 0, -1.0
        self.n_replans = 0
        self.log: List[ExecutionLog] = []
        # the work to be done, as lanes; pieces still unseen are what gets re-allocated
        self.base_lanes = list(base_lanes) if base_lanes else make_lanes(building, camera, heading_deg, overlap,
                                                                         wall_margin)

    def _home_leg(self, a: XY, home: XY) -> List[XY]:
        """Collision-free path from ``a`` back to the take-off spot ``home``,
        keeping clear of the other drones' pads."""
        sa = self._snap(np.asarray(a, float))
        k = min(range(len(self.starts)), key=lambda j: math.dist(self.starts[j], home)) if self.starts else None
        tp = self.transit
        if k is not None and len(self.starts) > 1:
            if k not in self._pad_tp:
                self._pad_tp[k] = pad_avoiding(self.flyable, self.starts, k, 0.9 * self.min_sep)
            tp = self._pad_tp[k]
        path = [tuple(a)] + ([sa] if math.dist(sa, a) > 1e-6 else []) + tp.path(sa, tuple(home))[1:]
        out = [path[0]]
        for q in path[1:]:
            if math.dist(q, out[-1]) > 1e-6:
                out.append(q)
        return out

    def retire(self, k: int, t: float) -> None:
        """Drone k is back home and landed: no longer available, not a failure."""
        if not self.retired[k]:
            self.retired[k] = True
            self.log.append(ExecutionLog(t, "home", f"drone {k} landed at its take-off spot"))

    # ---- what the drones should do -------------------------------------------------
    def plan_end(self, k: int) -> float:
        return self.plans[k].end

    def reference(self, k: int, tau: float) -> np.ndarray:
        """Planned (x, y) for drone k at plan progress time ``tau``."""
        return self.plans[k].pos(tau)

    def airborne(self, k: int, tau: float) -> bool:
        """True once drone k has taken off (it then images the floor until lost)."""
        if not self._flown[k]:
            p = self.plans[k]
            self._flown[k] = len(p.times) > 1 and tau >= p.times[1]
        return self._flown[k]

    # ---- what the swarm reports ----------------------------------------------------
    def observe(self, t: float, positions: Sequence[Sequence[float]], progress: Sequence[float],
                healthy: Sequence[bool], imaging: Optional[Sequence[bool]] = None) -> bool:
        """Feed one monitoring sample. ``progress[k]`` is drone k's plan-time
        (how far along its own plan it is, in seconds of the plan's schedule).
        Returns True if a re-plan happened."""
        pos = [np.asarray(p[:2], float) for p in positions]
        self._progress_hint = {k: float(progress[k]) for k in range(self.n)}
        for k in range(self.n):
            if not self.alive[k]:
                continue
            img = imaging[k] if imaging is not None else self.airborne(k, progress[k])
            last = self._last_xy[k]
            if last is not None and np.linalg.norm(pos[k] - last) > 1e-4:
                self._heading[k] = math.atan2(pos[k][1] - last[1], pos[k][0] - last[0])
            self._last_xy[k] = pos[k]
            if healthy[k] and img:
                self.grid.stamp(pos[k][0], pos[k][1], self._heading[k], t)
            h = self._hist[k]
            h.append((t, progress[k]))
            while h and h[0][0] < t - 6.0:
                h.pop(0)
            if len(h) >= 2 and h[-1][0] - h[0][0] >= 3.0:
                rate = (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0])
                # only meaningful while flying a leg (not hovering on a delay or finished)
                if progress[k] < self.plans[k].done_working - 0.5 and progress[k] > self.plans[k].times[0] + 0.5:
                    self.speed_est[k] = float(np.clip(rate, 0.1, 1.0))
        reason = None
        for k in range(self.n):
            if not self.alive[k] or self.retired[k]:
                continue
            if not healthy[k]:
                if self.silent_since[k] is None:
                    self.silent_since[k] = t
                if t - self.silent_since[k] >= self.policy.detect_latency:
                    self.alive[k] = False
                    self.log.append(ExecutionLog(t, "lost", f"drone {k} declared lost"))
                    reason = reason or f"drone {k} lost"
            else:
                self.silent_since[k] = None
        if not self.policy.enabled:
            return False
        if reason is None and t - self.last_replan >= self.policy.min_interval:
            alive = [k for k in range(self.n) if self.alive[k] and not self.retired[k]]
            for k in alive:
                t0, p0, r = self._sched[k]
                lag = (p0 + r * (t - t0) - progress[k]) / max(r, 1e-3)
                if lag > self.policy.lag_threshold and progress[k] < self.plans[k].done_working - 0.5:
                    reason = f"drone {k} {lag:.1f}s behind schedule"
                    break
            if reason is None:
                idle = [k for k in alive if progress[k] >= self.plans[k].done_working - 1e-6]
                busy_left = max((((self.plans[j].done_working - progress[j]) / max(self.speed_est[j], 0.1))
                                 for j in alive if j not in idle), default=0.0)
                if idle and busy_left > self.policy.idle_threshold:
                    reason = f"drone {idle[0]} idle, {busy_left:.0f}s of work left elsewhere"
                elif alive and len(idle) == len(alive) and self._mopups < self.policy.max_mopups:
                    # everyone finished: fly over whatever the plan missed
                    cov = self.grid.percent()
                    if cov < self.policy.completeness_target and cov > self._mopup_cov + 0.1:
                        self._mopups += 1
                        self._mopup_cov = cov
                        reason = f"plan finished at {cov:.1f}% coverage, mopping up gaps"
        if reason is None:
            return False
        return self.replan(t, pos, reason)

    # ---- re-planning ---------------------------------------------------------------
    def remaining_lanes(self) -> List[Lane]:
        out: List[Lane] = []
        pol = self.policy
        for ln in self.base_lanes:
            L = ln.length
            if L < 1e-6:
                if not self._seen(ln.a, (1.0, 0.0)):
                    out.append(ln)
                continue
            ux, uy = (ln.b[0] - ln.a[0]) / L, (ln.b[1] - ln.a[1]) / L
            m = max(2, int(math.ceil(L / pol.sample_step)) + 1)
            s = np.linspace(0.0, L, m)
            unseen = np.array([not self._seen((ln.a[0] + ux * v, ln.a[1] + uy * v), (ux, uy)) for v in s])
            # close small seen gaps, then extract unseen runs
            pieces, i = [], 0
            while i < m:
                if not unseen[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < m and unseen[j + 1]:
                    j += 1
                pieces.append([s[i], s[j]])
                i = j + 1
            merged = []
            for a, b in pieces:
                if merged and a - merged[-1][1] < pol.min_piece:
                    merged[-1][1] = b
                else:
                    merged.append([a, b])
            for idx, (a, b) in enumerate(merged):
                # pad by half the footprint length so the ends get imaged
                a = max(0.0, a - pol.sample_step)
                b = min(L, b + pol.sample_step)
                if b - a < pol.min_piece and len(merged) > 1:
                    continue
                pa = (ln.a[0] + ux * a, ln.a[1] + uy * a)
                pb = (ln.a[0] + ux * b, ln.a[1] + uy * b)
                out.append(Lane(pa, pb, ln.row, ln.col * 100 + idx))
        return out

    def _seen(self, p: XY, u: XY) -> bool:
        # a lane point is done when the strip across it (centre and both edges) is imaged
        nx, ny = -u[1], u[0]
        e = max(0.0, self.camera.ground_w / 2 - 2.5 * self.ev.res)
        return all(self.grid.covered_xy(p[0] + nx * o, p[1] + ny * o) for o in (0.0, e, -e))

    def _snap(self, p: np.ndarray) -> XY:
        pt = Point(float(p[0]), float(p[1]))
        inner = self.flyable.buffer(-0.05)
        if inner.contains(pt) or inner.is_empty:
            return (float(p[0]), float(p[1]))
        q = nearest_points(inner, pt)[0]
        return (q.x, q.y)

    def replan(self, t: float, positions: Sequence[np.ndarray], reason: str) -> bool:
        """Build candidate plans for the remaining work, predict each one and keep
        the best (model-predictive re-planning). Candidates: keep the current plans
        (only valid if nobody was lost), and re-allocate the unseen lane pieces with
        and without local search."""
        alive = [k for k in range(self.n) if self.alive[k] and not self.retired[k]]
        self.last_replan = t
        if not alive:
            return False
        cur = {k: (float(positions[k][0]), float(positions[k][1])) for k in alive}
        lanes = self.remaining_lanes()
        if not lanes:
            self.log.append(ExecutionLog(t, "keep", f"{reason}: nothing left to fly"))
            return False
        rates = {k: max(self.speed_est[k], 0.1) for k in alive}
        cands = [("keep", None)]
        starts = [self._snap(np.array(cur[k])) for k in alive]
        scale = [1.0 / rates[k] for k in alive]
        for improve in (False, True):
            sol, rc = allocate(lanes, starts, self.kin_air, self.transit, improve=improve, time_scale=scale)
            wps, ts = [], []
            for i, k in enumerate(alive):
                order = sol.routes[i]
                if not order:
                    wps.append([cur[k]])
                    ts.append(0.0)
                    continue
                tt, dirs = rc.route(i, order)
                poly = rc.polyline(i, order, dirs)
                if math.dist(poly[0], cur[k]) > 1e-3:
                    poly = [cur[k]] + poly
                wps.append(poly)
                ts.append(tt)
            work_n = [len(w) for w in wps]
            if self.return_home:
                wps = [w + self._home_leg(w[-1], self.starts[k])[1:] for w, k in zip(wps, alive)]
            if self.return_home:
                wps, delays, _, _ = resolve_with_holds(wps, self.kin_air, ts, [n_ - 1 for n_ in work_n],
                                                       self.min_sep, max_delay=30.0,
                                                       landing_time=self.kin.takeoff_time)
            else:
                delays, _, _ = resolve(wps, self.kin_air, ts, self.min_sep, max_delay=30.0)
            plans = {}
            for i, k in enumerate(alive):
                tt, kn = self.kin_air.timeline(wps[i], delays[i])
                we = self.kin_air.timeline(wps[i][:work_n[i]], delays[i])[0][-1] + t if work_n[i] < len(wps[i]) else None
                plans[k] = DronePlan(wps[i], tt + t, kn, we)
            cands.append(("reallocate" + ("+LS" if improve else ""), plans))
        scored = []
        for name, plans in cands:
            pl = {k: (self.plans[k] if plans is None else plans[k]) for k in alive}
            prog = {k: (self._progress_hint.get(k, t) if plans is None else t) for k in alive}
            scored.append((self._predict(pl, prog, rates, t), name, plans))
        best = max(scored, key=lambda x: x[0][0])
        (score, cov_h, finish), name, plans = best
        if plans is not None:
            for k in alive:
                self.plans[k] = plans[k]
                self._sched[k] = (t, t, rates[k])
            self.n_replans += 1
        else:  # plans kept: expect the measured speeds from now on
            for k in alive:
                self._sched[k] = (t, self._progress_hint.get(k, t), rates[k])
        alts = ", ".join(f"{n_}={sc[0]:.1f}" for sc, n_, _ in scored)
        self.log.append(ExecutionLog(t, "replan" if plans is not None else "keep",
                                     f"{reason}: {len(lanes)} unseen lane pieces, {len(alive)} drones; "
                                     f"chose {name} (predicted finish {finish:.0f}s; scores {alts})"))
        return plans is not None

    def _predict(self, plans: Dict[int, DronePlan], progress: Dict[int, float], rates: Dict[int, float],
                 t: float, dt: float = 0.2) -> Tuple[float, float, float]:
        """Fly ``plans`` forward from time t with the measured speed of each drone and
        return (score, coverage@horizon, finish time)."""
        first = self.grid.first.copy()
        p = self.policy
        finish = t
        for k, pl in plans.items():
            tau0, r = progress[k], rates[k]
            dur = max(0.0, (pl.end - tau0) / r)
            finish = max(finish, t + dur)
            if dur <= 0:
                continue
            ts = np.arange(0.0, dur + dt, dt)
            taus = np.minimum(tau0 + r * ts, pl.end)
            pos = sample_positions(pl.times, pl.knots, taus)
            self.ev.stamp_track(first, pos, t + ts, np.ones(len(ts), bool))
        fm = first[self.ev.mask]
        n = max(self.ev.n_cells, 1)
        cov_h = float(np.sum(fm <= p.horizon) / n * 100.0)
        final = float(np.isfinite(fm).sum() / n * 100.0)
        score = cov_h - p.makespan_weight * finish - p.completeness_weight * max(0.0, p.completeness_target - final)
        return score, cov_h, finish

    def _hover_plan(self, p: XY, t: float) -> DronePlan:
        return DronePlan([p], np.array([t]), np.array([p], float))

    def summary(self) -> Dict:
        return {"replans": self.n_replans, "lost": [k for k in range(self.n) if not self.alive[k]],
                "home": [k for k in range(self.n) if self.retired[k]],
                "speed_estimate": self.speed_est, "log": [e.__dict__ for e in self.log]}


@dataclass
class ExecutionResult:
    coverage: CoverageResult
    executor: MissionExecutor
    positions: np.ndarray          # (n, T, 2)
    active: np.ndarray             # (n, T) drone alive and airborne
    times: np.ndarray
    disturbances: List[Disturbance] = field(default_factory=list)



def simulate_execution(building: Building, camera: Camera, kin: KinematicModel, waypoints, delays=None,
                       disturbances: Sequence[Disturbance] = (), policy: Optional[ReplanPolicy] = None,
                       heading_deg: float = 90.0, overlap: float = 0.05, wall_margin: float = 1.5,
                       min_separation: float = 1.0, horizon: float = 200.0, dt: float = 0.1,
                       evaluator: Optional[CoverageEvaluator] = None,
                       base_lanes: Optional[Sequence[Lane]] = None,
                       work_end_index: Optional[Sequence[Optional[int]]] = None) -> ExecutionResult:
    """Fly the mission with the point-mass model, inject ``disturbances`` and let
    the executor re-plan. Each drone advances along its *current* plan at its
    physical speed factor (1, or ``factor`` after a ``slow`` disturbance)."""
    ex = MissionExecutor(building, camera, kin, waypoints, delays, heading_deg, overlap, wall_margin,
                         min_separation, policy, evaluator, base_lanes=base_lanes, work_end_index=work_end_index)
    n = ex.n
    tq = np.arange(0.0, horizon + 1e-9, dt)
    T = len(tq)
    pos = np.zeros((n, T, 2))
    active = np.zeros((n, T), bool)
    tau = [0.0] * n
    rate = [1.0] * n
    dead = [False] * n
    plan_ids = [id(p) for p in ex.plans]
    pending = sorted(disturbances, key=lambda d: d.time)
    cur = [np.array(ex.plans[k].pos(0.0)) for k in range(n)]
    for i, t in enumerate(tq):
        while pending and pending[0].time <= t + 1e-9:
            d = pending.pop(0)
            if d.kind == "fail":
                dead[d.drone] = True
            elif d.kind == "slow":
                rate[d.drone] = d.factor
        for k in range(n):
            if i > 0 and not dead[k]:
                if id(ex.plans[k]) != plan_ids[k]:
                    plan_ids[k] = id(ex.plans[k])
                    tau[k] = tq[i - 1]  # the new plan was issued at the previous sample
                p = ex.plans[k]
                tau[k] = min(tau[k] + rate[k] * dt, max(p.end, tau[k]))
                cur[k] = np.array(p.pos(tau[k]))
            if not dead[k] and ex.alive[k] and tau[k] >= ex.plans[k].end - 1e-9 and ex.plans[k].work_end is not None:
                ex.retire(k, t)
            pos[k, i] = cur[k]
            active[k, i] = ex.alive[k] and not dead[k] and not ex.retired[k] and ex.airborne(k, tau[k])
        ex.observe(t, [pos[k, i] for k in range(n)], tau, [not d for d in dead],
                   imaging=[bool(active[k, i]) for k in range(n)])
    tracks = []
    for k in range(n):
        tracks.append((pos[k], active[k], active[k]))
    ev = ex.ev
    cov = ev.evaluate_tracks(tq, tracks)
    return ExecutionResult(cov, ex, pos, active, tq, list(disturbances))


def execute_mission(m, disturbances: Sequence[Disturbance] = (), policy: Optional[ReplanPolicy] = None,
                    horizon: Optional[float] = None, evaluator: Optional[CoverageEvaluator] = None) -> ExecutionResult:
    """:func:`simulate_execution` for a planned :class:`~swarm_planner.planner.Mission`."""
    c = m.config
    h = horizon if horizon is not None else max(c.horizon, m.makespan * 1.8 + 20.0)
    pol = policy or ReplanPolicy(horizon=c.horizon, makespan_weight=c.makespan_weight,
                                 completeness_target=c.completeness_target,
                                 completeness_weight=c.completeness_weight)
    return simulate_execution(m.building, m.camera, m.kin, m.waypoints, m.delays, disturbances, pol,
                              heading_deg=c.heading_deg, overlap=c.overlap, wall_margin=c.wall_margin,
                              min_separation=c.min_separation, horizon=h, evaluator=evaluator,
                              base_lanes=m.lanes, work_end_index=m.meta.get("work_end_index"))
