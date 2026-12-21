"""Closed-loop PyBullet execution of a mission file.

Replaces the thesis ``MainSim.py`` loop (potential field + exploration, waypoints
pasted by hand) with a much smaller pipeline:

  mission JSON -> MissionExecutor (same object the planner uses)
     -> smooth time-parametrised reference per drone (position + velocity)
     -> DSL PID controller of gym-pybullet-drones (CtrlAviary, CF2X)
     -> monitoring at 10 Hz: coverage map, progress, health -> re-planning

Disturbances (``fail:k@t``, ``slow:k@txf``) are injected to test the swarm's
reaction. Drones that crash on their own (z < 0.3 m after take-off) are treated
exactly like a failure, so the swarm also recovers from real physics accidents.

``conditions`` (:mod:`swarm_sim.realism`) adds aerodynamics (drag, ground effect,
downwash), wind with gusts, a noisy state estimate for the controller, battery
drain with return-to-launch, and a ray-cast body-fixed camera.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
try:
    import gym_pybullet_drones  # noqa: F401
except ImportError:  # vendored copy
    sys.path.insert(0, str(_REPO / "third_party" / "gym-pybullet-drones"))

from swarm_planner.camera import Camera
from swarm_planner.execution import Disturbance, MissionExecutor, ReplanPolicy
from swarm_planner.geometry import Building
from swarm_planner.kinematics import KinematicModel
from swarm_planner.mission_io import load_mission
from swarm_planner.execution import DronePlan

from .realism import PRESETS, Battery, Conditions, RayCastCamera, StateEstimator, Wind


def build_walls(client: int, building: Building, wall_height: float = 3.0, thickness: float = 0.15) -> List[int]:
    """Walls along the building outline and boxes for internal columns."""
    import pybullet as p
    ids = []

    def box_body(cx, cy, hx, hy, yaw, color):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, wall_height / 2], physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, wall_height / 2], rgbaColor=color,
                                  physicsClientId=client)
        return p.createMultiBody(0, col, vis, [cx, cy, wall_height / 2], p.getQuaternionFromEuler([0, 0, yaw]),
                                 physicsClientId=client)

    coords = list(building.outline.exterior.coords)
    sign = 1.0 if building.outline.exterior.is_ccw else -1.0
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        nx, ny = sign * math.sin(yaw), -sign * math.cos(yaw)  # outward normal
        cx, cy = (x0 + x1) / 2 + nx * thickness / 2, (y0 + y1) / 2 + ny * thickness / 2
        ids.append(box_body(cx, cy, L / 2 + thickness, thickness / 2, yaw, [0.75, 0.75, 0.78, 0.6]))
    for ob in building.obstacles:
        minx, miny, maxx, maxy = ob.bounds
        ids.append(box_body((minx + maxx) / 2, (miny + maxy) / 2, (maxx - minx) / 2, (maxy - miny) / 2, 0.0,
                            [0.45, 0.45, 0.5, 1.0]))
    return ids


class SmoothReference:
    """Moving-average smoothing of the piecewise-linear plan, so the PID sees an
    acceleration-limited reference (window ``w`` s => accel <= v / w) that still
    passes within a few cm of every lane end."""

    def __init__(self, window: float = 1.0, n: int = 9):
        self.offsets = np.linspace(-window / 2, window / 2, n)

    def __call__(self, plan, tau: float, rate: float):
        from swarm_planner.kinematics import sample_positions
        ts = np.clip(tau + self.offsets * rate, plan.times[0], plan.end)
        pts = sample_positions(plan.times, plan.knots, ts)
        pos = pts.mean(axis=0)
        h = 0.05
        a = sample_positions(plan.times, plan.knots, np.clip(tau + self.offsets * rate - h, plan.times[0], plan.end))
        b = sample_positions(plan.times, plan.knots, np.clip(tau + self.offsets * rate + h, plan.times[0], plan.end))
        vel = (b.mean(axis=0) - a.mean(axis=0)) / (2 * h) * rate
        return pos, vel


def run_mission(mission, gui: bool = False, disturbances: Sequence[Disturbance] = (), replan: bool = True,
                duration: Optional[float] = None, out_dir: Optional[str] = None, horizon: float = 100.0,
                ctrl_freq: int = 48, pyb_freq: int = 240, realtime: bool = False, quiet: bool = True,
                policy: Optional[ReplanPolicy] = None, conditions: Optional[Conditions] = None) -> Dict:
    """Fly ``mission`` (path or dict from ``load_mission``) in PyBullet and return a summary dict.

    ``conditions`` (see :mod:`swarm_sim.realism`) sets the physics, wind, sensor noise,
    battery and camera model; the default is the ``ideal`` preset."""
    import pybullet as p
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics

    cond = conditions or PRESETS["ideal"]
    rng = np.random.default_rng(cond.seed)
    d = load_mission(mission) if isinstance(mission, (str, os.PathLike)) else mission
    building: Building = d["building_obj"]
    alt = float(d.get("altitude_m", 2.0))
    cam_d = d.get("camera") or {}
    camera = Camera(**{**cam_d, "altitude": alt}) if cam_d else Camera(altitude=alt)
    pl = d.get("planner") or {}
    kin = KinematicModel(speed=float(d.get("speed_mps", 1.0)))
    wps = [[tuple(w[:2]) for w in dr["waypoints"]] for dr in d["drones"]]
    delays = [float(dr.get("start_delay_s", 0.0)) for dr in d["drones"]]
    n = len(wps)
    policy = policy or ReplanPolicy(enabled=replan, horizon=horizon)
    policy.enabled = replan
    ex = MissionExecutor(building, camera, kin, wps, delays, heading_deg=float(pl.get("heading_deg", _dominant_heading(wps))),
                         overlap=float(pl.get("overlap", 0.05)), wall_margin=float(pl.get("wall_margin", 1.5)),
                         min_separation=float(pl.get("min_separation", 1.0)), policy=policy,
                         resolution=0.1, base_lanes=d.get("lane_objs") or None,
                         work_end_index=[dr.get("work_end_index") for dr in d["drones"]])
    planned_end = max(pp.end for pp in ex.plans)
    duration = duration or max(horizon, planned_end * 1.6 + 20.0)

    class Aviary(CtrlAviary):
        """CtrlAviary whose rotor-drag model uses the air-relative velocity, so wind acts on the drones."""
        WIND = np.zeros(3)
        BODY_CDA = 0.0

        def _drag(self, rpm, k):
            R = np.array(p.getMatrixFromQuaternion(self.quat[k, :])).reshape(3, 3)
            v_rel = np.asarray(self.vel[k, :]) - self.WIND
            f = -self.DRAG_COEFF * np.sum(2 * np.pi * np.asarray(rpm) / 60) * (R.T @ v_rel)
            # quadratic airframe drag, 0.5 * rho * CdA * |v| v (world frame -> body frame)
            f = f - R.T @ (0.5 * 1.225 * self.BODY_CDA * np.linalg.norm(v_rel) * v_rel)
            p.applyExternalForce(self.DRONE_IDS[k], 4, forceObj=f.tolist(), posObj=[0, 0, 0], flags=p.LINK_FRAME,
                                 physicsClientId=self.CLIENT)

    init = np.array([[w[0][0], w[0][1], 0.05] for w in wps])
    old = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        physics = Physics.PYB if cond.physics == "ideal" else Physics.PYB_GND_DRAG_DW
        env = Aviary(drone_model=DroneModel.CF2X, num_drones=n, initial_xyzs=init,
                     initial_rpys=np.zeros((n, 3)), physics=physics, pyb_freq=pyb_freq,
                     ctrl_freq=ctrl_freq, gui=gui, record=False, obstacles=False, user_debug_gui=False)
        ctrls = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(n)]
    finally:
        if quiet:
            sys.stdout.close()
        sys.stdout = old
    env.BODY_CDA = 0.0 if cond.physics == "ideal" else cond.body_cda
    client = env.getPyBulletClient()
    build_walls(client, building)
    if gui:
        _draw_plans(client, ex, alt)
    wind = Wind(cond, rng)
    estimator = StateEstimator(cond, n, rng)
    battery = Battery(cond, n, env.KF, env.PROP_RADIUS, env.M) if cond.battery else None
    raycam = None
    if cond.camera == "raycast":
        from shapely.ops import unary_union
        blockers = unary_union([building.outline.exterior] + [o for o in building.obstacles])
        raycam = RayCastCamera(ex.ev, camera, client, env.DRONE_IDS, blockers)
    ref = SmoothReference()
    dt = 1.0 / ctrl_freq
    mon_every = max(1, int(round(ctrl_freq / 10)))
    action = np.zeros((n, 4))
    tau = [0.0] * n
    rate = [1.0] * n
    failed = [False] * n
    crashed = [False] * n
    rtl = [None] * n          # return-to-launch plan (DronePlan) once the battery is low
    landed = [False] * n
    yaw_cmd = [0.0] * n
    plan_ids = [id(pp) for pp in ex.plans]
    climbed = [False] * n
    pending = sorted(disturbances, key=lambda e: e.time)
    rows, curve = [], []
    min_sep = math.inf
    track_err = []
    obs, _ = env.reset()
    steps = int(duration * ctrl_freq)
    wall0 = time.time()
    done_at = None
    for i in range(steps):
        t = i * dt
        env.WIND = wind.step(dt)
        while pending and pending[0].time <= t + 1e-9:
            e = pending.pop(0)
            if e.kind == "fail":
                failed[e.drone] = True
            elif e.kind == "slow":
                rate[e.drone] = e.factor
        for k in range(n):
            st = obs[k]
            if failed[k] or crashed[k] or landed[k] or (battery is not None and battery.energy[k] <= 0):
                action[k] = 0.0
                continue
            if battery is not None and rtl[k] is None and climbed[k] and battery.charge(k) < cond.rtl_fraction:
                rtl[k] = _rtl_plan(ex, st[:2], ex.starts[k], t)
                tau[k] = t
            if rtl[k] is not None:
                plan, r_ = rtl[k], 1.0
                tau[k] = min(tau[k] + dt, plan.end + 3.0)
            else:
                if id(ex.plans[k]) != plan_ids[k]:
                    plan_ids[k] = id(ex.plans[k])
                    tau[k] = t
                plan, r_ = ex.plans[k], rate[k]
                lim = plan.end + 3.0 if plan.work_end is not None else max(plan.end, tau[k])
                tau[k] = min(tau[k] + r_ * dt, lim)
            xy, vxy = ref(plan, min(tau[k], plan.end), r_)
            if not climbed[k]:
                t0, t1 = plan.times[0], plan.times[min(1, len(plan.times) - 1)]
                frac = 0.0 if tau[k] < t0 else (1.0 if t1 <= t0 else min(1.0, (tau[k] - t0) / (t1 - t0)))
                z = 0.05 + (alt - 0.05) * (0.5 - 0.5 * math.cos(math.pi * frac))
                if frac >= 1.0:
                    climbed[k] = True
            elif (rtl[k] is not None or plan.work_end is not None) and tau[k] > plan.end:
                if rtl[k] is None and not ex.retired[k]:
                    ex.retire(k, t)       # work done and back home: no longer counted for re-planning
                z = max(0.05, alt * (1.0 - (tau[k] - plan.end) / 3.0))   # descend at the take-off spot
                if tau[k] >= plan.end + 3.0 - 1e-9 and st[2] < 0.15:
                    landed[k] = True
            else:
                z = alt
            if raycam is not None and math.hypot(vxy[0], vxy[1]) > 0.15:
                # body-fixed camera: yaw into the direction of travel (rate-limited)
                want = math.atan2(vxy[1], vxy[0])
                dy = (want - yaw_cmd[k] + math.pi) % (2 * math.pi) - math.pi
                yaw_cmd[k] += max(-2.0 * dt, min(2.0 * dt, dy))
            target = np.array([xy[0], xy[1], z])
            tvel = np.array([vxy[0], vxy[1], 0.0])
            est = estimator(k, st, dt)
            if climbed[k] and rtl[k] is None:
                track_err.append(float(np.linalg.norm(st[0:2] - target[0:2])))
            action[k], _, _ = ctrls[k].computeControlFromState(control_timestep=dt, state=est, target_pos=target,
                                                               target_rpy=np.array([0.0, 0.0, yaw_cmd[k]]),
                                                               target_vel=tvel)
        if battery is not None:
            for k in range(n):
                battery.step(k, action[k], dt, flying=not (landed[k] or failed[k] or crashed[k]) and (climbed[k] or tau[k] > ex.plans[k].times[0]))
        obs, _, _, _, _ = env.step(action)
        pos = obs[:, 0:3]
        for k in range(n):
            if (climbed[k] and not failed[k] and not crashed[k] and rtl[k] is None and not ex.retired[k]
                    and pos[k, 2] < 0.3):
                crashed[k] = True
        if i % mon_every == 0:
            healthy = [not (failed[k] or crashed[k] or rtl[k] is not None) for k in range(n)]
            imaging = [healthy[k] and climbed[k] and pos[k, 2] > 0.8 * alt for k in range(n)]
            if raycam is not None:
                for k in range(n):
                    if imaging[k]:
                        cells = raycam.visible_cells(pos[k], obs[k][3:7], env.DRONE_IDS[k])
                        if cells is not None:
                            ex.grid.stamp_cells(cells[0], cells[1], t)
                ex.observe(t, [pos[k, :2] for k in range(n)], tau, healthy, imaging=[False] * n)
            else:
                ex.observe(t, [pos[k, :2] for k in range(n)], tau, healthy, imaging=imaging)
            cov = ex.grid.percent()
            curve.append((t, cov))
            fl = [k for k in range(n) if imaging[k]]
            for a in range(len(fl)):
                for b in range(a + 1, len(fl)):
                    min_sep = min(min_sep, float(np.linalg.norm(pos[fl[a]] - pos[fl[b]])))
            if i % (mon_every * 5) == 0:
                rows.append([round(t, 2), round(cov, 3)] + [round(float(v), 3) for k in range(n) for v in pos[k]]
                            + [int(h) for h in healthy]
                            + ([round(battery.charge(k) * 100, 2) for k in range(n)] if battery is not None else []))
            alive = [k for k in range(n) if healthy[k]]
            all_done = all(tau[k] >= ex.plans[k].end - 1e-6 for k in alive)
            homing = any((rtl[k] is not None or ex.retired[k]) and not landed[k]
                         and not (failed[k] or crashed[k]) for k in range(n))
            if t > horizon and (all_done or not alive) and not homing and done_at is None:
                done_at = t
            if done_at is not None and t > done_at + 2.0:
                break
        if gui and realtime:
            time.sleep(max(0.0, dt - 0.0))
    env.close()
    ts = np.array([c[0] for c in curve])
    cs = np.array([c[1] for c in curve])

    def time_to(pct):
        idx = np.nonzero(cs >= pct)[0]
        return float(ts[idx[0]]) if len(idx) else None

    summary = {
        "method": d.get("method", "mission"),
        "building": building.name,
        "n_drones": n,
        "replanning": replan,
        "disturbances": [e.to_dict() for e in disturbances],
        f"coverage_at_{int(horizon)}s_pct": float(np.interp(horizon, ts, cs)) if len(ts) else 0.0,
        "final_coverage_pct": float(cs[-1]) if len(cs) else 0.0,
        "time_to_90pct_s": time_to(90.0),
        "time_to_95pct_s": time_to(95.0),
        "time_to_99pct_s": time_to(99.0),
        "sim_time_s": float(ts[-1]) if len(ts) else 0.0,
        "crashed_drones": [k for k in range(n) if crashed[k]],
        "failed_drones": [k for k in range(n) if failed[k]],
        "min_separation_m": None if min_sep == math.inf else min_sep,
        "returned_low_battery": [k for k in range(n) if rtl[k] is not None],
        "landed_drones": [k for k in range(n) if landed[k]],
        "tracking_error_mean_m": float(np.mean(track_err)) if track_err else None,
        "tracking_error_p95_m": float(np.percentile(track_err, 95)) if track_err else None,
        "energy_used_j": [round(float(e), 1) for e in battery.used] if battery is not None else None,
        "battery_left_pct": [round(float(battery.charge(k)) * 100, 1) for k in range(n)] if battery is not None else None,
        "coverage_per_wh": (float(cs[-1]) / (float(battery.used.sum()) / 3600.0)
                            if battery is not None and battery.used.sum() > 0 else None),
        "conditions": cond.to_dict(),
        "wall_clock_s": time.time() - wall0,
        **{f"executor_{k}": v for k, v in ex.summary().items()},
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        with open(out / "timeseries.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "coverage_pct"] + [f"d{k}_{a}" for k in range(n) for a in "xyz"]
                       + [f"d{k}_ok" for k in range(n)]
                       + ([f"d{k}_battery_pct" for k in range(n)] if rows and len(rows[0]) > 2 + 4 * n else []))
            w.writerows(rows)
        np.save(out / "coverage_first_seen.npy", ex.grid.first)
        _plot(out / "coverage.png", ex, rows, ts, cs, n, summary)
    return summary


def _rtl_plan(ex: MissionExecutor, here, home, t: float) -> DronePlan:
    """Collision-free path back to the take-off spot, timed from now."""
    a = ex._snap(np.asarray(here, float))
    path = [tuple(map(float, here))] + ex.transit.path(a, tuple(home))
    times, knots = ex.kin_air.timeline(path, 0.0)
    return DronePlan(path, times + t, knots)


def _dominant_heading(wps) -> float:
    """Direction (deg) of the longest legs, for missions without planner metadata."""
    acc = {}
    for w in wps:
        for a, b in zip(w[:-1], w[1:]):
            L = math.dist(a, b)
            if L < 1e-6:
                continue
            h = round(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0) % 180
            acc[h] = acc.get(h, 0.0) + L
    return float(max(acc, key=acc.get)) if acc else 0.0


def _draw_plans(client, ex: MissionExecutor, alt: float):
    import pybullet as p
    colors = [[0.9, 0.2, 0.2], [0.2, 0.5, 0.9], [0.2, 0.7, 0.3], [0.9, 0.6, 0.1], [0.6, 0.3, 0.8],
              [0.1, 0.7, 0.7], [0.5, 0.5, 0.5], [0.8, 0.3, 0.6]]
    for k, pl in enumerate(ex.plans):
        c = colors[k % len(colors)]
        for a, b in zip(pl.waypoints[:-1], pl.waypoints[1:]):
            p.addUserDebugLine([a[0], a[1], alt], [b[0], b[1], alt], c, 1.5, 0, physicsClientId=client)


def _plot(path, ex: MissionExecutor, rows, ts, cs, n, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    img = ex.grid.image()
    x0, y0, res = ex.ev.x0, ex.ev.y0, ex.ev.res
    a1.imshow(img, origin="lower", extent=[x0, x0 + ex.ev.nx * res, y0, y0 + ex.ev.ny * res], cmap="Greens",
              vmin=-0.3, vmax=1.3, interpolation="nearest")
    xs, ys = ex.building.outline.exterior.xy
    a1.plot(xs, ys, "k-", lw=1.5)
    arr = np.array([r[2:2 + 3 * n] for r in rows]) if rows else np.zeros((0, 3 * n))
    cmap = plt.get_cmap("tab10")
    for k in range(n):
        if len(arr):
            a1.plot(arr[:, 3 * k], arr[:, 3 * k + 1], "-", color=cmap(k % 10), lw=1, label=f"drone {k}")
    a1.set_aspect("equal")
    a1.set_title(f"{summary['method']}: final {summary['final_coverage_pct']:.1f} %")
    a1.legend(fontsize=7, loc="upper right")
    a2.plot(ts, cs, "C0-")
    for e in ex.log:
        if e.kind in ("lost", "replan"):
            a2.axvline(e.t, color="C3" if e.kind == "lost" else "C2", ls="--", lw=1)
    a2.axvline(100.0, color="grey", ls=":", lw=1)
    a2.set_xlabel("time (s)")
    a2.set_ylabel("coverage (%)")
    a2.set_ylim(0, 101)
    a2.grid(alpha=0.3)
    a2.set_title("coverage (red: drone lost, green: re-plan)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
