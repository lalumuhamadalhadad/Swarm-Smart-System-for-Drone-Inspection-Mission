"""Command line interface.

    python -m swarm_planner plan --building rectangle --drones 4 --optimize --out missions/rect4.json
    python -m swarm_planner size --building octagon --max-drones 8
    python -m swarm_planner check missions/rect4.json --fail 0@30     # fast what-if with re-planning

Fly a mission in PyBullet with ``python -m swarm_sim missions/rect4.json [--gui]``.
"""
from __future__ import annotations

import argparse
import json
import math

from . import Camera, KinematicModel, PlannerConfig, l_shape, octagon, plan_mission, rectangle, u_shape
from .formations import start_positions
from .mission_io import load_mission, save_mission
from .planner import optimize_mission, recommend_swarm_size


def _building(args):
    if args.building == "rectangle":
        b = rectangle(args.width, args.height)
    elif args.building == "octagon":
        b = octagon(args.radius)
    elif args.building == "lshape":
        b = l_shape()
    elif args.building == "ushape":
        b = u_shape()
    else:
        raise SystemExit("unknown building")
    if args.columns:
        pts = [tuple(map(float, c.split(","))) for c in args.columns]
        b = b.with_columns(pts, args.column_size)
    return b


def main(argv=None):
    ap = argparse.ArgumentParser(prog="swarm_planner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "size"):
        p = sub.add_parser(name)
        p.add_argument("--building", default="rectangle", choices=["rectangle", "octagon", "lshape", "ushape"])
        p.add_argument("--width", type=float, default=50.0)
        p.add_argument("--height", type=float, default=20.0)
        p.add_argument("--radius", type=float, default=16.75, help="octagon circumradius (m)")
        p.add_argument("--columns", nargs="*", default=[], help="internal columns as x,y")
        p.add_argument("--column-size", type=float, default=1.0)
        p.add_argument("--formation", default="corner")
        p.add_argument("--altitude", type=float, default=2.0)
        p.add_argument("--speed", type=float, default=1.0)
        p.add_argument("--horizon", type=float, default=100.0)
        p.add_argument("--footprint", default="yaw", choices=["yaw", "axis"])
    p = sub.choices["plan"]
    p.add_argument("--drones", type=int, default=2)
    p.add_argument("--optimize", action="store_true",
                   help="Bayesian optimisation of heading, overlap, lane splits, wall margin and cell layout")
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--heading", type=float, default=90.0)
    p.add_argument("--overlap", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="missions/mission.json")
    s = sub.choices["size"]
    s.add_argument("--max-drones", type=int, default=8)
    s.add_argument("--target", type=float, default=95.0)
    c = sub.add_parser("check", help="fly a mission with the kinematic model, with disturbances and re-planning")
    c.add_argument("mission")
    c.add_argument("--fail", action="append", default=[], metavar="K@T")
    c.add_argument("--slow", action="append", default=[], metavar="K@TxF")
    c.add_argument("--no-replan", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        return _check(args)

    b = _building(args)
    cam = Camera(altitude=args.altitude, footprint_mode=args.footprint)
    kin = KinematicModel(speed=args.speed)
    if args.cmd == "size":
        rec, rows = recommend_swarm_size(b, args.formation, args.max_drones, args.target, cam, kin,
                                         PlannerConfig(horizon=args.horizon))
        for r in rows:
            print(f"{r['n_drones']} drones: coverage@{args.horizon:g}s {r['coverage_pct']:5.1f}%  makespan {r['makespan_s']:6.1f}s")
        print(f"recommended swarm size: {rec}")
        return
    starts = start_positions(b, args.drones, args.formation)
    cfg = PlannerConfig(heading_deg=args.heading, overlap=args.overlap, horizon=args.horizon)
    if args.optimize:
        res = optimize_mission(b, starts, cam, kin, cfg, n_iter=args.iters, seed=args.seed)
        m = res.best
        print(f"BO: {len(res.history.y)} evaluations in {res.elapsed_s:.1f}s, best heading "
              f"{m.config.heading_deg:.1f} deg, overlap {m.config.overlap:.3f}")
    else:
        m = plan_mission(b, starts, cam, kin, cfg)
    path = save_mission(m, args.out)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) and not math.isinf(v) else v)
                      for k, v in m.metrics().items()}, indent=2))
    print(f"mission written to {path}")


def _check(args):
    from .execution import Disturbance, ReplanPolicy, simulate_execution
    d = load_mission(args.mission)
    b = d["building_obj"]
    pl = d.get("planner") or {}
    cam = Camera(**d["camera"]) if d.get("camera") else Camera(altitude=d.get("altitude_m", 2.0))
    kin = KinematicModel(speed=d.get("speed_mps", 1.0))
    wps = [[tuple(w[:2]) for w in dr["waypoints"]] for dr in d["drones"]]
    dl = [dr.get("start_delay_s", 0.0) for dr in d["drones"]]
    dist = [Disturbance.parse(f"fail:{s}") for s in args.fail] + [Disturbance.parse(f"slow:{s}") for s in args.slow]
    r = simulate_execution(b, cam, kin, wps, dl, dist, ReplanPolicy(enabled=not args.no_replan),
                           heading_deg=pl.get("heading_deg", 90.0), overlap=pl.get("overlap", 0.05),
                           wall_margin=pl.get("wall_margin", 1.5), horizon=400.0,
                           base_lanes=d.get("lane_objs") or None)
    c = r.coverage
    print(f"coverage@100s {c.coverage_at(100):.1f}%  final {c.curve[-1]:.1f}%  "
          f"time to 95% {c.time_to(95):.1f}s  re-plans {r.executor.n_replans}")
    for e in r.executor.log:
        print(f"[{e.t:6.1f}s] {e.kind}: {e.detail}")


if __name__ == "__main__":
    main()
