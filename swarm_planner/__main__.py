"""Command line interface.

    python -m swarm_planner plan --building rectangle --drones 4 --optimize --out missions/rect4.json
    python -m swarm_planner size --building octagon --max-drones 8
"""
from __future__ import annotations

import argparse
import json
import math

from . import Camera, KinematicModel, PlannerConfig, l_shape, octagon, plan_mission, rectangle
from .formations import start_positions
from .mission_io import legacy_waypoint_text, save_mission
from .planner import optimize_mission, recommend_swarm_size


def _building(args):
    if args.building == "rectangle":
        b = rectangle(args.width, args.height)
    elif args.building == "octagon":
        b = octagon(args.radius)
    elif args.building == "lshape":
        b = l_shape()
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
        p.add_argument("--building", default="rectangle", choices=["rectangle", "octagon", "lshape"])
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
    p.add_argument("--optimize", action="store_true", help="Bayesian optimisation of heading/overlap")
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--heading", type=float, default=90.0)
    p.add_argument("--overlap", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="missions/mission.json")
    p.add_argument("--legacy-txt", action="store_true", help="also write MainSim copy-paste text")
    s = sub.choices["size"]
    s.add_argument("--max-drones", type=int, default=8)
    s.add_argument("--target", type=float, default=95.0)
    args = ap.parse_args(argv)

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
    if args.legacy_txt:
        txt = path.with_suffix(".txt")
        txt.write_text(legacy_waypoint_text(m))
        print(f"MainSim copy-paste text written to {txt}")


if __name__ == "__main__":
    main()
