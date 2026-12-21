"""python -m swarm_sim mission.json [--gui] [--fail 0@30] [--slow 1@20x0.5] [--no-replan] [--out DIR]"""
from __future__ import annotations

import argparse
import json

from swarm_planner.execution import Disturbance
from .runner import run_mission


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m swarm_sim", description="Fly a mission file in PyBullet.")
    ap.add_argument("mission", help="mission JSON written by `python -m swarm_planner plan` or the dashboard")
    ap.add_argument("--gui", action="store_true", help="open the PyBullet window")
    ap.add_argument("--realtime", action="store_true", help="slow the GUI down to real time")
    ap.add_argument("--fail", action="append", default=[], metavar="K@T",
                    help="drone K loses power at T s (repeatable)")
    ap.add_argument("--slow", action="append", default=[], metavar="K@TxF",
                    help="drone K limited to F x speed from T s (repeatable), e.g. 1@20x0.5")
    ap.add_argument("--no-replan", action="store_true", help="disable in-flight re-planning")
    ap.add_argument("--horizon", type=float, default=100.0, help="mission window for the headline metric (s)")
    ap.add_argument("--duration", type=float, default=None, help="max simulated time (s)")
    ap.add_argument("--out", default=None, help="folder for summary.json, timeseries.csv, coverage.png")
    a = ap.parse_args(argv)
    dist = [Disturbance.parse(f"fail:{s}") for s in a.fail] + [Disturbance.parse(f"slow:{s}") for s in a.slow]
    s = run_mission(a.mission, gui=a.gui, disturbances=dist, replan=not a.no_replan, duration=a.duration,
                    out_dir=a.out, horizon=a.horizon, realtime=a.realtime)
    log = s.pop("executor_log", [])
    print(json.dumps(s, indent=2))
    for e in log:
        print(f"[{e['t']:6.1f}s] {e['kind']}: {e['detail']}")


if __name__ == "__main__":
    main()
