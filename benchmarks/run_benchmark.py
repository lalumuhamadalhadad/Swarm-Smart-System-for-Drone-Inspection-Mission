"""Benchmark: new swarm_planner vs the thesis optimizer vs the manual baseline.

All methods are scored by the same kinematic + raster coverage evaluator
(simulation-consistent camera footprint, 1 m/s, turn losses, 100 s window).

    python benchmarks/run_benchmark.py              # full study (~5-10 min)
    python benchmarks/run_benchmark.py --quick      # 2-drone cases only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarm_planner import Camera, KinematicModel, CoverageEvaluator, PlannerConfig, octagon, rectangle
from swarm_planner.baselines.manual_lawnmower import manual_lawnmower
from swarm_planner.baselines.thesis_optimizer import run_thesis_optimizer
from swarm_planner.formations import start_positions
from swarm_planner.kinematics import path_length
from swarm_planner.mission_io import paths_to_mission_dict, save_mission
from swarm_planner.planner import optimize_mission

HORIZON = 100.0
LONG = 600.0


def summarize(name, ev, kin, paths, delays=None, extra=None, work_end=None):
    res = ev.evaluate(paths, kin, LONG, delays)
    # distances count the inspection flight only (up to the last lane), so the
    # return-to-home legs of the new planner don't skew the comparison
    work = [p[:j + 1] for p, j in zip(paths, work_end)] if work_end else paths
    row = {
        "method": name,
        "coverage_100s_pct": res.coverage_at(HORIZON),
        "coverage_final_pct": float(res.curve[-1]),
        "time_to_90pct_s": res.time_to(90.0),
        "time_to_95pct_s": res.time_to(95.0),
        "total_distance_m": sum(path_length(p) for p in work),
        "max_drone_distance_m": max(path_length(p) for p in work),
        "waypoints": sum(len(p) for p in paths),
        "redundant_pct": res.redundant_pct,
        "min_separation_m": res.min_separation,
    }
    row.update(extra or {})
    return row, res


def plot_case(case, building, ev, results, paths_by_method, outdir):
    fig, axes = plt.subplots(1, len(paths_by_method) + 1, figsize=(5 * (len(paths_by_method) + 1), 4.2))
    ax = axes[0]
    colors = {"manual_baseline": "#9e9e9e", "thesis_optimizer": "#e07b39", "swarm_planner": "#2a6fdb"}
    for name, res in results.items():
        ax.plot(res.times, res.curve, label=name, color=colors.get(name))
    ax.axvline(HORIZON, color="k", lw=0.8, ls="--")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 101)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("coverage (%)")
    ax.set_title(case)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    cmap = plt.get_cmap("tab10")
    for ax, (name, paths) in zip(axes[1:], paths_by_method.items()):
        img = ev.coverage_map(results[name], HORIZON)
        minx, miny, maxx, maxy = building.bounds
        ax.imshow(img, origin="lower", extent=(minx, maxx, miny, maxy), cmap="Greens", vmin=-0.3, vmax=1.6, alpha=0.8)
        x, y = building.outline.exterior.xy
        ax.plot(x, y, "k", lw=1.2)
        for k, p in enumerate(paths):
            a = np.array(p)
            ax.plot(a[:, 0], a[:, 1], "-", color=cmap(k), lw=1)
            ax.plot(a[0, 0], a[0, 1], "o", color=cmap(k), ms=5)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\ncoverage@100s {results[name].coverage_at(HORIZON):.1f}%", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(outdir / f"{case}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/benchmark")
    ap.add_argument("--bo-iters", type=int, default=25)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "missions").mkdir(parents=True, exist_ok=True)

    cam, kin = Camera(), KinematicModel()
    # Octagon: the simulator configs use a 33.5 m building size, which the
    # thesis optimizer interprets as circumradius 16.75 m.
    buildings = {"rectangle": rectangle(50, 20), "octagon": octagon(16.75)}
    cases = []
    for bname in buildings:
        for n in ([2] if args.quick else [2, 4, 5]):
            cases.append((bname, n, "corner"))
    if not args.quick:
        cases += [("rectangle", 4, "center"), ("rectangle", 4, "single_point"), ("octagon", 4, "center"),
                  ("octagon", 4, "perimeter")]

    rows = []
    for bname, n, form in cases:
        b = buildings[bname]
        case = f"{bname}_{n}drones_{form}"
        print(f"== {case}", flush=True)
        ev = CoverageEvaluator(b, cam, 0.1)
        starts = start_positions(b, n, form)
        results, paths = {}, {}

        man = manual_lawnmower(b, starts, cam)
        r, res = summarize("manual_baseline", ev, kin, man)
        rows.append({"case": case, "building": bname, "n_drones": n, "formation": form, **r})
        results["manual_baseline"], paths["manual_baseline"] = res, man
        json.dump(paths_to_mission_dict(b, man, "manual_baseline"),
                  open(out / "missions" / f"{case}__manual_baseline.json", "w"), indent=1)

        shape, w, h = b.legacy_shape
        t0 = time.time()
        th = run_thesis_optimizer(shape, w, h, n, form)
        r, res = summarize("thesis_optimizer", ev, kin, th["waypoints"],
                           extra={"opt_time_s": time.time() - t0,
                                  "params": f"grid {th['best']['grid_x']}x{th['best']['grid_y']}"})
        rows.append({"case": case, "building": bname, "n_drones": n, "formation": form, **r})
        results["thesis_optimizer"], paths["thesis_optimizer"] = res, th["waypoints"]
        json.dump(paths_to_mission_dict(b, th["waypoints"], "thesis_optimizer"),
                  open(out / "missions" / f"{case}__thesis_optimizer.json", "w"), indent=1)

        t0 = time.time()
        opt = optimize_mission(b, starts, cam, kin, PlannerConfig(horizon=HORIZON), n_iter=args.bo_iters, seed=0)
        m = opt.best
        r, res = summarize("swarm_planner", ev, kin, m.waypoints, m.delays, work_end=m.meta.get("work_end_index"),
                           extra={"opt_time_s": time.time() - t0,
                                  "params": f"heading {m.config.heading_deg:.1f} deg, overlap {m.config.overlap:.3f}, splits {m.config.lane_splits}, wall margin {m.config.wall_margin:.2f} m",
                                  "makespan_s": m.makespan})
        rows.append({"case": case, "building": bname, "n_drones": n, "formation": form, **r})
        results["swarm_planner"], paths["swarm_planner"] = res, m.waypoints
        save_mission(m, out / "missions" / f"{case}__swarm_planner.json")
        json.dump({"X": opt.history.X, "y": opt.history.y, "phase": opt.history.phase, "info": opt.history.info},
                  open(out / "missions" / f"{case}__bo_history.json", "w"), indent=1)
        plot_case(case, b, ev, results, paths, out / "figures")
        for rr in rows[-3:]:
            print(f"   {rr['method']:17s} cov@100s {rr['coverage_100s_pct']:5.1f}%  t95 {rr['time_to_95pct_s']:6.1f}s  "
                  f"dist {rr['total_distance_m']:6.1f}m  {rr.get('params','')}", flush=True)

    import csv
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "benchmark.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    def fmt(v, d=1):
        return "never" if isinstance(v, float) and math.isinf(v) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))

    lines = ["| case | method | coverage @100 s (%) | final coverage (%) | time to 95 % (s) | total distance (m) | redundant (%) | parameters |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['method']} | {fmt(r['coverage_100s_pct'])} | {fmt(r['coverage_final_pct'])} | "
                     f"{fmt(r['time_to_95pct_s'])} | {fmt(r['total_distance_m'], 0)} | {fmt(r['redundant_pct'])} | {r.get('params','')} |")
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
