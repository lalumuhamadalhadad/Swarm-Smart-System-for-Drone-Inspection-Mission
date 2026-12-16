"""End-to-end PyBullet comparison: fly every mission file through MainSim.py
(headless, PID + potential-field control, post-waypoint exploration, battery
model) for the thesis 100 s window and collect coverage / battery results.

    python benchmarks/run_benchmark.py            # writes results/benchmark/missions/*.json
    python benchmarks/run_pybullet.py --jobs 4    # writes results/pybullet/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
COLORS = {"manual_baseline": "#9e9e9e", "thesis_optimizer": "#e07b39", "swarm_planner": "#2a6fdb"}


def run_one(mission: Path, out_root: Path, duration: int, footprint: str):
    case, method = mission.stem.split("__")
    out = out_root / "runs" / case / method
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "MainSim.py"), "--gui", "False", "--plot", "False",
           "--duration_sec", str(duration), "--mission", str(mission), "--output_folder", str(out),
           "--coverage_footprint", footprint]
    env = {**os.environ, "MPLBACKEND": "Agg"}
    with open(out / "log.txt", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(out)).returncode
    summ = out / "summary.json"
    if rc != 0 or not summ.exists():
        return {"case": case, "method": method, "error": f"exit {rc}, see {out/'log.txt'}"}
    s = json.loads(summ.read_text())
    s.update({"case": case, "method": method, "crashes": count_crashes(out)})
    return s


def count_crashes(out: Path) -> int:
    """Drones that fell below 0.5 m after take-off (flip / collision)."""
    try:
        import pandas as pd
        f = next(out.glob("*.xlsx"))
        d = pd.read_excel(f, sheet_name="Time_Series_Data")
        n = 0
        for c in [c for c in d.columns if c.endswith("_Position")]:
            z = d[c].astype(str).str.split(",").str[2].astype(float)
            n += int(((z < 0.5) & (d["Simulation_Time_s"] > 8)).any())
        return n
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", default=str(REPO / "results/benchmark/missions"))
    ap.add_argument("--out", default=str(REPO / "results/pybullet"))
    ap.add_argument("--duration", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--footprint", default="yaw", choices=["yaw", "axis"])
    ap.add_argument("--filter", default="", help="only missions whose name contains this text")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    missions = sorted(p for p in Path(args.missions).glob("*__*.json")
                      if "bo_history" not in p.name and args.filter in p.name)
    print(f"{len(missions)} missions, {args.jobs} parallel jobs, {args.duration} s each")
    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(lambda m: run_one(m, out, args.duration, args.footprint), missions))
    rows = []
    for r in results:
        if "error" in r:
            print("FAILED", r["case"], r["method"], r["error"])
            continue
        n = r["num_drones"]
        used = [100 - b for b in r["battery_remaining_pct"]]
        rows.append({"case": r["case"], "method": r["method"], "coverage_pct": r["final_coverage_pct"],
                     "mean_battery_used_pct": float(np.mean(used)),
                     "mission_efficiency": r["final_coverage_pct"] / max(float(np.mean(used)), 1e-9),
                     "distance_m": float(np.sum(r["distance_m"])),
                     "waypoints_skipped": int(np.sum(r["waypoints_skipped"])),
                     "crashed_drones": r["crashes"]})
    with open(out / "pybullet_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| case | method | coverage @%ds (%%) | battery used per drone (%%) | efficiency (cov/battery) | distance (m) | waypoints skipped | crashed drones |" % args.duration,
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['method']} | {r['coverage_pct']:.1f} | {r['mean_battery_used_pct']:.2f} | "
                     f"{r['mission_efficiency']:.1f} | {r['distance_m']:.0f} | {r['waypoints_skipped']} | {r['crashed_drones']} |")
    (out / "pybullet_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    # coverage-vs-time figure per case
    cases = sorted({r["case"] for r in results if "error" not in r})
    ncol = 3
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.4 * nrow), squeeze=False)
    for ax, case in zip(axes.ravel(), cases):
        for r in results:
            if r.get("case") == case and "error" not in r:
                ser = r["coverage_series"]
                ax.plot(ser["t"], ser["coverage_pct"], label=r["method"], color=COLORS.get(r["method"]))
        ax.set_title(case, fontsize=9)
        ax.set_ylim(0, 101)
        ax.grid(alpha=0.3)
        ax.set_xlabel("sim time (s)")
        ax.set_ylabel("coverage (%)")
    for ax in axes.ravel()[len(cases):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pybullet_coverage.png", dpi=110)


if __name__ == "__main__":
    main()
