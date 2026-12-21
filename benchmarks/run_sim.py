"""PyBullet benchmark: fly every mission of the planning benchmark with swarm_sim.

1. Nominal: each method's plan as-is (re-planning off), plus the new planner
   with re-planning on. Also records the planner's own prediction, to check the
   plan-to-simulation gap.
2. Resilience: drone 0 loses power at 30 s; drone 1 drops to half speed at
   20 s. Thesis optimizer and new planner, each with re-planning off and on.

    python benchmarks/run_benchmark.py      # writes results/benchmark/missions
    python benchmarks/run_sim.py --jobs 4   # ~5 min on 4 cores
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_planner.execution import Disturbance  # noqa: E402

HORIZON = 100.0
SCENARIOS = {
    "nominal": [],
    "loss@30s": [Disturbance("fail", 0, 30.0)],
    "slow@20s": [Disturbance("slow", 1, 20.0, 0.5)],
}


def _run(job):
    import warnings
    warnings.filterwarnings("ignore")
    from swarm_sim import run_mission
    case, method, scen, replan, path, out = job
    s = run_mission(path, disturbances=SCENARIOS[scen], replan=replan, out_dir=out, horizon=HORIZON)
    pred = json.loads(Path(path).read_text()).get("metrics", {}).get(f"coverage_at_{int(HORIZON)}s_pct")
    return {"case": case, "method": method, "scenario": scen, "replanning": replan,
            "coverage_100s_pct": s[f"coverage_at_{int(HORIZON)}s_pct"], "final_coverage_pct": s["final_coverage_pct"],
            "time_to_95pct_s": s["time_to_95pct_s"], "time_to_99pct_s": s["time_to_99pct_s"],
            "replans": s["executor_replans"], "crashed": len(s["crashed_drones"]),
            "min_separation_m": s["min_separation_m"], "predicted_100s_pct": pred if scen == "nominal" else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", default="results/benchmark/missions")
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--keep-runs", action="store_true", help="write per-run folders to <out>/runs")
    a = ap.parse_args()
    md = Path(a.missions)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted({p.name.split("__")[0] for p in md.glob("*__swarm_planner.json")})
    jobs = []
    for case in cases:
        for method in ("manual_baseline", "thesis_optimizer", "swarm_planner"):
            path = md / f"{case}__{method}.json"
            if not path.exists():
                continue
            replans = [False] if method == "manual_baseline" else [False, True]
            for rp in replans:
                jobs.append((case, method, "nominal", rp, str(path), None))
            n = len(json.loads(path.read_text())["drones"])
            if method == "manual_baseline":
                continue
            for scen in ("loss@30s", "slow@20s"):
                if scen == "slow@20s" and n < 2:
                    continue
                for rp in (False, True):
                    o = str(out / "runs" / f"{case}__{method}__{scen}__{'replan' if rp else 'static'}") if a.keep_runs else None
                    jobs.append((case, method, scen, rp, str(path), o))
    print(f"{len(jobs)} runs", flush=True)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_run, jobs):
            rows.append(r)
            print(f"{r['case']:32s} {r['method']:17s} {r['scenario']:9s} replan={r['replanning']!s:5s} "
                  f"cov@100 {r['coverage_100s_pct']:5.1f}  final {r['final_coverage_pct']:5.1f}", flush=True)
    with open(out / "sim_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "sim_results.md").write_text(report(rows))
    plot(rows, out)
    print(report(rows))


def _f(v, d=1):
    return "never" if v is None or (isinstance(v, float) and math.isinf(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def report(rows) -> str:
    L = ["## Nominal flights (PyBullet, CF2X, DSL PID, 1 m/s)", "",
         "| case | manual | thesis | thesis + re-planning | new planner | new + re-planning | new planner predicted | crashes (m/t/n) |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    by = {}
    for r in rows:
        by[(r["case"], r["method"], r["scenario"], r["replanning"])] = r
    cases = sorted({r["case"] for r in rows})
    means = {k: [] for k in ("m", "t", "n", "nr")}
    for c in cases:
        m = by.get((c, "manual_baseline", "nominal", False))
        t = by.get((c, "thesis_optimizer", "nominal", False))
        tr = by.get((c, "thesis_optimizer", "nominal", True))
        n = by.get((c, "swarm_planner", "nominal", False))
        nr = by.get((c, "swarm_planner", "nominal", True))
        for k, r in zip(("m", "t", "tr", "n", "nr"), (m, t, tr, n, nr)):
            if r:
                means.setdefault(k, []).append(r["coverage_100s_pct"])
        cv = lambda r: _f(r and r["coverage_100s_pct"])
        L.append(f"| {c} | {cv(m)} | {cv(t)} | {cv(tr)} | **{cv(n)}** | {cv(nr)} | "
                 f"{_f(n and n['predicted_100s_pct'])} | {m and m['crashed']}/{t and t['crashed']}/{n and n['crashed']} |")
    avg = lambda v: sum(v) / len(v) if v else float("nan")
    L.append(f"| **mean** | {avg(means['m']):.1f} | {avg(means['t']):.1f} | {avg(means.get('tr', [])):.1f} | "
             f"**{avg(means['n']):.1f}** | {avg(means['nr']):.1f} | | |")
    L += ["", "Coverage (%) at 100 s. Re-planning only changes the plan when a drone goes idle while others still "
          "have work, or when the plan ends with gaps.", ""]
    for scen, title in (("loss@30s", "Drone 0 loses power at 30 s"), ("slow@20s", "Drone 1 slowed to 50 % at 20 s")):
        L += [f"## {title}", "",
              "| case | method | cov@100 s static | cov@100 s re-plan | final static | final re-plan | time to 95 % static | time to 95 % re-plan |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for c in cases:
            for meth in ("thesis_optimizer", "swarm_planner"):
                s = by.get((c, meth, scen, False))
                r = by.get((c, meth, scen, True))
                if not s or not r:
                    continue
                L.append(f"| {c} | {meth} | {_f(s['coverage_100s_pct'])} | {_f(r['coverage_100s_pct'])} | "
                         f"{_f(s['final_coverage_pct'])} | {_f(r['final_coverage_pct'])} | {_f(s['time_to_95pct_s'])} | "
                         f"{_f(r['time_to_95pct_s'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def plot(rows, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    cases = sorted({r["case"] for r in rows})
    by = {(r["case"], r["method"], r["scenario"], r["replanning"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(cases))
    ax = axes[0]
    series = [("manual_baseline", False, "manual", "#9e9e9e"), ("thesis_optimizer", False, "thesis", "#e07b39"),
              ("swarm_planner", False, "new", "#2a6fdb"), ("swarm_planner", True, "new + re-plan", "#123a80")]
    w = 0.2
    for i, (meth, rp, lab, col) in enumerate(series):
        v = [by.get((c, meth, "nominal", rp), {}).get("coverage_100s_pct", np.nan) for c in cases]
        ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=col)
    ax.set_xticks(x, [c.replace("_corner", "").replace("drones", "d").replace("_", " ") for c in cases], rotation=45,
                  ha="right", fontsize=8)
    ax.set_ylabel("coverage at 100 s (%)")
    ax.set_title("Nominal (PyBullet)")
    ax.set_ylim(0, 125)
    ax.legend(fontsize=8, ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    for ax, scen, title in ((axes[1], "loss@30s", "Drone lost at 30 s: final coverage"),
                            (axes[2], "slow@20s", "Drone at half speed from 20 s: time to 95 %")):
        key = "final_coverage_pct" if scen == "loss@30s" else "time_to_95pct_s"
        for i, (meth, rp, lab, col) in enumerate([("thesis_optimizer", False, "thesis", "#f0b48a"),
                                                  ("thesis_optimizer", True, "thesis + re-plan", "#e07b39"),
                                                  ("swarm_planner", False, "new", "#8fb3ee"),
                                                  ("swarm_planner", True, "new + re-plan", "#2a6fdb")]):
            v = [by.get((c, meth, scen, rp), {}).get(key) for c in cases]
            v = [np.nan if a is None else a for a in v]
            ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=col)
        ax.set_xticks(x, [c.replace("_corner", "").replace("drones", "d").replace("_", " ") for c in cases],
                      rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("final coverage (%)" if scen == "loss@30s" else "time to 95 % (s, missing = never)")
        ax.set_ylim(0, 125 if scen == "loss@30s" else 420)
        ax.legend(fontsize=8, ncol=2, loc="upper center")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "sim_results.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
