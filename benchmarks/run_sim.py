"""PyBullet benchmark: fly every mission of the planning benchmark with swarm_sim,
under realistic conditions and over many random seeds.

Each run is reproducible from (mission, conditions preset, scenario, seed). The
seed drives wind gusts, positioning/IMU noise and the gust direction, so the
spread over seeds shows how robust a plan is, not only how good it is on average.

1. Reference: every method once under ``ideal`` conditions (no drag, no wind, no
   noise, ideal camera footprint) - the simulator as it was in round 2.
2. Nominal: every method under ``indoor`` conditions (drag, ground effect,
   downwash, light draughts, 5 cm positioning noise, IMU noise, battery drain,
   ray-cast camera), ``--seeds`` seeds each; thesis and new planner also under
   ``windy`` (2 m/s wind, 0.8 m/s gusts).
3. Faults under ``indoor``, ``--fault-seeds`` seeds each, re-planning off and on:
   drone 0 loses power at 30 s; drone 1 drops to half speed at 20 s; drone 0
   takes off with a 35 % battery and must return to launch.

    python benchmarks/run_benchmark.py              # writes results/benchmark/missions
    python benchmarks/run_sim.py --jobs 4           # ~1.5 h on 4 cores
    python benchmarks/run_sim.py --seeds 2 --fault-seeds 1   # quick look, ~20 min
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_planner.execution import Disturbance  # noqa: E402

HORIZON = 100.0
# name -> (disturbances, condition overrides)
SCENARIOS = {
    "nominal": ([], {}),
    "loss@30s": ([Disturbance("fail", 0, 30.0)], {}),
    "slow@20s": ([Disturbance("slow", 1, 20.0, 0.5)], {}),
    "low battery": ([], {"initial_charge": {0: 0.35}}),
}
METHODS = ("manual_baseline", "thesis_optimizer", "swarm_planner")
LABEL = {"manual_baseline": "manual", "thesis_optimizer": "thesis", "swarm_planner": "new planner"}


def _run(job):
    import warnings
    warnings.filterwarnings("ignore")
    from swarm_sim import run_mission
    from swarm_sim.realism import conditions
    case, method, preset, scen, replan, seed, path = job
    dist, over = SCENARIOS[scen]
    s = run_mission(path, disturbances=dist, replan=replan, horizon=HORIZON,
                    conditions=conditions(preset, seed=seed, **over))
    pred = json.loads(Path(path).read_text()).get("metrics", {}).get(f"coverage_at_{int(HORIZON)}s_pct")
    return {"case": case, "method": method, "conditions": preset, "scenario": scen, "replanning": replan,
            "seed": seed, "coverage_100s_pct": s[f"coverage_at_{int(HORIZON)}s_pct"],
            "final_coverage_pct": s["final_coverage_pct"], "time_to_95pct_s": s["time_to_95pct_s"],
            "time_to_99pct_s": s["time_to_99pct_s"], "sim_time_s": s["sim_time_s"],
            "replans": s["executor_replans"], "crashed": len(s["crashed_drones"]),
            "returned_low_battery": len(s["returned_low_battery"]), "landed": len(s["landed_drones"]),
            "min_separation_m": s["min_separation_m"], "tracking_error_mean_m": s["tracking_error_mean_m"],
            "tracking_error_p95_m": s["tracking_error_p95_m"],
            "energy_j": None if s["energy_used_j"] is None else float(sum(s["energy_used_j"])),
            "coverage_per_wh": s["coverage_per_wh"],
            "predicted_100s_pct": pred if scen == "nominal" else None}


def jobs_for(md: Path, seeds: int, fault_seeds: int, cases=None):
    cases = cases or sorted({p.name.split("__")[0] for p in md.glob("*__swarm_planner.json")})
    # the octagon perimeter formation gives the same plans as the corner one
    cases = [c for c in cases if c != "octagon_4drones_perimeter"]
    jobs = []
    for case in cases:
        for method in METHODS:
            path = md / f"{case}__{method}.json"
            if not path.exists():
                continue
            replans = [False] if method == "manual_baseline" else [False, True]
            for rp in replans:
                jobs.append((case, method, "ideal", "nominal", rp, 0, str(path)))
                for sd in range(seeds):
                    jobs.append((case, method, "indoor", "nominal", rp, sd, str(path)))
            if method == "manual_baseline":
                continue
            for sd in range(seeds):
                jobs.append((case, method, "windy", "nominal", True, sd, str(path)))
            n = len(json.loads(path.read_text())["drones"])
            for scen in ("loss@30s", "slow@20s", "low battery"):
                if scen == "slow@20s" and n < 2:
                    continue
                for rp in (False, True):
                    for sd in range(fault_seeds):
                        jobs.append((case, method, "indoor", scen, rp, sd, str(path)))
    # longest first (2-drone and fault runs), so the pool finishes evenly
    jobs.sort(key=lambda j: (j[0].split("_")[1] != "2drones", j[3] == "nominal"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", default="results/benchmark/missions")
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=5, help="random seeds per nominal configuration")
    ap.add_argument("--fault-seeds", type=int, default=3, help="random seeds per fault scenario")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--restart", action="store_true", help="ignore finished runs in <out>/sim_runs.jsonl")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(Path(a.missions), a.seeds, a.fault_seeds, a.cases)
    # finished runs are appended to a checkpoint, so an interrupted benchmark resumes
    ckpt = out / "sim_runs.jsonl"
    key = lambda r: (r["case"], r["method"], r["conditions"], r["scenario"], r["replanning"], r["seed"])
    done = {}
    if ckpt.exists() and not a.restart:
        for line in ckpt.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[key(r)] = r
    elif ckpt.exists():
        ckpt.unlink()
    todo = [j for j in jobs if key(dict(zip(("case", "method", "conditions", "scenario", "replanning", "seed"),
                                            j[:6]))) not in done]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done", flush=True)
    rows = [done[k] for k in done]
    with ProcessPoolExecutor(a.jobs) as ex, open(ckpt, "a") as fck:
        for i, r in enumerate(ex.map(_run, todo)):
            rows.append(r)
            fck.write(json.dumps(r) + "\n")
            fck.flush()
            print(f"[{i + 1}/{len(todo)}] {r['case']:32s} {r['method']:17s} {r['conditions']:6s} {r['scenario']:11s} "
                  f"replan={r['replanning']!s:5s} seed {r['seed']}  cov@100 {r['coverage_100s_pct']:5.1f}  "
                  f"final {r['final_coverage_pct']:5.1f}  crashed {r['crashed']}", flush=True)
    with open(out / "sim_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "sim_results.md").write_text(report(rows))
    plot(rows, out)
    print(report(rows))


# ---- statistics --------------------------------------------------------------------
def _vals(rows, key):
    v = [r[key] for r in rows]
    return np.array([np.inf if x is None else float(x) for x in v], float)


def stats(rows, key):
    """mean, std, p10 (worst 10 %) and p90 over runs; times use inf for 'never'."""
    v = _vals(rows, key)
    if not len(v):
        return None
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "n": len(v), "never": int(np.isinf(v).sum())}


def _ms(s, d=1):
    if s is None:
        return "-"
    if math.isinf(s["mean"]):
        return f"never in {s['never']}/{s['n']}"
    return f"{s['mean']:.{d}f} ± {s['std']:.{d}f}"


def _med_time(rows, key):
    v = _vals(rows, key)
    if not len(v):
        return "-"
    med = float(np.median(v))
    reached = int(np.isfinite(v).sum())
    return f"{'never' if math.isinf(med) else f'{med:.0f} s'} ({reached}/{len(v)})"


def report(rows) -> str:
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    cases = sorted({r["case"] for r in rows})
    seeds = max(r["seed"] for r in rows if r["conditions"] == "indoor" and r["scenario"] == "nominal") + 1
    L = ["# PyBullet benchmark under realistic conditions", "",
         "CF2X, DSL PID, 1 m/s, 2 m altitude. `ideal` = round-2 simulator (no drag, no wind, no noise, "
         "ideal footprint). `indoor` = drag + ground effect + downwash, 0.5 m/s draughts with 0.3 m/s gusts, "
         "5 cm positioning noise with drifting bias, IMU noise, battery drain, ray-cast camera. `windy` = indoor "
         "with 2 m/s wind and 0.8 m/s gusts. Values are mean ± standard deviation over seeds; *worst 10 %* is the "
         "10th percentile over all runs of all cases. Every drone flies home and lands after its last lane.", "",
         f"## Nominal flights: coverage at 100 s (%), {seeds} seeds per cell under indoor conditions", "",
         "| case | manual | thesis | thesis + re-plan | new planner | new + re-plan | new planner predicted | new, ideal sim |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    cols = [("manual_baseline", False), ("thesis_optimizer", False), ("thesis_optimizer", True),
            ("swarm_planner", False), ("swarm_planner", True)]
    for c in cases:
        cells = [_ms(stats(sel(case=c, method=m, conditions="indoor", scenario="nominal", replanning=rp),
                           "coverage_100s_pct")) for m, rp in cols]
        ideal = sel(case=c, method="swarm_planner", conditions="ideal", scenario="nominal", replanning=False)
        pred = ideal[0]["predicted_100s_pct"] if ideal else None
        L.append(f"| {c} | " + " | ".join(cells[:3]) + f" | **{cells[3]}** | {cells[4]} | "
                 f"{'-' if pred is None else f'{pred:.1f}'} | {ideal[0]['coverage_100s_pct']:.1f} |" if ideal else "")
    L.append("| **all cases, mean** | " + " | ".join(
        f"{np.mean(_vals(sel(method=m, conditions='indoor', scenario='nominal', replanning=rp), 'coverage_100s_pct')):.1f}"
        for m, rp in cols) + " | | |")
    L.append("| **all cases, worst 10 %** | " + " | ".join(
        f"{np.percentile(_vals(sel(method=m, conditions='indoor', scenario='nominal', replanning=rp), 'coverage_100s_pct'), 10):.1f}"
        for m, rp in cols) + " | | |")
    L += ["", "## Conditions compared (all cases pooled)", "",
          "| method | conditions | cov@100 s | worst 10 % | final | time to 95 % (median, reached) | crashes | "
          "min separation (m, p10) | tracking error mean / p95 (m) | energy per mission (kJ) | coverage per Wh |",
          "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|"]
    for m, rp in cols:
        for cond in ("ideal", "indoor", "windy"):
            rs = sel(method=m, conditions=cond, scenario="nominal", replanning=rp)
            if not rs:
                continue
            cv = stats(rs, "coverage_100s_pct")
            ms = [r["min_separation_m"] for r in rs if r["min_separation_m"] is not None]
            te = [r["tracking_error_mean_m"] for r in rs if r["tracking_error_mean_m"] is not None]
            tp = [r["tracking_error_p95_m"] for r in rs if r["tracking_error_p95_m"] is not None]
            en = [r["energy_j"] for r in rs if r["energy_j"] is not None]
            cw = [r["coverage_per_wh"] for r in rs if r["coverage_per_wh"] is not None]
            L.append(f"| {LABEL[m]}{' + re-plan' if rp else ''} | {cond} | {cv['mean']:.1f} | {cv['p10']:.1f} | "
                     f"{np.mean(_vals(rs, 'final_coverage_pct')):.1f} | {_med_time(rs, 'time_to_95pct_s')} | "
                     f"{sum(r['crashed'] for r in rs)} / {len(rs)} runs | "
                     + (f"{np.percentile(ms, 10):.2f} | " if ms else "- | "))
            L[-1] += (f"{np.mean(te):.3f} / {np.mean(tp):.3f} | " if te else "- | ") + \
                     (f"{np.mean(en) / 1000:.2f} | " if en else "- | ") + (f"{np.mean(cw):.0f} |" if cw else "- |")
    L += ["", "Coverage per Wh is final coverage divided by the energy all drones drew (battery model calibrated "
          "to a 7.9 W hover, 3330 J pack).", ""]
    titles = {"loss@30s": "Drone 0 loses power at 30 s", "slow@20s": "Drone 1 slowed to 50 % at 20 s",
              "low battery": "Drone 0 takes off with a 35 % battery (returns to launch at 15 %)"}
    for scen, title in titles.items():
        fs = max((r["seed"] for r in rows if r["scenario"] == scen), default=-1) + 1
        if not fs:
            continue
        L += [f"## {title} (indoor, {fs} seeds)", "",
              "| case | method | final static | final re-plan | cov@100 s static | cov@100 s re-plan | "
              "time to 95 % static | time to 95 % re-plan |", "|---|---|---:|---:|---:|---:|---|---|"]
        for c in cases:
            for meth in ("thesis_optimizer", "swarm_planner"):
                s = sel(case=c, method=meth, scenario=scen, replanning=False)
                r = sel(case=c, method=meth, scenario=scen, replanning=True)
                if not s or not r:
                    continue
                L.append(f"| {c} | {LABEL[meth]} | {_ms(stats(s, 'final_coverage_pct'))} | "
                         f"{_ms(stats(r, 'final_coverage_pct'))} | {_ms(stats(s, 'coverage_100s_pct'))} | "
                         f"{_ms(stats(r, 'coverage_100s_pct'))} | {_med_time(s, 'time_to_95pct_s')} | "
                         f"{_med_time(r, 'time_to_95pct_s')} |")
        for meth in ("thesis_optimizer", "swarm_planner"):
            s = sel(method=meth, scenario=scen, replanning=False)
            r = sel(method=meth, scenario=scen, replanning=True)
            if s and r:
                L.append(f"| **all cases** | {LABEL[meth]} | {np.mean(_vals(s, 'final_coverage_pct')):.1f} | "
                         f"**{np.mean(_vals(r, 'final_coverage_pct')):.1f}** | "
                         f"{np.mean(_vals(s, 'coverage_100s_pct')):.1f} | {np.mean(_vals(r, 'coverage_100s_pct')):.1f} | "
                         f"{_med_time(s, 'time_to_95pct_s')} | {_med_time(r, 'time_to_95pct_s')} |")
        L.append("")
    crash = sel(conditions="indoor") + sel(conditions="windy")
    L += [f"Crashes over all realistic runs: " + ", ".join(
        f"{LABEL[m]} {sum(r['crashed'] for r in crash if r['method'] == m)} in "
        f"{sum(1 for r in crash if r['method'] == m)} runs" for m in METHODS) + ".", ""]
    return "\n".join(L) + "\n"


def plot(rows, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    cases = sorted({r["case"] for r in rows})
    short = [c.replace("_corner", "").replace("drones", "d").replace("_", " ") for c in cases]
    x = np.arange(len(cases))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    series = [("manual_baseline", False, "manual", "#9e9e9e"), ("thesis_optimizer", False, "thesis", "#e07b39"),
              ("swarm_planner", False, "new", "#2a6fdb"), ("swarm_planner", True, "new + re-plan", "#123a80")]
    w = 0.2
    for i, (meth, rp, lab, col) in enumerate(series):
        mu, lo, hi = [], [], []
        for c in cases:
            v = _vals(sel(case=c, method=meth, conditions="indoor", scenario="nominal", replanning=rp),
                      "coverage_100s_pct")
            mu.append(v.mean() if len(v) else np.nan)
            lo.append(v.mean() - v.min() if len(v) else 0)
            hi.append(v.max() - v.mean() if len(v) else 0)
        ax.bar(x + (i - 1.5) * w, mu, w, yerr=[lo, hi], capsize=2, label=lab, color=col, error_kw={"lw": 0.8})
    ax.set_xticks(x, short, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("coverage at 100 s (%), bar = mean, whisker = min-max over seeds")
    ax.set_title("Nominal flights, indoor conditions")
    ax.set_ylim(0, 125)
    ax.legend(fontsize=8, ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    data, labels, cols = [], [], []
    for meth, rp, lab, col in series[1:]:
        for cond, alpha in (("ideal", 0.35), ("indoor", 0.7), ("windy", 1.0)):
            v = _vals(sel(method=meth, conditions=cond, scenario="nominal", replanning=rp), "coverage_100s_pct")
            if len(v):
                data.append(v)
                labels.append(f"{lab}\n{cond}")
                cols.append((col, alpha))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for patch, (col, alpha) in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(alpha)
    ax.set_xticks(np.arange(1, len(labels) + 1), labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("coverage at 100 s (%), all cases and seeds")
    ax.set_title("Effect of simulated conditions")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    scens = ["loss@30s", "slow@20s", "low battery"]
    xs = np.arange(len(scens))
    for i, (meth, rp, lab, col) in enumerate([("thesis_optimizer", False, "thesis", "#f0b48a"),
                                              ("thesis_optimizer", True, "thesis + re-plan", "#e07b39"),
                                              ("swarm_planner", False, "new", "#8fb3ee"),
                                              ("swarm_planner", True, "new + re-plan", "#2a6fdb")]):
        mu, sd = [], []
        for sc in scens:
            v = _vals(sel(method=meth, scenario=sc, replanning=rp), "final_coverage_pct")
            mu.append(v.mean() if len(v) else np.nan)
            sd.append(v.std() if len(v) else 0)
        ax.bar(xs + (i - 1.5) * w, mu, w, yerr=sd, capsize=3, label=lab, color=col, error_kw={"lw": 0.8})
    ax.set_xticks(xs, ["drone lost at 30 s", "drone at half speed", "drone starts at 35 % battery"])
    ax.set_ylabel("final coverage (%), mean ± std over cases and seeds")
    ax.set_title("Faults (indoor conditions)")
    ax.set_ylim(0, 125)
    ax.legend(fontsize=8, ncol=2, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "sim_results.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
