# Thesis enhancement (2026): what changed and why

This document explains the upgrade of the thesis code
*Development and Simulation of Smart Swarm Algorithms for Drone Inspection Mission* (ITB, 2025).
The original scripts (`Optimizer Integrated.py`, `MainSim.py`, `MainSimTakeEnvy.py`) are kept, and the
thesis optimizer still runs unchanged as a baseline (`swarm_planner/baselines/thesis_optimizer.py`).

## 1. Problems found in the original optimizer

| # | Finding | Effect |
|---|---|---|
| 1 | The optimizer counts *grid points* under a 2.3 m square footprint, and only at waypoints. MainSim marks the *area swept* by a 3.09 × 2.28 m footprint along the whole flight. | The optimizer optimises a proxy. Its paths leave permanent gaps: 86–88 % final coverage in the rectangle and 43–50 % in the octagon (table below). |
| 2 | Fitness overlap term `len(drone1.assigned ∩ drone2.assigned)` is always 0 because assignment is a partition. | One of the five fitness terms does nothing. |
| 3 | No makespan term (finish time of the slowest drone). | In a fixed 100 s window, coverage is set by the slowest drone, but nothing balances flight *time*. |
| 4 | GP with a fixed length-scale of 1 on raw grid counts (5–50), no hyper-parameter fit, inverse instead of Cholesky, seed from the clock. | The surrogate is close to white noise between integer points, and runs aren't reproducible. The search space is only a few hundred (grid_x, grid_y) pairs anyway. |
| 5 | `LiveDroneSwarmSimulation.point_in_building` has no octagon branch, and the octagon grid is limited to `min(grid_y, 5)` rings. | Octagon points are filtered as if the building were a rectangle, and the ring grid covers only the central region. |
| 6 | MainSim loads the room from `D:\Documents\...\RoomNoInterior Rectangle.urdf`. | On any other machine there are no walls. |
| 7 | MainSim's coverage % divides by the bounding box. | The octagon is capped at about 83 % even when fully covered. |
| 8 | Post-waypoint exploration marks a target "reached" within 1 m, but the coverage map only refreshes every 60 steps. | The same cell is picked again forever, so drones creep in place (livelock). |

## 2. New optimisation sequence (`swarm_planner/`)

```
decompose ─▶ allocate ─▶ route ─▶ deconflict ─▶ evaluate      (wrapped in Bayesian optimisation)
```

* **Decompose** (`decomposition.py`): boustrophedon lanes spaced by the real camera swath. Each lane is extended or trimmed
  so its imaged strip reaches the walls, then clipped to the flyable region (outline minus wall margin, minus inflated
  columns). This works for any polygon, including the rectangle, octagon, L-shapes and internal columns (future work #2, #3).
* **Allocate** (`routing.py`): an exact dynamic program splits the lanes, in sweep order, into one contiguous block per
  drone to minimise the **makespan**. All drone-to-block orders are tried for up to 5 drones. Local search then
  refines it with relocate, swap, 2-opt and or-opt moves. Lanes can be cut into pieces (`lane_splits`) for finer balance.
* **Route**: for a fixed lane order, each lane's direction is chosen exactly by DP using true flight time:
  distance / speed plus a **turn penalty** of `(v/a)(1−cos φ)/2` (future work #8). Transits use a visibility graph,
  so they never cut through walls or columns.
* **Deconflict** (`deconfliction.py`): trajectories are timed and sampled. Pairs closer than 1 m are resolved by delaying
  the drone with the most slack. Section IV.2 of the thesis measured this kind of overlap; here it is acted on.
* **Evaluate** (`coverage.py`): a raster evaluator with the same camera as MainSim. Its footprint rotates with the
  heading (physical). The MainSim axis-aligned mode is also available.
* **Bayesian optimisation** (`bayesopt.py`): Matern-5/2 ARD GP with hyper-parameters fitted by marginal likelihood,
  inputs scaled to [0,1], Cholesky solves, seeded, and Expected Improvement maximised with L-BFGS polishing.
  The search runs over **sweep heading** (one of the building's wall directions, which minimises turns for convex shapes),
  **lane overlap** and **lane splits**. The budget is the same as the thesis: 25 iterations, 5 initial.
  Score = coverage@100 s − 0.02·makespan − penalty if final coverage < 99 %.
* **Swarm sizing** (`recommend_swarm_size`, future work #1): plans for 1..N drones and recommends the smallest swarm that
  reaches a target coverage in the window.

## 3. Results

### 3.1 End-to-end PyBullet (MainSim, 100 s, PID + potential field + exploration)
Each mission file was flown headless with `benchmarks/run_pybullet.py`. Coverage is measured inside the building outline with
a heading-aware footprint. The same simulator settings were used for all three methods.

| case | manual baseline | thesis optimizer | **swarm_planner** | vs thesis (pts) |
|---|---:|---:|---:|---:|
| rectangle, 2 drones, corner | 46.5 | 49.9 | **58.9** | +9.1 |
| rectangle, 4 drones, corner | 90.0 | 88.1 | **99.2** | +11.1 |
| rectangle, 5 drones, corner | 95.7 | 87.4 | **98.2** | +10.8 |
| rectangle, 4 drones, center | 88.5 | 82.4 | **94.5** | +12.1 |
| rectangle, 4 drones, clustered (single_point) | 76.3 | 75.9 | **87.9** | +12.0 |
| octagon, 2 drones, corner | 65.7 | 51.2 | **71.5** | +20.3 |
| octagon, 4 drones, corner | 95.0 | 54.8 | **98.6** | +43.8 |
| octagon, 5 drones, corner | 97.5 | 69.0 | **98.8** | +29.8 |
| octagon, 4 drones, center | 96.8 | 49.2 | **97.4** | +48.2 |
| octagon, 4 drones, perimeter* | 95.0 | 54.8 | **98.6** | +43.8 |

Mean coverage at 100 s: manual 84.7 %, thesis optimizer 66.3 %, **swarm_planner 90.4 %**. Drones that crashed (flipped
or hit something) across the 10 runs: manual 4, thesis optimizer 5, **swarm_planner 1**. Battery use per drone is the same
for all methods (about 12–13 % in 100 s), so mission efficiency (coverage / battery) improves by the same proportion.
Full table: `results/pybullet/pybullet_results.md`. Curves: `results/pybullet/pybullet_coverage.png`.

\* The thesis `perimeter` formation gives the same start positions as `corner` for 4 drones in the octagon.

### 3.2 Planning benchmark (kinematic evaluator, no controller effects)
`results/benchmark/benchmark.md` also reports the time to 95 % coverage and the final coverage of the planned paths alone.
The thesis optimizer never reaches 95 % in any case, because its paths leave gaps. swarm_planner reaches 95 % in 77–183 s
and plans ≥ 98 % final coverage in every case. Figures are in `results/benchmark/figures/`.

### 3.3 Caveats (please read before quoting numbers)
* These are re-runs in the **upgraded** simulator, with generated walls, polygon-masked and heading-aware coverage, and
  the exploration fix. They are not a reproduction of the thesis tables. Absolute values differ from Chapter V.
* The octagon is built from the simulator setting "building size 33.5 m", which the thesis optimizer reads as
  circumradius 16.75 m. The thesis text gives 17.34 m. Use `--radius` to change it.
* The thesis optimizer was run with a fixed seed (42). The GUI seeds from the clock, so GUI results vary from run to run.
* The manual baseline is a re-creation of the rule in thesis Sec. III.6. The original waypoints exist only as figures.
* The planner keeps lanes ≥ 1.5 m from walls (`wall_margin`). At 0.6 m the potential-field controller flipped drones
  during turns near walls.

## 4. Dashboard (`dashboard/app.py`)
`streamlit run dashboard/app.py` opens a browser dashboard that replaces the Tkinter GUI:
live BO convergence, GP mean/std/EI surfaces with the fitted hyper-parameters, the plan over the building, a
coverage replay with a time slider, a per-drone schedule (delays, take-off, inspection), a side-by-side run of the thesis
optimizer and manual baseline, swarm-size recommendation, and export of the mission JSON (for `MainSim.py --mission`) or
the old copy-paste text.

![plan](img/dashboard_plan.png)
![optimisation](img/dashboard_opt.png)
![replay](img/dashboard_replay.png)

## 5. Simulation (`MainSim.py`)
* `--mission file.json` loads drones, waypoints, building and start delays from a planner or dashboard mission.
  No more editing `get_waypoint_configuration`.
* Walls and columns are generated as PyBullet bodies from the building polygon (`swarm_planner/sim_bridge.py`).
* `PolygonNadirCoverageTracker`: coverage inside the outline only. Its footprint follows the heading (`--coverage_footprint axis`
  restores the old model). Cells outside the walls are never chosen as exploration targets.
* Planned start delays are honoured (drones hold at their start point).
* Exploration livelock fixed (finding 8).
* `summary.json` per run (coverage series, battery, distance, skipped waypoints), plus `benchmarks/run_pybullet.py` for
  parallel headless batches.
* Without `--mission`, MainSim behaves exactly as before.

## 6. Reproduce
```bash
pip install -r requirements.txt                    # Python 3.10/3.11
pytest tests
python benchmarks/run_benchmark.py                 # ~10 min, writes results/benchmark/
python benchmarks/run_pybullet.py --jobs 4         # ~3 min on 4 cores, writes results/pybullet/
```

## 7. Suggested next steps
* Calibrate `KinematicModel(speed, accel)` against PyBullet logs, so the planner's time model matches the controller.
* Make the potential-field controller robust near walls (the remaining crashes all happen during turns or exploration
  close to walls).
* Multi-objective BO (coverage vs. battery vs. makespan Pareto front) and replanning online after a drone failure.
