# Thesis enhancement (2026): what changed and why

This document explains the upgrade of the thesis code
*Development and Simulation of Smart Swarm Algorithms for Drone Inspection Mission* (ITB, 2025).
The thesis scripts are kept unchanged in `legacy/`, and the thesis optimizer still runs, headless and seeded, as the
baseline in every benchmark (`swarm_planner/baselines/thesis_optimizer.py`).

The system now has two layers:

```
OFFLINE  Bayesian optimisation over (sweep heading, lane overlap, lane splits, wall margin, cell layout)
           └─ decompose ─▶ allocate (min-max) ─▶ route ─▶ deconflict ─▶ evaluate (coverage vs time)
ONLINE   mission executor (same code in the fast simulator and in PyBullet)
           monitor coverage map, progress, health at 10 Hz
           └─ drone lost / lagging / idle / plan ended with gaps ─▶ re-allocate unseen lane pieces
              (candidates scored by predicting the rest of the mission; the plan is only changed if it scores better)
```

## 1. Problems found in the thesis code

| # | Finding | Effect |
|---|---|---|
| 1 | The optimizer counts *grid points* under a 2.3 m square footprint, only at waypoints. The simulator marks the *area swept* by a 3.09 × 2.28 m footprint. | The optimizer optimises a proxy; its paths leave permanent gaps (73 % mean final coverage in PyBullet). |
| 2 | Fitness overlap term `len(drone1.assigned ∩ drone2.assigned)` is always 0 (assignment is a partition). | One of the five fitness terms does nothing. |
| 3 | No makespan term. | In a fixed 100 s window coverage is set by the slowest drone, but nothing balances flight *time*. |
| 4 | GP with fixed length-scale 1 on raw grid counts, no hyper-parameter fit, clock-based seed. | The surrogate is close to white noise; runs are not reproducible. |
| 5 | `point_in_building` has no octagon branch; octagon grid limited to 5 rings. | Octagon plans cover the centre only (about 50 %). |
| 6 | Room URDF loaded from `D:\Documents\...`. | On any other machine there are no walls. |
| 7 | Coverage % divided by the bounding box. | The octagon is capped at about 83 %. |
| 8 | Potential-field controller and post-waypoint exploration. | Drones flipped when turning near walls, exploration could livelock, and the flown speed was not the planned 1 m/s. |
| 9 | The plan is fixed before take-off. | A lost or slow drone leaves its area uncovered (no "swarm" reaction). |

## 2. Offline optimisation (`swarm_planner/`)

* **Decompose** (`decomposition.py`): boustrophedon lanes spaced by the camera swath, clipped to the flyable region
  (outline minus wall margin, minus inflated columns). For non-convex floors (L, U, courtyards) the floor can also be
  split into **cells by extending walls through inward corners**; each cell gets its own sweep direction (the one with
  fewest lanes). The cell layout is a categorical dimension of the optimisation.
* **Allocate** (`routing.py`): exact DP splitting the lanes, in sweep order, into one contiguous block per drone to
  minimise the **makespan**; then local search (relocate, swap, 2-opt, or-opt). Per-drone speed factors are supported
  (used by re-planning for a slowed drone).
* **Route**: exact DP over lane directions with true flight time = distance / speed + turn loss `(v/a)(1−cos φ)/2`;
  transits on a visibility graph around walls and columns.
* **Deconflict** (`deconfliction.py`): sampled trajectories; pairs of airborne drones closer than 1 m are resolved by
  delaying the drone with most slack. Drones waiting on the ground are ignored; a drone hovering over its take-off spot
  is not (a PyBullet run showed a drone flying through another one that was still climbing).
* **Evaluate** (`coverage.py`): raster coverage with the footprint rotated to the direction of travel.
* **Bayesian optimisation** (`bayesopt.py`): Matern-5/2 ARD GP with fitted hyper-parameters, Expected Improvement,
  seeded. Dimensions: sweep heading (wall directions), lane overlap, lane splits, **wall margin** (0.6–1.5 m), and
  **cell layout** (non-convex floors only). Same budget as the thesis (25 iterations, 5 initial).
  Score = coverage@100 s − 0.02·makespan − 1·max(0, 99 − final coverage).
* **Swarm sizing** (`recommend_swarm_size`): smallest swarm reaching a target coverage in the window.

The wall margin used to be fixed at 1.5 m because the thesis controller flipped drones near walls. With the new
trajectory-tracking simulator no margin from 0.6 to 1.5 m caused a crash, so the optimiser now chooses it: small
margins finish the walls, large ones shorten lanes.

Per-cell layouts on non-convex floors (3 drones, kinematic, coverage at 100 s, one heading for the whole floor →
best cell layout): L-shape 81.4 → **84.8 %**; U-shape 61.3 → 63.0 %, and 66.4 % once all parameters are optimised.
Convex floors (rectangle, octagon) have a single layout, so nothing changes there.

## 3. Online re-planning (`swarm_planner/execution.py`)

`MissionExecutor` receives positions, plan progress and health from the swarm and keeps an online coverage map.
It re-plans when

* a drone is **lost** (no heartbeat for 1 s, or below 0.3 m after take-off in PyBullet),
* a drone is **behind schedule** by more than 4 s (its measured speed is then used in the allocation),
* a drone is **idle** while others still have more than 8 s of work,
* **everyone has finished** but the coverage map still has gaps (mop-up, at most 3 times).

Re-planning takes the pieces of lanes that are still unseen on the coverage map, re-allocates them to the remaining
drones from their current positions with the min-max allocator, routes and deconflicts them. Several candidates
(keep the current plans, re-allocate, re-allocate with local search) are **scored by predicting the rest of the
mission** with the measured speeds, and the best is kept. So re-planning never changes a plan that is predicted to do
better as it is.

`simulate_execution` runs this loop with the point-mass model (under a second per mission): it is used by the
dashboard and by `python -m swarm_planner check`. `swarm_sim` runs exactly the same executor inside PyBullet.

## 4. Simulation (`swarm_sim/`)

`python -m swarm_sim mission.json [--gui] [--fail K@T] [--slow K@TxF] [--no-replan]` replaces the thesis loop
(5,600 lines, waypoints pasted by hand) with about 350 lines plus the shared executor:

* reads the mission file written by the planner or the dashboard; walls and columns are built from the building polygon;
* each drone tracks a smooth, time-parametrised reference (position and velocity, moving-average smoothing so the
  acceleration stays ≤ 1 m/s²) with the DSL PID controller of gym-pybullet-drones (Crazyflie CF2X, 240 Hz physics,
  48 Hz control); take-off is a 3 s climb, start delays are honoured;
* coverage, health and progress are fed to the executor at 10 Hz; faults are injected from the command line;
* outputs `summary.json`, `timeseries.csv`, `coverage_first_seen.npy` and `coverage.png`;
* about 10 s per 100–150 s mission headless, so whole benchmarks run in minutes.

Because the controller tracks the planned timing, PyBullet now agrees with the planner's prediction to within
**0.7 points** of coverage at 100 s in every case (table below). That closes the plan-to-simulation gap that the
earlier round had to work around, and it is why putting PyBullet inside the optimiser is no longer needed.

## 5. Results

All numbers come from `python benchmarks/run_benchmark.py && python benchmarks/run_sim.py`.
Full tables: `results/sim/sim_results.md` (PyBullet), `results/benchmark/benchmark.md` (planning).

![PyBullet results](../results/sim/sim_results.png)

### 5.1 Nominal flights in PyBullet (coverage at 100 s, %)

| case | manual | thesis | thesis + re-planning | **new planner** | new planner predicted |
|---|---:|---:|---:|---:|---:|
| rectangle, 2 drones | 43.2 | 55.1 | 55.1 | **55.2** | 54.9 |
| rectangle, 4 drones | 83.5 | 90.5 | 92.0 | **97.3** | 97.1 |
| rectangle, 5 drones | 97.0 | 90.5 | 92.0 | **100.0** | 100.0 |
| rectangle, 4 drones, center start | 81.9 | 91.3 | 91.4 | **94.5** | 94.2 |
| rectangle, 4 drones, single-point start | 76.3 | 73.9 | 73.9 | **97.7** | 97.5 |
| octagon, 2 drones | 57.8 | 48.8 | 56.8 | **64.4** | 63.7 |
| octagon, 4 drones | 97.1 | 48.5 | 93.0 | **99.9** | 99.7 |
| octagon, 5 drones | 98.1 | 53.1 | 97.8 | **100.0** | 99.9 |
| octagon, 4 drones, center start | 91.9 | 46.1 | 89.7 | **100.0** | 99.8 |
| **mean** | 80.8 | 66.4 | 82.4 | **89.9** | |

(The thesis "perimeter" formation gives the same start positions as "corner" for 4 drones in the octagon, so it is left
out of the means here.) No crashes for the new planner; the thesis plans lost 2 drones in the single-point case.
Two drones cannot cover much more in 100 s: at 1 m/s with a 3.09 m swath they can image at most about 62 % of the
rectangle and 78 % of the octagon, so those cases are close to the physical limit.
The new planner also reaches 95 % in every case (median 95 s), the thesis plans in 1 of 9.

### 5.2 Faults in PyBullet (means over the 9 cases)

| scenario | plan | coverage @100 s static → re-plan | final coverage static → re-plan | missions reaching 95 % |
|---|---|---|---|---|
| drone 0 lost at 30 s | new planner | 73.9 → 74.0 | 79.7 → **99.0** | 0 → **8** of 9 |
| drone 0 lost at 30 s | thesis | 56.7 → 67.3 | 61.0 → 84.4 | 0 → 3 of 9 |
| drone 1 at half speed from 20 s | new planner | 81.2 → 82.1 | 98.9 → 99.8 | 8 → 9 of 9; median time to 95 %: 134 → **110 s** |
| drone 1 at half speed from 20 s | thesis | 62.3 → 74.5 | 73.0 → 92.3 | 1 → 6 of 9 |

Re-planning recovers the work of a lost drone (the survivors finish it), and rebalances around a slow drone so the
mission finishes about 24 s sooner. It also rescues weak plans: the thesis plans gain 16 points at 100 s just from the
idle and mop-up triggers (66.4 → 82.4 %). In a few cases it trades some coverage at 100 s for finishing the mission
(for example 4 drones from the centre, drone lost: 75.9 → 71.5 % at 100 s, but 79.0 → 99.9 % final), because the
objective values completion; lower `completeness_weight` in `ReplanPolicy` to favour the 100 s window instead.
The one loss case that does not reach 95 % is 2 drones in the octagon: the last drone needs longer than the simulated time.

### 5.3 Caveats

* These runs use the new simulator (trajectory tracking at exactly 1 m/s, 3 s take-off). Absolute numbers differ from
  the thesis chapter V and from the first round of this work, which used the thesis controller (it flew faster than
  1 m/s and started at altitude).
* The octagon is built from the simulator setting "building size 33.5 m", read by the thesis optimizer as
  circumradius 16.75 m. The thesis text gives 17.34 m.
* The thesis optimizer is run with a fixed seed (42); the original GUI seeds from the clock.
* The manual baseline re-creates the rule in thesis Sec. III.6.
* Faults are modelled simply: a lost drone's motors stop; a slow drone follows its reference at a fraction of the
  speed. Wind, battery models and communication delays beyond the 1 s detection latency are not modelled.

## 6. Dashboard (`dashboard/app.py`)

`streamlit run dashboard/app.py`. Tabs: mission plan (with cells), optimisation (convergence, GP surface over any two
parameters, fitted hyper-parameters), coverage replay, **resilience** (inject a fault, compare static vs re-planning),
**PyBullet** (fly the plan headless with the same fault, about 10 s), comparison with the thesis optimizer, swarm
sizing, and export (mission JSON plus the commands to fly it).

![plan](img/dashboard_plan.png)
![optimisation](img/dashboard_opt.png)
![resilience](img/dashboard_resilience.png)
![pybullet](img/dashboard_pybullet.png)

## 7. What was removed

* `MainSimTakeEnvy.py` (a copy of `MainSim.py` with another waypoint set).
* The copy-paste waypoint workflow and its exporter; mission files replace it.
* The bridge that injected missions into `MainSim.py` and the MainSim batch runner (replaced by `swarm_sim`).
* Compiled `.pyc` files that were committed; `pkg_resources` in the vendored gym-pybullet-drones (it needed an old setuptools).
* `MainSim.py` and `Optimizer Integrated.py` moved, unchanged, to `legacy/`.

## 8. Reproduce

```bash
pip install -r requirements.txt                 # Python 3.10/3.11
pytest tests                                     # 17 tests, ~15 s
python benchmarks/run_benchmark.py              # ~15 min, writes results/benchmark/ (missions + figures)
python benchmarks/run_sim.py --jobs 4           # ~6 min on 4 cores, 130 PyBullet runs, writes results/sim/
```

## 9. Possible next steps

* Battery-aware re-planning (return-to-launch threshold as a fault, battery as a constraint in the allocation).
* Robust optimisation: score plans by their expected coverage under a random single-drone loss.
* Decentralised execution (each drone runs the executor on shared coverage maps) and communication loss.
* 3-D inspection of walls (view planning) instead of the floor-only nadir coverage.
