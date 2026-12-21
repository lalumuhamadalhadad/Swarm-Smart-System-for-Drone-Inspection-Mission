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

`python -m swarm_sim mission.json [--gui] [--conditions indoor --seed 3] [--battery K@F] [--fail K@T] [--slow K@TxF] [--no-replan]` replaces the thesis loop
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

### 4.1 Realistic conditions (`swarm_sim/realism.py`)

The round-2 simulator was deliberately clean: no drag, no wind, perfect state knowledge, and coverage counted with
the ideal footprint. Round 3 adds the effects that decide whether a plan survives a real flight. They are grouped in
presets (`--conditions ideal|indoor|windy`); every random element comes from one seeded generator, so a run is
reproducible from (mission, conditions, seed).

| effect | model | `indoor` | `windy` |
|---|---|---|---|
| aerodynamics | gym-pybullet-drones `PYB_GND_DRAG_DW`: rotor drag, ground effect, downwash between drones; plus quadratic airframe drag (C_d·A = 0.004 m²), both on the **air-relative** velocity | on | on |
| wind | mean wind in a random direction + first-order Gauss-Markov gusts (τ = 2 s) | 0.5 m/s, gusts 0.3 m/s | 2 m/s, gusts 0.8 m/s |
| state estimate | the controller sees position with 5 cm noise and a drifting bias (≤ 15 cm), velocity, attitude and gyro noise | on | on |
| battery | momentum-theory power from the actual rotor speeds, calibrated to 7.9 W hover and a 3330 J pack; below 15 % a drone **returns to launch** and the others take over its lanes | on | on |
| camera | footprint = projection of the frustum with the true attitude (tilt and yaw errors move it); a cell counts only if a PyBullet ray from the camera reaches it (walls, columns and other drones block) | ray-cast | ray-cast |

Every drone now **flies home and lands** after its last lane (planner and re-planner). Return legs keep clear of the
other drones' pads; deconfliction counts the landing descent, and a conflict on the way home is solved by letting the
drone hover a few seconds at the end of its last lane instead of delaying its take-off, so coverage is not lost. The
first Monte Carlo pass found one collision this way (4 drones, centre start, 1 m between pads: a drone flew over a
neighbour that was landing); after the fix there were none in 297 runs.

## 5. Results

All numbers come from `python benchmarks/run_benchmark.py && python benchmarks/run_sim.py` (684 PyBullet runs,
about 70 min on 4 cores). Full tables: `results/sim/sim_results.md` (PyBullet), `results/benchmark/benchmark.md`
(planning). Nominal flights use 5 seeds per configuration, faults 3; ± is the standard deviation over seeds,
*worst 10 %* the 10th percentile over all cases and seeds.

![PyBullet results](../results/sim/sim_results.png)

### 5.1 Nominal flights, indoor conditions (coverage at 100 s, %)

| case | manual | thesis | thesis + re-planning | **new planner** | new planner predicted | new planner, ideal sim |
|---|---:|---:|---:|---:|---:|---:|
| rectangle, 2 drones | 45.4 ± 0.5 | 61.9 ± 0.4 | 61.9 ± 0.4 | **60.3 ± 0.4** | 54.9 | 55.2 |
| rectangle, 4 drones | 86.7 ± 0.3 | 99.6 ± 0.1 | 99.6 ± 0.1 | **98.4 ± 0.1** | 97.1 | 97.3 |
| rectangle, 5 drones | 97.8 ± 0.1 | 99.4 ± 0.1 | 99.8 ± 0.1 | **100.0 ± 0.0** | 100.0 | 100.0 |
| rectangle, 4 drones, center start | 86.3 ± 0.1 | 99.9 ± 0.0 | 99.9 ± 0.0 | **96.8 ± 0.1** | 94.2 | 94.5 |
| rectangle, 4 drones, single-point start | 81.0 ± 0.4 | 80.3 ± 0.2 | 80.3 ± 0.2 | **98.3 ± 0.0** | 97.1 | 97.4 |
| octagon, 2 drones | 61.2 ± 0.4 | 64.3 ± 0.3 | 68.3 ± 1.0 | **69.7 ± 0.4** | 63.7 | 64.4 |
| octagon, 4 drones | 98.6 ± 0.1 | 64.7 ± 0.2 | 97.8 ± 0.2 | **100.0 ± 0.0** | 99.9 | 100.0 |
| octagon, 5 drones | 99.3 ± 0.1 | 69.9 ± 0.5 | 98.9 ± 0.4 | **100.0 ± 0.0** | 99.8 | 100.0 |
| octagon, 4 drones, center start | 95.8 ± 0.2 | 60.1 ± 0.4 | 93.3 ± 0.5 | **100.0 ± 0.0** | 99.7 | 99.9 |
| **mean** | 83.6 | 77.8 | 88.9 | **91.5** | | 89.9 |
| **worst 10 %** | 52.0 | 61.0 | 64.3 | **64.2** | | |

(The thesis "perimeter" formation gives the same start positions as "corner" for 4 drones in the octagon, so it is
left out.) The new planner reaches 95 % in all 45 indoor runs (median 90 s); the thesis plans in 25 of 45.

### 5.2 Ideal vs realistic conditions (all cases pooled)

| method | conditions | coverage @100 s | final | crashes (realistic runs) | tracking error mean / p95, indoor | energy per mission, indoor | coverage per Wh, indoor |
|---|---|---:|---:|---:|---|---:|---:|
| manual | ideal / indoor | 80.8 / 83.6 | 99.4 / 99.9 | 0 of 45 | 10 / 18 cm | 4.29 kJ | 86 % |
| thesis | ideal / indoor | 69.4 / 77.8 | 76.6 / 84.3 | 3 of 45 (2 of 9 ideal) | 9 / 17 cm | 3.28 kJ | 106 % |
| thesis + re-planning | ideal / indoor / windy | 82.5 / 88.9 / 89.3 | 95.9 / 98.2 / 98.2 | 0 of 90 | 10 / 18 cm | 4.12 kJ | 90 % |
| **new planner + re-planning** | ideal / indoor / windy | **89.9 / 91.5 / 91.9** | 99.8 / 100.0 / 100.0 | **0 of 90** | 9 / 17 cm | **3.76 kJ** | **97 %** |

* **The plans hold up.** The spread over seeds is small (standard deviation ≤ 0.5 points for the new planner in every
  case), wind of 2 m/s with gusts changes coverage by less than 0.5 points, and tracking error stays under 20 cm
  (p95). Over all realistic runs: **0 crashes for the new planner in 297 runs**, 8 for the thesis plans in 297
  (thesis and manual plans also fly closer: 10th-percentile minimum separation 0.29 m and 0.33 m vs 0.96 m).
* **The ideal simulator is the stricter coverage test.** Realistic runs give slightly *more* coverage than ideal
  ones (+1.6 points for the new planner, +8 for the thesis plans). The drone wobbles (mean tilt about 5° with
  positioning noise) and lags in yaw through turns, so the real footprint sweeps a little more floor than the ideal
  one and fills thin slivers between lanes. Plans with gaps between lanes gain most. So the planner's prediction is a
  slightly conservative estimate (1–6 points below), and lane spacing should not be tightened on the strength of it.
* **Energy.** The new plans use about 12 % less energy than the manual baseline for the same final coverage. (The
  static thesis plans score higher per Wh only because they stop early with 84 % coverage.)

### 5.3 Faults, indoor conditions (final coverage %, means over 9 cases × 3 seeds)

| scenario | plan | static → re-planning | missions reaching 95 % |
|---|---|---|---|
| drone 0 loses power at 30 s | new planner | 84.9 → **99.9** | 3 → **27** of 27 |
| drone 0 loses power at 30 s | thesis | 72.6 → 93.4 | 3 → 20 of 27 |
| drone 1 at half speed from 20 s | new planner | 99.8 → 100.0 | 27 → 27 of 27 (median 103 s both) |
| drone 1 at half speed from 20 s | thesis | 84.3 → 97.4 | 15 → 24 of 27 |
| drone 0 starts with 35 % battery | new planner | 94.8 → **99.9** | 20 → **27** of 27 |
| drone 0 starts with 35 % battery | thesis | 81.0 → 96.7 | 12 → 24 of 27 |

The low-battery case is new: the drone returns to launch at 15 % and lands, the executor treats it like a loss, and
the others fly its remaining lanes. Re-planning completes every new-planner mission in every fault scenario.
With the slow drone the new plans already finish without help in these runs, because the realistic camera gives a
little extra margin; in the round-2 ideal runs re-planning cut the median time to 95 % from 134 s to 110 s.

### 5.4 Caveats

* The simulator is gym-pybullet-drones' Crazyflie (27 g); the thesis drones are larger. Wind and noise levels are
  chosen for an indoor hangar. A PX4 software-in-the-loop run in Gazebo would be the next level of fidelity.
* All plans, including the thesis and manual ones, now fly home and land in the simulator. For the thesis plans the
  return flight images some extra floor, so their ideal-simulator mean is 69.4 % here vs 66.4 % in round 2.
* The octagon is built from the simulator setting "building size 33.5 m", read by the thesis optimizer as
  circumradius 16.75 m. The thesis text gives 17.34 m.
* The thesis optimizer is run with a fixed seed (42); the original GUI seeds from the clock.
* The manual baseline re-creates the rule in thesis Sec. III.6.
* Faults are modelled simply: a lost drone's motors stop; a slow drone follows its reference at a fraction of the
  speed. Communication delays beyond the 1 s detection latency are not modelled.

## 6. Dashboard (`dashboard/app.py`)

`streamlit run dashboard/app.py`. Tabs: mission plan (with cells), optimisation (convergence, GP surface over any two
parameters, fitted hyper-parameters), coverage replay, **resilience** (inject a fault, compare static vs re-planning),
**PyBullet** (fly the plan headless with the same fault, under ideal, indoor or windy conditions, with a chosen seed and starting battery; 10–20 s), comparison with the thesis optimizer, swarm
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
pytest tests                                     # 25 tests, ~20 s
python benchmarks/run_benchmark.py              # ~15 min, writes results/benchmark/ (missions + figures)
python benchmarks/run_sim.py --jobs 4           # ~70 min on 4 cores, 684 PyBullet runs, writes results/sim/
python benchmarks/run_sim.py --seeds 2 --fault-seeds 1   # quick look, ~20 min
```

## 9. Possible next steps

* Battery as a constraint in the allocation (today a low battery is handled as a fault by re-planning).
* PX4 software-in-the-loop in Gazebo with a larger airframe, to check the plans on a real flight stack.
* Robust optimisation: score plans by their expected coverage under a random single-drone loss.
* Decentralised execution (each drone runs the executor on shared coverage maps) and communication loss.
* 3-D inspection of walls (view planning) instead of the floor-only nadir coverage.
