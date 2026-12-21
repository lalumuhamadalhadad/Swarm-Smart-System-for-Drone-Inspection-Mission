# Thesis code (2025), kept as the baseline

These are the original thesis scripts, unchanged:

| File | What it was |
|---|---|
| `Optimizer Integrated.py` | Tkinter optimizer: Bayesian optimisation over grid density, dynamic assignment, set cover, TSP per drone |
| `MainSim.py` | PyBullet simulation: velocity aviary, potential field, post-waypoint exploration; waypoints pasted into `get_waypoint_configuration` |

They are replaced by `swarm_planner/` (optimizer), `dashboard/` (GUI) and `swarm_sim/` (simulation) in the repository root.
The benchmark still runs the thesis optimizer from this folder, headless and seeded, through
`swarm_planner/baselines/thesis_optimizer.py`, so every comparison uses the original algorithm.

`MainSim.py` expects `gym_pybullet_drones` to be importable
(`pip install -e third_party/gym-pybullet-drones`), and a few room URDF paths in the vendored
`BaseAviary.py` still point at the original Windows machine (only used when `obstacles=True`).
`MainSimTakeEnvy.py`, a copy of `MainSim.py` with a different waypoint set and follow camera, was removed;
it is in the git history.
