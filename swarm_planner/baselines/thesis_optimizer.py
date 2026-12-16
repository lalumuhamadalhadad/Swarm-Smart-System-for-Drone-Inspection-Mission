"""The thesis optimizer (``Optimizer Integrated.py``) run headless and unchanged.

Pipeline (thesis Ch. IV): Bayesian optimisation (25 iterations, 5 random) over
grid density (grid_x, grid_y) -> dynamic coverage assignment -> hybrid set-cover
waypoint selection -> fitness; the best grid is then used to generate paths.
Only two things differ from clicking through the GUI: the RNG is seeded with a
fixed value (the GUI seeds from the clock) and no window is created.
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np

from .legacy_loader import load_legacy, quiet

XY = Tuple[float, float]


def make_legacy_app(area_shape: str, width: float, height: float, n_drones: int, formation: str = "corner",
                    altitude: float = 2.0, camera_fov: float = 60.0, speed: float = 1.0,
                    path_strategy: str = "hybrid", strategy: str = "dynamic_coverage"):
    mod = load_legacy()
    app = mod.LiveDroneSwarmSimulation.__new__(mod.LiveDroneSwarmSimulation)
    app.area_width, app.area_height, app.area_shape = width, height, area_shape
    app.area_size = max(width, height)
    app.grid_points_x, app.grid_points_y = 10, 8
    app.n_drones = n_drones
    app.camera_fov, app.altitude, app.drone_speed = camera_fov, altitude, speed
    app.strategy, app.path_strategy = strategy, path_strategy
    app.enhanced_optimizer = mod.EnhancedPathOptimizer(camera_fov, altitude)
    app.overlap_penalty, app.distance_weight, app.coverage_weight = 2.0, 0.5, 1.5
    app.start_formation = formation
    app.camera_tilt, app.area_resolution = 0, 2.0
    app.global_grid_points = []
    app.swarm = None
    return mod, app


def run_thesis_optimizer(area_shape: str, width: float, height: float, n_drones: int, formation: str = "corner",
                         n_iter: int = 25, seed: int = 42, altitude: float = 2.0, verbose: bool = False) -> Dict:
    mod, app = make_legacy_app(area_shape, width, height, n_drones, formation, altitude)
    random.seed(seed)
    np.random.seed(seed)
    with quiet(not verbose):
        gb = app.calculate_optimal_grid_bounds()
        bo = mod.BayesianOptimizer(bounds=[(gb["x_min"], gb["x_max"]), (gb["y_min"], gb["y_max"])])
        history = []
        for it in range(n_iter):
            gx, gy = bo.suggest_next_point()
            fit = app.calculate_swarm_fitness(gx, gy, "dynamic_coverage")
            bo.add_observation([gx, gy], fit)
            history.append({"iteration": it + 1, "grid_x": int(gx), "grid_y": int(gy), "fitness": float(fit)})
        best = max(history, key=lambda h: h["fitness"])
        app.grid_points_x, app.grid_points_y = best["grid_x"], best["grid_y"]
        app.swarm = mod.DroneSwarm(n_drones, (width, height), start_formation=formation, area_shape=area_shape)
        app.generate_global_grid()
        app.assign_grid_points_dynamically()
        app.generate_swarm_paths()
    waypoints: List[List[XY]] = []
    starts: List[XY] = []
    for d in app.swarm.drones:
        s = (d["start_position"]["x"], d["start_position"]["y"])
        wps = [(w["x"], w["y"]) for w in d["waypoints"]]
        if not wps or (abs(wps[0][0] - s[0]) > 1e-9 or abs(wps[0][1] - s[1]) > 1e-9):
            wps = [s] + wps
        waypoints.append(wps)
        starts.append(s)
    return {"waypoints": waypoints, "starts": starts, "history": history, "best": best,
            "grid_bounds": gb, "n_grid_points": len(app.global_grid_points),
            "grid_points": [(p["x"], p["y"]) for p in app.global_grid_points]}
