import math

import numpy as np
import pytest

from swarm_planner import (Camera, CoverageEvaluator, KinematicModel, PlannerConfig, l_shape, octagon,
                           plan_mission, rectangle)
from swarm_planner.bayesopt import BayesianOptimizer, Dim
from swarm_planner.decomposition import make_lanes
from swarm_planner.formations import start_positions
from swarm_planner.mission_io import load_mission, save_mission


def test_camera_matches_mainsim_footprint():
    cam = Camera()
    assert cam.ground_w == pytest.approx(3.085, abs=1e-3)
    assert cam.ground_h == pytest.approx(2.275, abs=1e-3)


def test_kinematics_turn_losses():
    kin = KinematicModel(speed=1.0, accel=0.5, takeoff_time=0.0)
    straight = kin.path_time([(0, 0), (10, 0), (20, 0)])
    uturn = kin.path_time([(0, 0), (10, 0), (0, 0)])
    assert straight == pytest.approx(20 + 2.0)
    assert uturn == pytest.approx(20 + 2.0 + 2.0)


@pytest.mark.parametrize("b", [rectangle(), octagon(16.75), l_shape()])
def test_single_drone_reaches_full_coverage(b):
    starts = start_positions(b, 1, "corner")
    m = plan_mission(b, starts, config=PlannerConfig(heading_deg=0.0, overlap=0.05))
    assert m.coverage.coverage_at(m.coverage.times[-1]) > 97.0


def test_lanes_avoid_columns():
    b = rectangle(30, 20).with_columns([(0, 0), (8, 3)], 1.0)
    lanes = make_lanes(b, Camera(), 0.0, 0.05, 0.6)
    fly = b.flyable(0.6)
    from shapely.geometry import LineString
    for ln in lanes:
        if ln.length > 1e-6:
            assert fly.buffer(1e-3).contains(LineString([ln.a, ln.b]))


def test_more_drones_finish_sooner():
    b = rectangle()
    spans = []
    for n in (1, 2, 4):
        m = plan_mission(b, start_positions(b, n, "corner"), evaluate=False)
        spans.append(m.makespan)
    assert spans[0] > spans[1] > spans[2]


def test_deconfliction_keeps_separation():
    b = rectangle(20, 20)
    starts = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]
    m = plan_mission(b, starts, config=PlannerConfig(min_separation=1.0))
    assert m.meta["unresolved_conflicts"] == 0


def test_bo_finds_maximum_of_simple_function():
    bo = BayesianOptimizer([Dim("a", 0, 1), Dim("b", 0, 1)], seed=1, n_init=5)
    hist = bo.run(lambda x: (-(x[0] - 0.3) ** 2 - (x[1] - 0.7) ** 2, {}), 20)
    best = hist.X[hist.best_index]
    assert abs(best[0] - 0.3) < 0.1 and abs(best[1] - 0.7) < 0.1


def test_mission_roundtrip(tmp_path):
    b = octagon(16.75)
    m = plan_mission(b, start_positions(b, 2, "corner"))
    p = save_mission(m, tmp_path / "m.json")
    d = load_mission(p)
    assert len(d["drones"]) == 2
    assert d["building_obj"].area == pytest.approx(b.area)
    assert d["drones"][0]["waypoints"][0][:2] == pytest.approx(list(m.starts[0]), abs=1e-3)
