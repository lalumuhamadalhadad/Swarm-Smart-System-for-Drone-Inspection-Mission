import math

import numpy as np
import pytest

from swarm_planner import PlannerConfig, plan_mission, rectangle
from swarm_planner.formations import start_positions
from swarm_sim.realism import PRESETS, Battery, Wind, conditions


def test_wind_mean_and_gusts():
    c = conditions("windy", seed=1)
    w = Wind(c, np.random.default_rng(1))
    v = np.array([w.step(0.02) for _ in range(50_000)])      # 1000 s
    assert abs(np.linalg.norm(v[:, :2].mean(0)) - c.wind_mean) < 0.2
    assert 0.5 * c.wind_gust_sigma < v[:, 0].std() < 1.5 * c.wind_gust_sigma


def test_battery_hover_power_matches_calibration():
    c = conditions("indoor")
    kf, mass, r = 3.16e-10, 0.027, 0.0231                      # Crazyflie 2.x (cf2x.urdf)
    b = Battery(c, 1, kf, r, mass)
    hover_rpm = math.sqrt(mass * 9.81 / (4 * kf))
    assert b.power(np.full(4, hover_rpm)) == pytest.approx(c.hover_power_w, rel=1e-6)
    assert b.power(np.full(4, 1.1 * hover_rpm)) > c.hover_power_w     # more thrust, more power
    for _ in range(int(60 / 0.02)):
        b.step(0, np.full(4, hover_rpm), 0.02, flying=True)
    assert b.used[0] == pytest.approx(60 * c.hover_power_w, rel=1e-3)


def test_planner_flies_every_drone_home():
    b = rectangle(30, 12)
    starts = start_positions(b, 3, "corner")
    m = plan_mission(b, starts)
    for k, w in enumerate(m.waypoints):
        assert math.dist(w[-1], starts[k]) < 1e-6
        assert m.meta["work_end_index"][k] < len(w) - 1
    assert m.meta["unresolved_conflicts"] == 0


# ---- PyBullet ------------------------------------------------------------------------
pb = pytest.importorskip("pybullet")
pytest.importorskip("gymnasium")

from swarm_planner.coverage import CoverageEvaluator  # noqa: E402
from swarm_planner.camera import Camera  # noqa: E402
from swarm_planner.mission_io import save_mission  # noqa: E402
from swarm_sim import run_mission  # noqa: E402
from swarm_sim.realism import RayCastCamera  # noqa: E402
from swarm_sim.runner import build_walls  # noqa: E402


def test_raycast_camera_is_blocked_by_a_column():
    b = rectangle(20, 10).with_columns([(0.0, 0.0)], size=1.0)
    cam = Camera()
    ev = CoverageEvaluator(b, cam, 0.1)
    client = pb.connect(pb.DIRECT)
    try:
        build_walls(client, b)
        from shapely.ops import unary_union
        rc = RayCastCamera(ev, cam, client, [], unary_union([b.outline.exterior] + b.obstacles))
        level = pb.getQuaternionFromEuler([0, 0, 0])
        # open floor: the whole footprint (~3.1 x 2.3 m) is seen
        iy, ix = rc.visible_cells(np.array([-6.0, 0.0, 2.0]), level, -1)
        assert len(iy) * 0.01 == pytest.approx(cam.ground_w * cam.ground_h, rel=0.15)
        # next to the column, at 2 m under a 3 m column: the cells behind it are hidden
        iy2, ix2 = rc.visible_cells(np.array([-0.8, 0.0, 2.0]), level, -1)
        assert len(iy2) < 0.8 * len(iy)
        xs = ev.x0 + (np.asarray(ix2) + 0.5) * ev.res
        ys = ev.y0 + (np.asarray(iy2) + 0.5) * ev.res
        assert not np.any((xs > -0.5) & (np.abs(ys) < 0.5))     # under and behind the column
    finally:
        pb.disconnect(client)


@pytest.fixture(scope="module")
def mission(tmp_path_factory):
    b = rectangle(16, 8)
    m = plan_mission(b, start_positions(b, 2, "corner"), config=PlannerConfig(wall_margin=1.0))
    return str(save_mission(m, tmp_path_factory.mktemp("m") / "m.json"))


def test_indoor_conditions_fly_and_land(mission):
    s = run_mission(mission, horizon=40.0, conditions=conditions("windy", seed=2))
    assert not s["crashed_drones"]
    assert s["landed_drones"] == [0, 1]
    assert s["final_coverage_pct"] > 95.0
    assert 0.01 < s["tracking_error_mean_m"] < 0.3
    assert all(e > 0 for e in s["energy_used_j"])


def test_low_battery_returns_and_others_take_over(mission):
    # 5 % above the 15 % return-to-launch threshold: about 20 s of flight, in a 30 s mission
    s = run_mission(mission, horizon=40.0, conditions=conditions("indoor", seed=0, initial_charge={0: 0.20}))
    assert s["returned_low_battery"] == [0]
    assert 0 in s["landed_drones"] and not s["crashed_drones"]
    assert s["executor_replans"] >= 1
    assert s["final_coverage_pct"] > 95.0


def test_presets_are_complete():
    assert set(PRESETS) == {"ideal", "indoor", "windy"}
    assert PRESETS["ideal"].physics == "ideal" and PRESETS["indoor"].camera == "raycast"
