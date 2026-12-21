import pytest

pytest.importorskip("pybullet")
pytest.importorskip("gymnasium")

from swarm_planner import PlannerConfig, plan_mission, rectangle  # noqa: E402
from swarm_planner.execution import Disturbance  # noqa: E402
from swarm_planner.formations import start_positions  # noqa: E402
from swarm_planner.mission_io import save_mission  # noqa: E402
from swarm_sim import run_mission  # noqa: E402


@pytest.fixture(scope="module")
def mission(tmp_path_factory):
    b = rectangle(16, 8)
    m = plan_mission(b, start_positions(b, 2, "corner"), config=PlannerConfig(wall_margin=1.0))
    return str(save_mission(m, tmp_path_factory.mktemp("m") / "m.json")), m


def test_pybullet_matches_planner(mission):
    path, m = mission
    s = run_mission(path, replan=False, horizon=40.0)
    assert not s["crashed_drones"]
    assert s["final_coverage_pct"] > 97.0
    assert abs(s["coverage_at_40s_pct"] - m.coverage.coverage_at(40.0)) < 5.0


def test_pybullet_replans_after_loss(mission):
    path, _ = mission
    s = run_mission(path, disturbances=[Disturbance("fail", 1, 12.0)], replan=True, horizon=40.0)
    assert s["executor_lost"] == [1]
    assert s["executor_replans"] >= 1
    assert s["final_coverage_pct"] > 95.0
