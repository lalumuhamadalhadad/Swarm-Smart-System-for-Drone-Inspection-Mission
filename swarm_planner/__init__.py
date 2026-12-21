"""swarm_planner: headless multi-drone coverage planner (thesis enhancement).

Offline: Bayesian optimisation over (heading, overlap, lane splits, wall margin,
cell layout) of  decompose -> allocate -> route -> deconflict -> evaluate.
Online: ``execution.MissionExecutor`` re-plans the unseen work when a drone is
lost, lags or goes idle. The thesis optimizer stays runnable under
``swarm_planner.baselines`` as the baseline.
"""
from .geometry import Building, rectangle, octagon, l_shape, u_shape, regular_polygon
from .camera import Camera
from .kinematics import KinematicModel
from .coverage import CoverageEvaluator
from .planner import PlannerConfig, plan_mission, optimize_mission, Mission
from .formations import start_positions

__all__ = [
    "Building", "rectangle", "octagon", "l_shape", "u_shape", "regular_polygon",
    "Camera", "KinematicModel", "CoverageEvaluator",
    "PlannerConfig", "plan_mission", "optimize_mission", "Mission",
    "start_positions",
]
