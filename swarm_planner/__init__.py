"""swarm_planner: headless multi-drone coverage planner (thesis enhancement).

Pipeline: decompose -> allocate -> route -> deconflict -> evaluate.
The original thesis optimizer is kept runnable under ``swarm_planner.baselines``.
"""
from .geometry import Building, rectangle, octagon, l_shape, regular_polygon
from .camera import Camera
from .kinematics import KinematicModel
from .coverage import CoverageEvaluator
from .planner import PlannerConfig, plan_mission, optimize_mission, Mission
from .formations import start_positions

__all__ = [
    "Building", "rectangle", "octagon", "l_shape", "regular_polygon",
    "Camera", "KinematicModel", "CoverageEvaluator",
    "PlannerConfig", "plan_mission", "optimize_mission", "Mission",
    "start_positions",
]
