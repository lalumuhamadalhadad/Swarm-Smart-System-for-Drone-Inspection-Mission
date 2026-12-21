"""High-level mission planning and optimisation (the new optimisation sequence).

    decompose (lanes) -> allocate (min-max split + local search)
      -> route (exact lane directions, collision-free transit)
      -> deconflict (start delays) -> evaluate (raster coverage vs time)

``optimize_mission`` wraps this in Bayesian optimisation over the sweep
heading and lane overlap, scoring each candidate by the coverage reached in
the mission window (thesis: 100 s) with the makespan as tie-breaker.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .bayesopt import BayesianOptimizer, Dim
from .camera import Camera
from .coverage import CoverageEvaluator, CoverageResult
from .decomposition import Lane, best_cell_heading, make_lanes, make_layout_lanes, region_layouts
from .deconfliction import resolve, resolve_with_holds
from .geometry import Building
from .kinematics import KinematicModel, path_length
from .routing import allocate
from .transit import TransitPlanner, pad_avoiding

XY = Tuple[float, float]


@dataclass
class PlannerConfig:
    heading_deg: float = 90.0
    overlap: float = 0.05
    lane_splits: int = 1           # cut lanes into pieces for finer workload balance
    wall_margin: float = 1.5       # m, closest approach of the drone centre to a wall (optimised by BO)
    horizon: float = 100.0         # evaluation window (s), thesis uses 100 s
    min_separation: float = 1.0    # m, inter-drone separation for deconfliction
    improve: bool = True           # run local search after the partition DP
    makespan_weight: float = 0.02  # score = coverage@horizon - w * makespan - gap penalty
    completeness_target: float = 99.0  # % final coverage below which a penalty applies
    completeness_weight: float = 1.0
    resolution: float = 0.1        # coverage raster (m)
    return_home: bool = True      # fly back to the take-off spot and land after the last lane
    layout: int = 0                # 0: one sweep direction for the whole floor; i > 0: the i-th cell
                                   # decomposition (non-convex floors), each cell with its own direction


@dataclass
class Mission:
    building: Building
    camera: Camera
    kin: KinematicModel
    config: PlannerConfig
    starts: List[XY]
    waypoints: List[List[XY]]
    delays: List[float]
    lanes: List[Lane]
    routes: List[List[int]]
    drone_times: List[float]
    coverage: Optional[CoverageResult] = None
    method: str = "swarm_planner"
    meta: Dict = field(default_factory=dict)

    @property
    def makespan(self) -> float:
        return max(t + d for t, d in zip(self.drone_times, self.delays)) + self.kin.takeoff_time if self.drone_times else 0.0

    def metrics(self) -> Dict[str, float]:
        m = {
            "method": self.method,
            "n_drones": len(self.waypoints),
            "n_waypoints": sum(len(w) for w in self.waypoints),
            "total_distance_m": sum(path_length(w) for w in self.waypoints),
            "max_distance_m": max(path_length(w) for w in self.waypoints),
            "makespan_s": self.makespan,
        }
        if self.coverage is not None:
            c = self.coverage
            m.update({
                f"coverage_at_{int(self.config.horizon)}s_pct": c.coverage_at(self.config.horizon),
                "time_to_90pct_s": c.time_to(90.0),
                "time_to_95pct_s": c.time_to(95.0),
                "redundant_pct": c.redundant_pct,
                "min_separation_m": c.min_separation,
            })
        return m


def evaluate_paths(building: Building, camera: Camera, kin: KinematicModel, paths, delays=None,
                   horizon: float = 100.0, resolution: float = 0.1, evaluator: Optional[CoverageEvaluator] = None
                   ) -> CoverageResult:
    ev = evaluator or CoverageEvaluator(building, camera, resolution)
    return ev.evaluate(paths, kin, horizon, delays)


def plan_mission(building: Building, starts: Sequence[XY], camera: Camera = None, kin: KinematicModel = None,
                 config: PlannerConfig = None, evaluate: bool = True, eval_horizon: Optional[float] = None,
                 evaluator: Optional[CoverageEvaluator] = None, transit: Optional[TransitPlanner] = None) -> Mission:
    camera = camera or Camera()
    kin = kin or KinematicModel()
    cfg = config or PlannerConfig()
    cell_headings = None
    layouts = region_layouts(building) if cfg.layout > 0 else None
    if layouts and cfg.layout < len(layouts):
        cells = layouts[cfg.layout]
        cell_headings = [best_cell_heading(c, building.edge_headings(), camera) for c in cells]
        lanes = make_layout_lanes(building, camera, cells, cell_headings, cfg.overlap, cfg.wall_margin,
                                  cfg.lane_splits)
    else:
        lanes = make_lanes(building, camera, cfg.heading_deg, cfg.overlap, cfg.wall_margin, splits=cfg.lane_splits)
    tp = transit or TransitPlanner(building.flyable(cfg.wall_margin))
    # Candidate allocations: the exact min-max partition and its local-search
    # refinement. Each is deconflicted and the one with the lowest *true*
    # makespan (including start delays) is kept, since a locally better
    # allocation can interleave drones and need long waits.
    candidates = []
    for improve in ([False, True] if cfg.improve else [False]):
        sol, rc = allocate(lanes, starts, kin, tp, improve=improve)
        wps, ts = [], []
        for k, order in enumerate(sol.routes):
            t, dirs = rc.route(k, order)
            wps.append(rc.polyline(k, order, dirs))
            ts.append(t)
        # every drone flies back to its take-off spot and lands, so no two drones
        # are left hovering at a shared end point; the return legs are deconflicted too
        work_idx = [len(w) - 1 for w in wps]
        if cfg.return_home:
            wps = [w + _home_leg(_pad_tp(building, cfg, starts, k, tp), w[-1], starts[k])[1:]
                   for k, w in enumerate(wps)]
        if cfg.return_home:
            wps, dl, conflicts, _ = resolve_with_holds(wps, kin, ts, work_idx, cfg.min_separation)
        else:
            dl, conflicts, _ = resolve(wps, kin, ts, cfg.min_separation)
        span = max((t + d for t, d in zip(ts, dl)), default=0.0)
        candidates.append((len(conflicts), span, sum(ts), sol, wps, ts, dl, conflicts, work_idx))
    candidates.sort(key=lambda c: (c[0], round(c[1], 6), c[2]))
    _, _, _, sol, waypoints, times, delays, conflicts, work_idx = candidates[0]
    m = Mission(building, camera, kin, cfg, [tuple(s) for s in starts], waypoints, delays, lanes,
                sol.routes, times, meta={"unresolved_conflicts": len(conflicts)})
    if cfg.return_home:
        m.meta["work_end_index"] = work_idx
    if cell_headings is not None:
        m.meta["cells"] = [[list(c) for c in cell.exterior.coords[:-1]] for cell in layouts[cfg.layout]]
        m.meta["cell_headings_deg"] = cell_headings
    if evaluate:
        h = eval_horizon if eval_horizon is not None else max(cfg.horizon, m.makespan + 5)
        m.coverage = evaluate_paths(building, camera, kin, waypoints, delays, h, cfg.resolution, evaluator)
    return m


_PAD_TP: Dict = {}


def _pad_tp(building: Building, cfg: PlannerConfig, starts, k: int, fallback: TransitPlanner) -> TransitPlanner:
    """Transit planner for drone k's return leg that avoids the other drones' pads (cached)."""
    if len(starts) < 2:
        return fallback
    key = (id(building), round(cfg.wall_margin, 4), round(cfg.min_separation, 4),
           tuple((round(x, 3), round(y, 3)) for x, y in starts), k)
    if key not in _PAD_TP:
        if len(_PAD_TP) > 512:
            _PAD_TP.clear()
        _PAD_TP[key] = pad_avoiding(building.flyable(cfg.wall_margin), starts, k, 0.9 * cfg.min_separation)
    return _PAD_TP[key]


def _home_leg(tp: TransitPlanner, a: XY, home: XY) -> List[XY]:
    if math.dist(a, home) < 1e-6:
        return [tuple(a)]
    path = tp.path(tuple(a), tuple(home))
    out = [tuple(path[0])]
    for q in path[1:]:
        if math.dist(q, out[-1]) > 1e-6:
            out.append(tuple(q))
    return out


def score_mission(m: Mission) -> float:
    """Coverage in the mission window, minus a small makespan term (tie-break once
    the window is saturated) and a penalty for plans that leave gaps forever."""
    c = m.config
    final = float(m.coverage.curve[-1])
    return (m.coverage.coverage_at(c.horizon) - c.makespan_weight * m.makespan
            - c.completeness_weight * max(0.0, c.completeness_target - final))


@dataclass
class OptimizationResult:
    best: Mission
    history: object  # BOHistory
    optimizer: BayesianOptimizer
    elapsed_s: float


def optimize_mission(building: Building, starts: Sequence[XY], camera: Camera = None, kin: KinematicModel = None,
                     base: PlannerConfig = None, n_iter: int = 25, n_init: int = 5, seed: int = 0,
                     overlap_range=(0.0, 0.25), heading_mode: str = "edges", margin_range=(0.6, 1.5),
                     callback: Optional[Callable] = None) -> OptimizationResult:
    """Bayesian optimisation of the sweep heading, lane overlap and lane
    splitting (same 25-iteration, 5-initial-point budget as the thesis).

    ``heading_mode="edges"`` (default) restricts the heading to the building's
    wall directions (a categorical BO dimension); ``"continuous"`` searches
    0-180 deg on a periodic kernel."""
    camera = camera or Camera()
    kin = kin or KinematicModel()
    base = base or PlannerConfig()
    ev = CoverageEvaluator(building, camera, base.resolution)
    if heading_mode == "edges":
        headings = building.edge_headings()
        hdim = Dim("heading", -0.5, len(headings) - 0.5)
        to_heading = lambda v: headings[int(min(len(headings) - 1, max(0, round(v))))]
        from_heading = lambda h: float(min(range(len(headings)), key=lambda i: min(abs(headings[i] - h), 180 - abs(headings[i] - h))))
    else:
        hdim = Dim("heading", 0.0, 180.0, periodic=True)
        to_heading = lambda v: float(v) % 180.0
        from_heading = lambda h: h
    dims = [hdim, Dim("overlap", *overlap_range), Dim("lane_splits", 0.5, 3.49)]
    if margin_range is not None:
        # wall margin trades lane length (coverage rate) against the strip left unseen at the walls
        dims.append(Dim("wall_margin", *margin_range))
    n_layouts = len(region_layouts(building))
    if n_layouts > 1:
        dims.append(Dim("layout", -0.5, n_layouts - 0.5))
    mid_margin = min(max(base.wall_margin, margin_range[0]), margin_range[1]) if margin_range else None
    # seed the design with the two axis-aligned sweeps, the natural first guesses
    init = [[from_heading(0.0), 0.05, 1.0], [from_heading(90.0), 0.05, 1.0]]
    if margin_range is not None:
        init = [x + [mid_margin] for x in init]
    if n_layouts > 1:
        init = [x + [0.0] for x in init] + [init[0] + [float(i)] for i in range(1, n_layouts)][:3]
    bo = BayesianOptimizer(dims, seed=seed, n_init=n_init, initial_points=init)
    t0 = time.time()

    def cfg_of(x):
        extra = {"wall_margin": float(x[3])} if margin_range is not None else {}
        if n_layouts > 1:
            extra["layout"] = int(min(n_layouts - 1, max(0, round(x[-1]))))
        return PlannerConfig(**{**asdict(base), "heading_deg": to_heading(x[0]), "overlap": float(x[1]),
                                "lane_splits": max(1, int(round(x[2]))), **extra})

    def f(x):
        cfg = cfg_of(x)
        m = plan_mission(building, starts, camera, kin, cfg, evaluate=True, evaluator=ev,
                         transit=_transit(cfg.wall_margin))
        s = score_mission(m)
        return s, {"heading_deg": cfg.heading_deg, "wall_margin": cfg.wall_margin, "layout": cfg.layout,
                   "cell_headings": m.meta.get("cell_headings_deg"), "coverage": m.coverage.coverage_at(base.horizon),
                   "makespan": m.makespan, "final_coverage": float(m.coverage.curve[-1]),
                   "n_lanes": len(m.lanes), "distance": m.metrics()["total_distance_m"]}

    _tp_cache: Dict[float, TransitPlanner] = {}

    def _transit(margin: float) -> TransitPlanner:
        key = round(margin, 3)
        if key not in _tp_cache:
            _tp_cache[key] = TransitPlanner(building.flyable(margin))
        return _tp_cache[key]

    hist = bo.run(f, n_iter, callback)
    best_cfg = cfg_of(hist.X[hist.best_index])
    best = plan_mission(building, starts, camera, kin, best_cfg, evaluate=True)
    best.meta["bo_best_score"] = hist.y[hist.best_index]
    best.meta["heading_mode"] = heading_mode
    return OptimizationResult(best, hist, bo, time.time() - t0)


def recommend_swarm_size(building: Building, formation: str = "corner", n_max: int = 8,
                         target_coverage: float = 95.0, camera: Camera = None, kin: KinematicModel = None,
                         config: PlannerConfig = None, min_gain_pct: float = 5.0):
    """Thesis future work #1: plan for 1..n_max drones and recommend the smallest
    swarm that reaches ``target_coverage`` within the horizon, or else the size
    after which an extra drone adds less than ``min_gain_pct`` points."""
    from .formations import start_positions
    cfg = config or PlannerConfig()
    rows = []
    for n in range(1, n_max + 1):
        st = start_positions(building, n, formation)
        m = plan_mission(building, st, camera, kin, cfg, eval_horizon=cfg.horizon)
        cov = m.coverage.coverage_at(cfg.horizon)
        rows.append({"n_drones": n, "coverage_pct": cov, "makespan_s": m.makespan,
                     "coverage_per_drone": cov / n})
    rec = None
    for r in rows:
        if r["coverage_pct"] >= target_coverage:
            rec = r["n_drones"]
            break
    if rec is None:
        rec = rows[-1]["n_drones"]
        for a, b in zip(rows[:-1], rows[1:]):
            if b["coverage_pct"] - a["coverage_pct"] < min_gain_pct:
                rec = a["n_drones"]
                break
    return rec, rows
