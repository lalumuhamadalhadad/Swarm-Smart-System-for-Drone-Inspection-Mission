"""Min-max multi-drone lane allocation and routing.

Each drone flies a sequence of lanes; for a fixed order, the best direction of
every lane is found exactly by dynamic programming (two states per lane) using
true flight time = distance / speed + turn losses (thesis future work #8).

1. Construction: lanes in boustrophedon order are split into contiguous
   blocks, one per drone, by an exact partition DP that minimises the
   *makespan* (finish time of the slowest drone). All drone-to-block orders are
   tried for small swarms (Hungarian-like exhaustive), two otherwise.
2. Improvement: local search with inter-route relocate / swap and intra-route
   2-opt / or-opt moves, accepting moves that lower (makespan, total time).
"""
from __future__ import annotations

import itertools
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from .decomposition import Lane
from .kinematics import KinematicModel
from .transit import TransitPlanner

XY = Tuple[float, float]
INF = float("inf")


def _unit(a: XY, b: XY):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy)
    return (dx / d, dy / d) if d > 1e-9 else None


def _angle(u, v) -> float:
    if u is None or v is None:
        return 0.0
    c = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))
    return math.acos(c)


class RouteCost:
    """Memoised time costs between lane ends."""

    def __init__(self, lanes: Sequence[Lane], starts: Sequence[XY], kin: KinematicModel, transit: TransitPlanner,
                 time_scale: Optional[Sequence[float]] = None):
        self.lanes = lanes
        self.starts = [tuple(s) for s in starts]
        # per-drone multiplier on flight time (> 1 for a drone that is slower than
        # nominal, e.g. degraded motor or headwind, estimated during execution)
        self.scale = list(time_scale) if time_scale is not None else [1.0] * len(self.starts)
        self.kin = kin
        self.tp = transit
        self._pair: Dict[Tuple[int, int, int, int], float] = {}
        self._start: Dict[Tuple[int, int, int], float] = {}

    def ends(self, i: int, d: int) -> Tuple[XY, XY]:
        ln = self.lanes[i]
        return (ln.a, ln.b) if d == 0 else (ln.b, ln.a)

    def lane_dir(self, i: int, d: int):
        e, x = self.ends(i, d)
        return _unit(e, x)

    def _leg(self, p_from: XY, dir_in, p_to: XY, dir_out) -> float:
        """Time from p_from (arriving with heading dir_in) to p_to (then leaving
        with heading dir_out), including all turn losses along the way."""
        path = self.tp.path(p_from, p_to)
        t, prev = 0.0, dir_in
        for a, b in zip(path[:-1], path[1:]):
            u = _unit(a, b)
            if u is None:
                continue
            t += math.dist(a, b) / self.kin.speed + self.kin.turn_loss(_angle(prev, u))
            prev = u
        t += self.kin.turn_loss(_angle(prev, dir_out))
        return t

    def pair(self, i: int, di: int, j: int, dj: int) -> float:
        key = (i, di, j, dj)
        v = self._pair.get(key)
        if v is None:
            _, xi = self.ends(i, di)
            ej, _ = self.ends(j, dj)
            v = self._leg(xi, self.lane_dir(i, di), ej, self.lane_dir(j, dj)) + self.lanes[j].length / self.kin.speed
            self._pair[key] = v
        return v

    def start(self, k: int, j: int, dj: int) -> float:
        key = (k, j, dj)
        v = self._start.get(key)
        if v is None:
            ej, _ = self.ends(j, dj)
            v = self._leg(self.starts[k], None, ej, self.lane_dir(j, dj)) + self.lanes[j].length / self.kin.speed
            v += self.kin.speed / self.kin.accel
            self._start[key] = v
        return v

    def route(self, k: int, order: Sequence[int]) -> Tuple[float, List[int]]:
        """Exact best directions for a fixed lane order (DP). Returns (time, dirs)."""
        if not order:
            return 0.0, []
        c = [self.start(k, order[0], 0), self.start(k, order[0], 1)]
        back = []
        for p in range(1, len(order)):
            i, j = order[p - 1], order[p]
            nc, bk = [INF, INF], [0, 0]
            for dj in (0, 1):
                for di in (0, 1):
                    v = c[di] + self.pair(i, di, j, dj)
                    if v < nc[dj]:
                        nc[dj], bk[dj] = v, di
            c = nc
            back.append(bk)
        d = 0 if c[0] <= c[1] else 1
        best = c[d] * self.scale[k]
        dirs = [d]
        for bk in reversed(back):
            d = bk[d]
            dirs.append(d)
        return best, dirs[::-1]

    def polyline(self, k: int, order: Sequence[int], dirs: Sequence[int]) -> List[XY]:
        pts: List[XY] = [self.starts[k]]
        for i, d in zip(order, dirs):
            e, x = self.ends(i, d)
            pts += self.tp.path(pts[-1], e)[1:]
            if math.dist(pts[-1], x) > 1e-9:
                pts.append(x)
        return pts


def _block_costs(rc: RouteCost, seq: List[int], k: int) -> List[List[float]]:
    """C[i][j]: best time for drone k to fly seq[i:j] in that order."""
    n = len(seq)
    Ck = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        c = [rc.start(k, seq[i], 0), rc.start(k, seq[i], 1)]
        Ck[i][i + 1] = min(c)
        for j in range(i + 1, n):
            a, b = seq[j - 1], seq[j]
            c = [min(c[0] + rc.pair(a, 0, b, dj), c[1] + rc.pair(a, 1, b, dj)) for dj in (0, 1)]
            Ck[i][j + 1] = min(c)
    sc = rc.scale[k]
    if sc != 1.0:
        Ck = [[v * sc for v in row] for row in Ck]
    return Ck


def _contiguous_partition(C: Dict[int, List[List[float]]], seq: List[int], drone_order: Sequence[int]
                          ) -> Tuple[float, List[List[int]]]:
    """Exact min-max split of ``seq`` into len(drone_order) contiguous (possibly
    empty) blocks, block m flown by drone drone_order[m]."""
    n, K = len(seq), len(drone_order)
    F = [[INF] * (n + 1) for _ in range(K + 1)]
    arg = [[0] * (n + 1) for _ in range(K + 1)]
    F[0][0] = 0.0
    for m in range(1, K + 1):
        Cm = C[drone_order[m - 1]]
        Fp = F[m - 1]
        for j in range(n + 1):
            best, bi = INF, 0
            for i in range(j + 1):
                if Fp[i] >= best:
                    continue
                v = Fp[i] if Fp[i] > Cm[i][j] else Cm[i][j]
                if v < best:
                    best, bi = v, i
            F[m][j], arg[m][j] = best, bi
    blocks, j = [], n
    for m in range(K, 0, -1):
        i = arg[m][j]
        blocks.append(seq[i:j])
        j = i
    blocks = blocks[::-1]
    routes = [[] for _ in range(K)]
    for m, k in enumerate(drone_order):
        routes[k] = blocks[m]
    return F[K][n], routes


class Solution:
    def __init__(self, rc: RouteCost, routes: List[List[int]]):
        self.rc = rc
        self.routes = [list(r) for r in routes]
        self.costs = [rc.route(k, r)[0] for k, r in enumerate(self.routes)]

    @property
    def makespan(self) -> float:
        return max(self.costs) if self.costs else 0.0

    @property
    def total(self) -> float:
        return sum(self.costs)

    def key(self):
        return (round(self.makespan, 6), round(self.total, 6))


def _better(new_costs: List[float], old_costs: List[float], eps: float = 1e-6) -> bool:
    nm, om = max(new_costs), max(old_costs)
    if nm < om - eps:
        return True
    return abs(nm - om) <= eps and sum(new_costs) < sum(old_costs) - eps


def local_search(sol: Solution, max_rounds: int = 200, rng: Optional[random.Random] = None) -> Solution:
    rc = sol.rc
    K = len(sol.routes)
    for _ in range(max_rounds):
        improved = False
        order = sorted(range(K), key=lambda k: -sol.costs[k])
        # inter-route relocate (from heavy routes first)
        for r in order:
            if improved:
                break
            for pos in range(len(sol.routes[r])):
                lane = sol.routes[r][pos]
                rem = sol.routes[r][:pos] + sol.routes[r][pos + 1:]
                cr = rc.route(r, rem)[0]
                for q in range(K):
                    if q == r:
                        continue
                    for ins in range(len(sol.routes[q]) + 1):
                        newq = sol.routes[q][:ins] + [lane] + sol.routes[q][ins:]
                        cq = rc.route(q, newq)[0]
                        nc = list(sol.costs)
                        nc[r], nc[q] = cr, cq
                        if _better(nc, sol.costs):
                            sol.routes[r], sol.routes[q] = rem, newq
                            sol.costs = nc
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
        if improved:
            continue
        # inter-route swap
        for r, q in itertools.combinations(range(K), 2):
            if improved:
                break
            for a in range(len(sol.routes[r])):
                for b in range(len(sol.routes[q])):
                    nr, nq = list(sol.routes[r]), list(sol.routes[q])
                    nr[a], nq[b] = nq[b], nr[a]
                    nc = list(sol.costs)
                    nc[r], nc[q] = rc.route(r, nr)[0], rc.route(q, nq)[0]
                    if _better(nc, sol.costs):
                        sol.routes[r], sol.routes[q], sol.costs = nr, nq, nc
                        improved = True
                        break
                if improved:
                    break
        if improved:
            continue
        # intra-route 2-opt and or-opt
        for r in order:
            route = sol.routes[r]
            m = len(route)
            best_c, best_route = sol.costs[r], None
            for i in range(m - 1):
                for j in range(i + 1, m):
                    cand = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                    c = rc.route(r, cand)[0]
                    if c < best_c - 1e-6:
                        best_c, best_route = c, cand
            for i in range(m):
                for L in (1, 2, 3):
                    if i + L > m:
                        break
                    seg, rest = route[i:i + L], route[:i] + route[i + L:]
                    for ins in range(len(rest) + 1):
                        if ins == i:
                            continue
                        cand = rest[:ins] + seg + rest[ins:]
                        c = rc.route(r, cand)[0]
                        if c < best_c - 1e-6:
                            best_c, best_route = c, cand
            if best_route is not None:
                nc = list(sol.costs)
                nc[r] = best_c
                sol.routes[r], sol.costs = best_route, nc
                improved = True
                break
        if not improved:
            break
    return sol


def allocate(lanes: Sequence[Lane], starts: Sequence[XY], kin: KinematicModel, transit: TransitPlanner,
             improve: bool = True, exhaustive_orders_upto: int = 5,
             time_scale: Optional[Sequence[float]] = None) -> Tuple[Solution, RouteCost]:
    rc = RouteCost(lanes, starts, kin, transit, time_scale)
    K = len(starts)
    # boustrophedon order: rows in sequence, pieces within a row snaking left/right
    seq_fwd = sorted(range(len(lanes)), key=lambda i: (lanes[i].row, lanes[i].col if lanes[i].row % 2 == 0 else -lanes[i].col))
    seqs = [seq_fwd, seq_fwd[::-1]]
    if K <= exhaustive_orders_upto:
        orders = list(itertools.permutations(range(K)))
    else:
        orders = [tuple(range(K)), tuple(range(K))[::-1]]
    best: Optional[Tuple[float, List[List[int]]]] = None
    for seq in seqs:
        C = {k: _block_costs(rc, seq, k) for k in range(K)}
        for od in orders:
            ms, routes = _contiguous_partition(C, seq, od)
            if best is None or ms < best[0] - 1e-9:
                best = (ms, routes)
    sol = Solution(rc, best[1])
    if improve:
        sol = local_search(sol)
    return sol, rc
