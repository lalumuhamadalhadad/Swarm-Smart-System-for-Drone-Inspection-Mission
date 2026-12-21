"""Simulation conditions: aerodynamics, wind, sensor noise, battery, camera model.

Presets
-------
``ideal``   the earlier setup: rigid-body physics only, perfect state, ideal footprint.
``indoor``  drag + ground effect + downwash, light draughts (0.5 m/s mean, 0.3 m/s gusts),
            indoor positioning noise (UWB-like, 5 cm), IMU noise, battery drain, ray-cast camera.
``windy``   as ``indoor`` with 2 m/s mean wind and 0.8 m/s gusts (open hangar doors).

Every random element is drawn from one seeded generator, so a run is reproducible
from (mission, conditions, seed).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Conditions:
    physics: str = "full"              # "ideal": PyBullet rigid body only; "full": + drag, ground effect, downwash
    wind_mean: float = 0.5             # m/s, mean horizontal wind (random direction per seed)
    wind_gust_sigma: float = 0.3       # m/s, std of the gust component (per axis)
    wind_gust_tau: float = 2.0         # s, gust correlation time (first-order Gauss-Markov)
    body_cda: float = 0.004            # m^2, drag coefficient x frontal area of the airframe (quadratic
                                       # drag; the rotor-drag term of gym-pybullet-drones alone is too weak)
    pos_noise: float = 0.05            # m, white noise on the position estimate
    pos_bias_walk: float = 0.01        # m/sqrt(s), random-walk drift of the position estimate (capped)
    pos_bias_max: float = 0.15         # m
    vel_noise: float = 0.05            # m/s
    att_noise_deg: float = 0.5         # deg, attitude estimate noise
    gyro_noise: float = 0.02           # rad/s
    battery: bool = True
    battery_capacity_j: float = 3330.0  # Crazyflie 2.x: 250 mAh x 3.7 V
    hover_power_w: float = 7.9         # calibrates the power model to the ~7 min hover endurance
    rtl_fraction: float = 0.15         # return to launch below this state of charge
    initial_charge: Dict[int, float] = field(default_factory=dict)  # drone -> fraction (default 1.0)
    camera: str = "raycast"            # "raycast": body-fixed camera, true attitude, occlusion; "ideal": swept footprint
    seed: int = 0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["initial_charge"] = {str(k): v for k, v in self.initial_charge.items()}
        return d


PRESETS = {
    "ideal": Conditions(physics="ideal", wind_mean=0.0, wind_gust_sigma=0.0, pos_noise=0.0, pos_bias_walk=0.0,
                        vel_noise=0.0, att_noise_deg=0.0, gyro_noise=0.0, battery=False, camera="ideal"),
    "indoor": Conditions(),
    "windy": Conditions(wind_mean=2.0, wind_gust_sigma=0.8),
}


def conditions(preset: str = "indoor", **overrides) -> Conditions:
    return replace(PRESETS[preset], **overrides)


class Wind:
    """Uniform wind field: constant mean + first-order Gauss-Markov gusts (a
    simplified Dryden model) per horizontal axis, small vertical gusts."""

    def __init__(self, c: Conditions, rng: np.random.Generator):
        ang = rng.uniform(0, 2 * math.pi)
        self.mean = np.array([math.cos(ang), math.sin(ang), 0.0]) * c.wind_mean
        self.sigma = np.array([c.wind_gust_sigma, c.wind_gust_sigma, 0.3 * c.wind_gust_sigma])
        self.tau = c.wind_gust_tau
        self.g = rng.normal(0, 1, 3) * self.sigma
        self.rng = rng

    def step(self, dt: float) -> np.ndarray:
        if self.sigma.any():
            a = math.exp(-dt / self.tau)
            self.g = a * self.g + math.sqrt(1 - a * a) * self.sigma * self.rng.normal(0, 1, 3)
        return self.mean + self.g


class StateEstimator:
    """Noisy state estimate fed to the controller: position (white + slow drift),
    velocity, attitude and angular rate noise. Gym state layout:
    pos 0:3, quat 3:7, rpy 7:10, vel 10:13, ang_vel 13:16."""

    def __init__(self, c: Conditions, n: int, rng: np.random.Generator):
        self.c, self.rng = c, rng
        self.bias = np.zeros((n, 3))

    def __call__(self, k: int, state: np.ndarray, dt: float) -> np.ndarray:
        c = self.c
        if not (c.pos_noise or c.pos_bias_walk or c.vel_noise or c.att_noise_deg or c.gyro_noise):
            return state
        import pybullet as p
        s = np.array(state, dtype=float)
        b = self.bias[k]
        b[:2] += self.rng.normal(0, c.pos_bias_walk * math.sqrt(dt), 2)
        np.clip(b, -c.pos_bias_max, c.pos_bias_max, out=b)
        s[0:3] += b + self.rng.normal(0, c.pos_noise, 3) * np.array([1, 1, 0.5])
        s[10:13] += self.rng.normal(0, c.vel_noise, 3)
        if c.att_noise_deg:
            rpy = s[7:10] + self.rng.normal(0, math.radians(c.att_noise_deg), 3)
            s[7:10] = rpy
            s[3:7] = p.getQuaternionFromEuler(rpy.tolist())
        s[13:16] += self.rng.normal(0, c.gyro_noise, 3)
        return s


class Battery:
    """Energy bookkeeping from rotor thrust with momentum theory,
    P = sum_i T_i^1.5 / sqrt(2 rho A) / eta + P_avionics, with the overall
    efficiency eta set so that hover draws ``hover_power_w``."""

    RHO = 1.225
    AVIONICS_W = 0.5

    def __init__(self, c: Conditions, n: int, kf: float, prop_radius: float, mass: float, g: float = 9.81):
        self.c = c
        self.area = math.pi * prop_radius ** 2
        self.kf = kf
        t_hover = mass * g / 4
        p_ideal = 4 * t_hover ** 1.5 / math.sqrt(2 * self.RHO * self.area)
        self.eta = p_ideal / max(c.hover_power_w - self.AVIONICS_W, 1e-3)
        self.energy = np.array([c.battery_capacity_j * float(c.initial_charge.get(k, 1.0)) for k in range(n)])
        self.used = np.zeros(n)

    def power(self, rpm: np.ndarray) -> float:
        t = self.kf * np.square(rpm)
        return float(np.sum(t ** 1.5) / math.sqrt(2 * self.RHO * self.area) / self.eta + self.AVIONICS_W)

    def step(self, k: int, rpm: np.ndarray, dt: float, flying: bool) -> None:
        if not flying:
            return
        e = self.power(rpm) * dt
        self.energy[k] = max(0.0, self.energy[k] - e)
        self.used[k] += e

    def charge(self, k: int) -> float:
        return self.energy[k] / self.c.battery_capacity_j


class RayCastCamera:
    """Body-fixed nadir camera. The footprint is the projection of the four
    frustum corners with the drone's true attitude (so tilt during acceleration
    and yaw errors move it), and a floor cell counts as seen only if the line of
    sight from the camera to the cell is not blocked by a wall, a column or
    another drone (PyBullet ray test)."""

    def __init__(self, ev, camera, client: int, drone_ids: Sequence[int], blockers_2d, camera_offset: float = 0.03):
        self.ev = ev
        self.client = client
        self.drone_ids = list(drone_ids)
        self.ta = math.tan(camera.vfov / 2)    # along body x (direction of travel)
        self.tc = math.tan(camera.hfov / 2)    # across, body y
        self.offset = camera_offset
        self.blockers = blockers_2d            # shapely geometry of walls/columns (2-D), for the fast path
        xs = ev.x0 + (np.arange(ev.nx) + 0.5) * ev.res
        ys = ev.y0 + (np.arange(ev.ny) + 0.5) * ev.res
        self.xs, self.ys = xs, ys
        self.rays = 0

    def footprint(self, pos: np.ndarray, quat) -> Optional[np.ndarray]:
        import pybullet as p
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        cam = pos - R @ np.array([0, 0, self.offset])
        corners = []
        for sa, sc in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            d = R @ np.array([sa * self.ta, sc * self.tc, -1.0])
            if d[2] > -1e-3:
                return None  # looking at the horizon: no usable image
            s = -cam[2] / d[2]
            corners.append(cam[:2] + s * d[:2])
        return np.array(corners), cam

    def visible_cells(self, pos: np.ndarray, quat, exclude_id: int):
        """(iy, ix) index arrays of floor cells imaged from this pose."""
        fp = self.footprint(np.asarray(pos, float), quat)
        if fp is None:
            return None
        quad, cam = fp
        ev = self.ev
        x_lo = max(0, int(math.floor((quad[:, 0].min() - ev.x0) / ev.res)))
        x_hi = min(ev.nx, int(math.ceil((quad[:, 0].max() - ev.x0) / ev.res)) + 1)
        y_lo = max(0, int(math.floor((quad[:, 1].min() - ev.y0) / ev.res)))
        y_hi = min(ev.ny, int(math.ceil((quad[:, 1].max() - ev.y0) / ev.res)) + 1)
        if x_lo >= x_hi or y_lo >= y_hi:
            return None
        X, Y = np.meshgrid(self.xs[x_lo:x_hi], self.ys[y_lo:y_hi])
        inside = np.ones(X.shape, bool)
        sgn = None
        for i in range(4):  # convex quad: same side of every edge
            a, b = quad[i], quad[(i + 1) % 4]
            cr = (b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])
            if sgn is None:
                sgn = 1.0 if np.sum(cr > 0) >= np.sum(cr < 0) else -1.0
            inside &= cr * sgn >= 0
        inside &= ev.mask[y_lo:y_hi, x_lo:x_hi]
        iy, ix = np.nonzero(inside)
        if len(iy) == 0:
            return None
        iy, ix = iy + y_lo, ix + x_lo
        if self._needs_rays(quad, cam):
            iy, ix = self._occlusion(cam, iy, ix, exclude_id)
        return iy, ix

    def _needs_rays(self, quad, cam) -> bool:
        if self.blockers is None:
            return False
        from shapely.geometry import MultiPoint
        hull = MultiPoint([tuple(q) for q in quad] + [tuple(cam[:2])]).convex_hull
        return hull.intersects(self.blockers)

    def _occlusion(self, cam, iy, ix, exclude_id):
        import pybullet as p
        tx = self.xs[ix]
        ty = self.ys[iy]
        n = len(tx)
        starts = np.tile(cam, (n, 1))
        ends = np.stack([tx, ty, np.full(n, 0.01)], axis=1)
        keep = np.ones(n, bool)
        for s in range(0, n, 8000):
            res = p.rayTestBatch(starts[s:s + 8000].tolist(), ends[s:s + 8000].tolist(), physicsClientId=self.client)
            for j, r in enumerate(res):
                uid, frac = r[0], r[2]
                if uid >= 0 and uid != exclude_id and frac < 0.999:
                    keep[s + j] = False
        self.rays += n
        return iy[keep], ix[keep]
