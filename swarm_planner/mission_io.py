"""Mission file (JSON) shared by optimizer, dashboard and PyBullet simulation."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from .geometry import Building

SCHEMA_VERSION = 1


def mission_to_dict(m) -> Dict:
    alt = m.camera.altitude
    return {
        "schema_version": SCHEMA_VERSION,
        "method": m.method,
        "building": m.building.to_dict(),
        "altitude_m": alt,
        "speed_mps": m.kin.speed,
        "camera": asdict(m.camera),
        "planner": asdict(m.config),
        "drones": [
            {"id": k, "start": list(m.starts[k]), "start_delay_s": m.delays[k],
             "planned_time_s": m.drone_times[k],
             "work_end_index": (m.meta.get("work_end_index") or [None] * len(m.waypoints))[k],
             "waypoints": [[round(x, 3), round(y, 3), alt] for x, y in wps]}
            for k, wps in enumerate(m.waypoints)
        ],
        "lanes": [[list(l.a), list(l.b), l.row, l.col] for l in m.lanes],
        "metrics": {k: (v if not isinstance(v, float) or v == v and abs(v) != float("inf") else None)
                    for k, v in m.metrics().items()},
        "meta": m.meta,
    }


def save_mission(m, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mission_to_dict(m), indent=2))
    return path


def load_mission(path) -> Dict:
    d = json.loads(Path(path).read_text())
    d["building_obj"] = Building.from_dict(d["building"])
    from .decomposition import Lane
    d["lane_objs"] = [Lane(tuple(a), tuple(b), int(r), int(c)) for a, b, r, c in d.get("lanes", [])]
    return d


def paths_to_mission_dict(building, waypoints, method: str, altitude: float = 2.0, speed: float = 1.0,
                          delays=None, metrics=None) -> Dict:
    """Mission dict for externally produced paths (thesis optimizer, manual baseline)."""
    delays = delays or [0.0] * len(waypoints)
    return {
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "building": building.to_dict(),
        "altitude_m": altitude,
        "speed_mps": speed,
        "drones": [{"id": k, "start": list(w[0]), "start_delay_s": delays[k],
                    "waypoints": [[round(x, 3), round(y, 3), altitude] for x, y in w]}
                   for k, w in enumerate(waypoints)],
        "metrics": metrics or {},
        "meta": {},
    }
