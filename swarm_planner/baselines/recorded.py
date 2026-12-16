"""Waypoint sets recorded in MainSim.py / MainSimTakeEnvy.py (outputs of the
thesis optimizer that were pasted into the simulator)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from .legacy_loader import REPO_ROOT


def recorded_waypoints(sim_file: str = "MainSim.py", mode: str = "TWO_DRONE", altitude: float = 2.0) -> Dict:
    text = (REPO_ROOT / sim_file).read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'waypoint_mode == "%s":(.*?)(?:\n    elif waypoint_mode ==|\n    else:)' % re.escape(mode), text, re.S)
    if not m:
        raise KeyError(mode)
    body = m.group(1)
    w = float(re.search(r"BUILDING_SIZE_WIDTH\s*=\s*([\d.]+)", body).group(1))
    h = float(re.search(r"BUILDING_SIZE_HEIGHT\s*=\s*([\d.]+)", body).group(1))
    hdr = re.search(r"# Drones: (\d+) \| Grid: (\d+)x(\d+) \| Formation: (\w+)", body)
    start = body.index("WAYPOINTS = [")
    depth, i = 0, start + len("WAYPOINTS = ")
    for j in range(i, len(body)):
        if body[j] == "[":
            depth += 1
        elif body[j] == "]":
            depth -= 1
            if depth == 0:
                break
    expr = body[i:j + 1]
    arrs = eval(expr, {"np": np, "array": np.array, "ALTITUDE": altitude})
    wps = [[(float(r[0]), float(r[1])) for r in np.asarray(a)] for a in arrs]
    return {"width": w, "height": h, "waypoints": wps,
            "grid": (int(hdr.group(2)), int(hdr.group(3))) if hdr else None,
            "formation": hdr.group(4) if hdr else None}
