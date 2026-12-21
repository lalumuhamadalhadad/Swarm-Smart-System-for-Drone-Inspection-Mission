"""Swarm inspection optimizer dashboard (replaces the Tkinter optimizer GUI).

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarm_planner import (Camera, CoverageEvaluator, KinematicModel, PlannerConfig, l_shape, octagon,  # noqa: E402
                           rectangle, u_shape)
from swarm_planner.execution import Disturbance, ReplanPolicy, execute_mission  # noqa: E402
from swarm_planner.formations import FORMATIONS, start_positions  # noqa: E402
from swarm_planner.kinematics import path_length  # noqa: E402
from swarm_planner.mission_io import mission_to_dict  # noqa: E402
from swarm_planner.planner import optimize_mission, recommend_swarm_size  # noqa: E402

st.set_page_config(page_title="Swarm inspection optimizer", layout="wide")

PALETTE = ["#2a6fdb", "#e07b39", "#2e9e6b", "#b0428c", "#7a5cd6", "#c9a227", "#3aa6b9", "#d64545"]
METHOD_COLORS = {"manual_baseline": "#9e9e9e", "thesis_optimizer": "#e07b39", "swarm_planner": "#2a6fdb"}

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Mission")
    shape = st.selectbox("Building", ["rectangle", "octagon", "L-shape", "U-shape"])
    if shape == "rectangle":
        w = st.number_input("Width (m)", 5.0, 200.0, 50.0, 1.0)
        h = st.number_input("Height (m)", 5.0, 200.0, 20.0, 1.0)
        building = rectangle(w, h)
    elif shape == "octagon":
        r = st.number_input("Circumradius (m)", 3.0, 100.0, 16.75, 0.25,
                            help="The thesis simulator used building size 33.5 m, i.e. R = 16.75 m.")
        building = octagon(r)
    elif shape == "L-shape":
        building = l_shape()
    else:
        building = u_shape()
    cols_txt = st.text_input("Internal columns (x,y; x,y ...)", "", help="e.g. '0,0; 10,3' adds 1 m square columns")
    if cols_txt.strip():
        try:
            pts = [tuple(float(v) for v in p.split(",")) for p in cols_txt.split(";") if p.strip()]
            building = building.with_columns(pts, 1.0)
        except ValueError:
            st.warning("Could not parse columns")
    n_drones = st.slider("Drones", 1, 8, 4)
    formation = st.selectbox("Start formation", FORMATIONS, index=0)
    horizon = st.number_input("Mission window (s)", 10.0, 1000.0, 100.0, 10.0)
    with st.expander("Flight and camera"):
        altitude = st.number_input("Altitude (m)", 0.5, 10.0, 2.0, 0.5)
        speed = st.number_input("Speed (m/s)", 0.2, 5.0, 1.0, 0.1)
        accel = st.number_input("Effective accel (m/s²)", 0.1, 5.0, 0.5, 0.1, help="sets the time lost per turn")
        footprint = st.selectbox("Footprint model", ["yaw", "axis"],
                                 help="yaw: camera turns with the drone (physical). axis: the thesis tracker.")
    with st.expander("Optimizer"):
        n_iter = st.slider("BO iterations", 5, 60, 25)
        seed = st.number_input("Seed", 0, 10_000, 0)
        compare = st.checkbox("Also run thesis optimizer + manual baseline", value=False,
                              help="Runs the original thesis code (slower).")
    run = st.button("Optimize", type="primary", width="stretch")

cam = Camera(altitude=altitude, footprint_mode=footprint)
kin = KinematicModel(speed=speed, accel=accel)
starts = start_positions(building, n_drones, formation)
key = json.dumps([building.to_dict(), n_drones, formation, altitude, speed, accel, footprint, horizon, n_iter, seed])


# ----------------------------------------------------------------------------- run
def run_all():
    prog = st.progress(0.0, text="Bayesian optimisation")
    live = st.empty()

    def cb(bo):
        k = len(bo.hist.y)
        prog.progress(min(k / n_iter, 1.0), text=f"BO iteration {k}/{n_iter}: score {bo.hist.y[-1]:.2f} "
                                                 f"(best {max(bo.hist.y):.2f})")
        live.line_chart(pd.DataFrame({"score": bo.hist.y, "best so far": np.maximum.accumulate(bo.hist.y)}),
                        height=180)

    res = optimize_mission(building, starts, cam, kin, PlannerConfig(horizon=horizon), n_iter=n_iter, seed=int(seed),
                           callback=cb)
    out = {"opt": res, "baselines": {}}
    if compare:
        from swarm_planner.baselines.manual_lawnmower import manual_lawnmower
        out["baselines"]["manual_baseline"] = {"waypoints": manual_lawnmower(building, starts, cam), "delays": None}
        if building.legacy_shape is not None and not building.obstacles:
            prog.progress(1.0, text="Running the thesis optimizer (original code, 25 BO iterations)...")
            from swarm_planner.baselines.thesis_optimizer import run_thesis_optimizer
            sh, lw, lh = building.legacy_shape
            th = run_thesis_optimizer(sh, lw, lh, n_drones, formation, altitude=altitude)
            out["baselines"]["thesis_optimizer"] = {"waypoints": th["waypoints"], "delays": None,
                                                     "history": th["history"], "best": th["best"]}
    prog.empty()
    live.empty()
    return out


if run:
    st.session_state["result"] = run_all()
    st.session_state["key"] = key
    st.session_state.pop("resilience", None)
    st.session_state.pop("pybullet", None)

st.title("Drone swarm inspection optimizer")
if "result" not in st.session_state:
    st.info("Set the mission on the left and press **Optimize**.")
    st.stop()
if st.session_state.get("key") != key:
    st.warning("Inputs changed since the last run. Press **Optimize** to refresh.")

R = st.session_state["result"]
opt = R["opt"]
m = opt.best
LONG = max(horizon, m.makespan + 5)
ev = CoverageEvaluator(m.building, m.camera, 0.2)
cov = ev.evaluate(m.waypoints, m.kin, max(LONG, 400.0), m.delays)
base_cov = {name: ev.evaluate(b["waypoints"], m.kin, max(LONG, 400.0), b["delays"]) for name, b in R["baselines"].items()}

# ----------------------------------------------------------------------------- KPIs
mt = m.metrics()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(f"Coverage @ {horizon:g} s", f"{cov.coverage_at(horizon):.1f} %",
          delta=(f"{cov.coverage_at(horizon) - base_cov['thesis_optimizer'].coverage_at(horizon):+.1f} pts vs thesis"
                 if "thesis_optimizer" in base_cov else None))
c2.metric("Time to 95 %", "never" if math.isinf(cov.time_to(95)) else f"{cov.time_to(95):.0f} s")
c3.metric("Makespan", f"{m.makespan:.0f} s")
c4.metric("Total distance", f"{mt['total_distance_m']:.0f} m")
c5.metric("Min separation", f"{cov.min_separation:.2f} m")
lay = (f"{len(m.meta['cell_headings_deg'])} cells with headings "
       + ", ".join(f"{h:g}°" for h in m.meta["cell_headings_deg"])) if m.meta.get("cell_headings_deg") \
    else f"sweep heading {m.config.heading_deg:.1f}°"
st.caption(f"Best plan: {lay}, lane overlap {m.config.overlap:.3f}, lane splits {m.config.lane_splits}, "
           f"wall margin {m.config.wall_margin:.2f} m, {len(m.lanes)} lanes. "
           f"BO: {len(opt.history.y)} evaluations in {opt.elapsed_s:.1f} s.")

tabs = st.tabs(["Mission plan", "Optimization", "Coverage replay", "Resilience", "PyBullet", "Compare with thesis",
                "Swarm sizing", "Export"])


def building_traces(fig, b, row=None, col=None):
    x, y = b.outline.exterior.xy
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Scatter(x=list(x), y=list(y), mode="lines", line=dict(color="#333", width=2),
                             name="walls", showlegend=False, hoverinfo="skip"), **kw)
    for o in b.obstacles:
        ox, oy = o.exterior.xy
        fig.add_trace(go.Scatter(x=list(ox), y=list(oy), fill="toself", mode="lines", line=dict(color="#555"),
                                 fillcolor="rgba(80,80,80,0.6)", name="column", showlegend=False), **kw)


def plan_figure(paths, title, lanes=None, delays=None, cells=None):
    fig = go.Figure()
    building_traces(fig, m.building)
    for cell in cells or []:
        a = np.array(cell + [cell[0]])
        fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="lines", line=dict(color="#999", dash="dot"),
                                 hoverinfo="skip", showlegend=False))
    if lanes is not None:
        for ln in lanes:
            fig.add_trace(go.Scatter(x=[ln.a[0], ln.b[0]], y=[ln.a[1], ln.b[1]], mode="lines",
                                     line=dict(color="rgba(0,0,0,0.12)", width=14), hoverinfo="skip",
                                     showlegend=False))
    for k, p in enumerate(paths):
        a = np.array(p)
        c = PALETTE[k % len(PALETTE)]
        dl = f", start +{delays[k]:.0f} s" if delays and delays[k] else ""
        fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="lines+markers", marker=dict(size=4), line=dict(color=c),
                                 name=f"drone {k} ({path_length(p):.0f} m{dl})"))
        fig.add_trace(go.Scatter(x=[a[0, 0]], y=[a[0, 1]], mode="markers", marker=dict(size=13, color=c, symbol="star"),
                                 showlegend=False, hovertext=f"drone {k} start"))
    fig.update_layout(title=title, height=520, yaxis=dict(scaleanchor="x"), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def coverage_panel(evr, result, tracks_xy, t, curves, events=()):
    """Left: imaged floor + drone trails at time t. Right: coverage curves."""
    img = evr.coverage_map(result, t)
    minx, miny = evr.x0, evr.y0
    xs = minx + (np.arange(evr.nx) + 0.5) * evr.res
    ys = miny + (np.arange(evr.ny) + 0.5) * evr.res
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38],
                        subplot_titles=(f"Imaged floor at t = {t:.0f} s", "Coverage vs time"))
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=img, colorscale=[[0, "#f3efe6"], [1, "#4caf7a"]], showscale=False,
                             hoverinfo="skip"), row=1, col=1)
    building_traces(fig, m.building, 1, 1)
    for k, (times, pos, alive) in enumerate(tracks_xy):
        i = int(np.searchsorted(times, t, side="right"))
        c = PALETTE[k % len(PALETTE)]
        trail = pos[:max(i, 1)]
        fig.add_trace(go.Scatter(x=trail[:, 0], y=trail[:, 1], mode="lines", line=dict(color=c, width=1),
                                 showlegend=False), row=1, col=1)
        ok = alive[max(i - 1, 0)] if alive is not None else True
        fig.add_trace(go.Scatter(x=[trail[-1, 0]], y=[trail[-1, 1]], mode="markers",
                                 marker=dict(size=12, color=c if ok else "#000", symbol="circle" if ok else "x",
                                             line=dict(color="white", width=1)),
                                 name=f"drone {k}" + ("" if ok else " (lost)")), row=1, col=1)
    for name, (tt, cc, col, dash) in curves.items():
        fig.add_trace(go.Scatter(x=tt, y=cc, name=name, line=dict(color=col, dash=dash)), row=1, col=2)
    for et, kind in events:
        fig.add_vline(x=et, line_color="#d64545" if kind == "lost" else "#2e9e6b", line_dash="dot", row=1, col=2)
    fig.add_vline(x=t, line_dash="dot", row=1, col=2)
    fig.add_vline(x=horizon, line_dash="dash", line_color="black", row=1, col=2)
    fig.update_yaxes(scaleanchor="x", row=1, col=1)
    fig.update_xaxes(title="time (s)", row=1, col=2)
    fig.update_yaxes(range=[0, 101], title="coverage (%)", row=1, col=2)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def disturbance_controls(prefix):
    a, b, c, d = st.columns(4)
    kind = a.selectbox("Event", ["drone lost", "drone slowed", "none"], key=prefix + "kind")
    k = b.number_input("Drone", 0, max(0, n_drones - 1), 0, key=prefix + "k")
    t = c.number_input("At time (s)", 0.0, 1000.0, 30.0, 5.0, key=prefix + "t")
    f = d.slider("Speed factor", 0.1, 0.9, 0.5, 0.05, key=prefix + "f", disabled=kind != "drone slowed")
    if kind == "none":
        return []
    return [Disturbance("fail" if kind == "drone lost" else "slow", int(k), float(t), float(f))]


# ----------------------------------------------------------------------------- tab: plan
with tabs[0]:
    st.plotly_chart(plan_figure(m.waypoints, "Optimized plan (grey bands = imaged lanes, dotted = cells)", m.lanes,
                                m.delays, m.meta.get("cells")), width="stretch")
    df = pd.DataFrame([{"drone": k, "lanes": len(m.routes[k]), "waypoints": len(w), "distance (m)": path_length(w),
                        "start delay (s)": m.delays[k], "flight time (s)": m.drone_times[k],
                        "finish (s)": m.delays[k] + m.kin.takeoff_time + m.drone_times[k],
                        "cells first imaged": int(cov.per_drone_cells[k])} for k, w in enumerate(m.waypoints)])
    st.dataframe(df.style.format(precision=1), width="stretch", hide_index=True)
    st.caption(f"Start delays appear only when two airborne drones would come closer than "
               f"{m.config.min_separation:g} m (deconfliction).")

# ----------------------------------------------------------------------------- tab: optimization
with tabs[1]:
    H = opt.history
    names = [d.name for d in opt.optimizer.dims]
    hdf = pd.DataFrame({"iteration": np.arange(1, len(H.y) + 1), "score": H.y, "phase": H.phase,
                        "heading (deg)": [i.get("heading_deg") for i in H.info],
                        "overlap": [x[1] for x in H.X], "lane splits": [int(round(x[2])) for x in H.X],
                        "wall margin (m)": [i.get("wall_margin") for i in H.info],
                        "layout": [i.get("layout") for i in H.info],
                        f"coverage@{horizon:g}s (%)": [i.get("coverage") for i in H.info],
                        "final coverage (%)": [i.get("final_coverage") for i in H.info],
                        "makespan (s)": [i.get("makespan") for i in H.info]})
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hdf.iteration, y=hdf.score, mode="markers", name="evaluation",
                                 marker=dict(color=["#999" if p == "init" else "#2a6fdb" for p in hdf.phase], size=8)))
        fig.add_trace(go.Scatter(x=hdf.iteration, y=np.maximum.accumulate(hdf.score), mode="lines", name="best so far",
                                 line=dict(color="#e07b39", shape="hv")))
        fig.update_layout(title="Convergence (grey = initial design, blue = Expected Improvement)", height=400,
                          xaxis_title="iteration", yaxis_title="score")
        st.plotly_chart(fig, width="stretch")
    with b:
        q1, q2, q3 = st.columns(3)
        dx = q1.selectbox("x axis", names, index=0)
        dy = q2.selectbox("y axis", names, index=1 if len(names) > 1 else 0)
        which = q3.selectbox("Surface", ["GP mean", "GP std", "Expected improvement"])
        i, j = names.index(dx), names.index(dy)
        surf = opt.optimizer.surface(60, i, j) if i != j else None
        if surf is not None:
            xs, ys, mu, sd, ei = surf
            Z = {"GP mean": mu, "GP std": sd, "Expected improvement": ei}[which]
            fig = go.Figure(go.Heatmap(x=xs, y=ys, z=Z, colorscale="Viridis", colorbar=dict(title=which)))
            fig.add_trace(go.Scatter(x=[x[i] for x in H.X], y=[x[j] for x in H.X], mode="markers",
                                     marker=dict(color="white", line=dict(color="black", width=1), size=7),
                                     name="evaluated"))
            bi = H.best_index
            fig.add_trace(go.Scatter(x=[H.X[bi][i]], y=[H.X[bi][j]], mode="markers",
                                     marker=dict(color="red", symbol="star", size=16), name="best"))
            xa = dict(title=dx)
            if dx == "heading":
                edge_h = m.building.edge_headings()
                xa = dict(title="sweep heading (wall directions)", tickvals=list(range(len(edge_h))),
                          ticktext=[f"{h:g}°" for h in edge_h])
            fig.update_layout(title="Surrogate, other parameters held at the best point", height=400,
                              legend=dict(orientation="h", y=-0.3), xaxis=xa, yaxis_title=dy)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Pick two different parameters (the surface needs more evaluations than the initial design).")
    hp = opt.optimizer.gp.hyperparameters
    st.caption("Fitted GP hyper-parameters (Matern 5/2, ARD, inputs scaled to [0,1]): " +
               ", ".join(f"{k} = {v:.3g}" for k, v in hp.items()))
    st.dataframe(hdf.style.format(precision=2), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- tab: replay
with tabs[2]:
    t = st.slider("Time (s)", 0.0, float(math.ceil(LONG)), float(min(horizon, LONG)), 1.0)
    from swarm_planner.kinematics import sample_positions
    tq = np.arange(0.0, LONG + 0.5, 0.5)
    tracks = []
    for k, p in enumerate(m.waypoints):
        times, knots = m.kin.timeline(p, m.delays[k])
        tracks.append((tq, sample_positions(times, knots, tq), None))
    curves = {"swarm_planner": (cov.times, cov.curve, METHOD_COLORS["swarm_planner"], None)}
    for name, bc in base_cov.items():
        curves[name] = (bc.times, bc.curve, METHOD_COLORS[name], None)
    st.plotly_chart(coverage_panel(ev, cov, tracks, t, curves), width="stretch")

# ----------------------------------------------------------------------------- tab: resilience
with tabs[3]:
    st.write("Fly the plan with the kinematic model, inject a fault and compare the static plan with in-flight "
             "re-planning (unseen lane pieces are re-allocated to the remaining drones; candidate plans are "
             "compared by predicting the rest of the mission).")
    dist = disturbance_controls("res_")
    if st.button("Simulate", key="res_go"):
        with st.spinner("Simulating..."):
            st.session_state["resilience"] = {
                "static": execute_mission(m, dist, ReplanPolicy(enabled=False)),
                "replan": execute_mission(m, dist),
                "dist": dist}
    RS = st.session_state.get("resilience")
    if RS:
        s_, r_ = RS["static"], RS["replan"]
        cols = st.columns(4)
        cols[0].metric(f"Coverage @ {horizon:g} s", f"{r_.coverage.coverage_at(horizon):.1f} %",
                       f"{r_.coverage.coverage_at(horizon) - s_.coverage.coverage_at(horizon):+.1f} vs static")
        cols[1].metric("Final coverage", f"{r_.coverage.curve[-1]:.1f} %",
                       f"{r_.coverage.curve[-1] - s_.coverage.curve[-1]:+.1f} vs static")
        t95r, t95s = r_.coverage.time_to(95), s_.coverage.time_to(95)
        cols[2].metric("Time to 95 %", "never" if math.isinf(t95r) else f"{t95r:.0f} s",
                       None if math.isinf(t95r) or math.isinf(t95s) else f"{t95r - t95s:+.0f} s vs static",
                       delta_color="inverse")
        cols[3].metric("Re-plans", r_.executor.n_replans)
        tmax = float(r_.times[-1])
        tt = st.slider("Time (s)", 0.0, tmax, min(tmax, max(horizon, RS["dist"][0].time + 20 if RS["dist"] else horizon)),
                       1.0, key="res_time")
        evr = r_.executor.ev
        lost_at = {d.drone: d.time for d in RS["dist"] if d.kind == "fail"}
        tracks = [(r_.times, r_.positions[k], r_.times < lost_at.get(k, math.inf)) for k in range(len(m.waypoints))]
        curves = {"re-planning": (r_.coverage.times, r_.coverage.curve, "#2a6fdb", None),
                  "static plan": (s_.coverage.times, s_.coverage.curve, "#9e9e9e", "dash")}
        events = [(e.t, e.kind) for e in r_.executor.log if e.kind in ("lost", "replan")]
        st.plotly_chart(coverage_panel(evr, r_.coverage, tracks, tt, curves, events), width="stretch")
        st.dataframe(pd.DataFrame([{"t (s)": e.t, "event": e.kind, "detail": e.detail} for e in r_.executor.log]),
                     width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- tab: pybullet
with tabs[4]:
    st.write("Fly the plan in PyBullet (Crazyflie CF2X, DSL PID trajectory tracking, walls from the building) "
             "with the same re-planning layer. Headless here; for the 3-D window run "
             "`python -m swarm_sim mission.json --gui` locally.")
    distp = disturbance_controls("pb_")
    c1, c2, c3, c4 = st.columns(4)
    preset = c1.selectbox("Conditions", ["ideal", "indoor", "windy"], index=1, key="pb_cond",
                          help="ideal: no drag, wind or noise, ideal footprint (fast). indoor: drag, ground effect, "
                               "downwash, 0.5 m/s draughts, 5 cm positioning noise, IMU noise, battery drain, "
                               "ray-cast camera. windy: indoor with 2 m/s wind and 0.8 m/s gusts.")
    seed = c2.number_input("Random seed", 0, 999, 0, key="pb_seed")
    low_bat = c3.slider("Drone 0 starting battery (%)", 20, 100, 100, 5, key="pb_bat",
                        help="Below 15 % a drone returns to launch and the others take over its lanes.")
    rp = c4.checkbox("Re-planning on", value=True, key="pb_rp")
    if st.button("Fly in PyBullet", key="pb_go"):
        try:
            from swarm_sim import run_mission
            from swarm_planner.mission_io import load_mission
            with tempfile.TemporaryDirectory() as td:
                mp = Path(td) / "mission.json"
                mp.write_text(json.dumps(mission_to_dict(m)))
                with st.spinner("Simulating in PyBullet..."):
                    from swarm_sim.realism import conditions
                    over = {"seed": int(seed)}
                    if low_bat < 100:
                        over.update(initial_charge={0: low_bat / 100.0}, battery=True)
                    sm = run_mission(str(mp), disturbances=distp, replan=rp, out_dir=td, horizon=horizon,
                                     conditions=conditions(preset, **over))
                ts = pd.read_csv(Path(td) / "timeseries.csv")
                png = (Path(td) / "coverage.png").read_bytes()
            st.session_state["pybullet"] = {"summary": sm, "ts": ts, "png": png,
                                            "dist": distp or preset != "ideal" or low_bat < 100}
        except ImportError as e:
            st.error(f"PyBullet is not available: {e}")
    PB = st.session_state.get("pybullet")
    if PB:
        sm = PB["summary"]
        cols = st.columns(5)
        cols[0].metric(f"Coverage @ {horizon:g} s", f"{sm[f'coverage_at_{int(horizon)}s_pct']:.1f} %",
                       None if PB["dist"] else
                       f"{sm[f'coverage_at_{int(horizon)}s_pct'] - cov.coverage_at(horizon):+.1f} vs planner prediction")
        cols[1].metric("Final coverage", f"{sm['final_coverage_pct']:.1f} %")
        cols[2].metric("Time to 95 %", "never" if sm["time_to_95pct_s"] is None else f"{sm['time_to_95pct_s']:.0f} s")
        cols[3].metric("Crashed drones", len(sm["crashed_drones"]))
        cols[4].metric("Re-plans", sm["executor_replans"])
        if sm.get("tracking_error_mean_m") is not None:
            cols = st.columns(4)
            cols[0].metric("Tracking error mean / p95", f"{sm['tracking_error_mean_m'] * 100:.0f} / "
                                                         f"{sm['tracking_error_p95_m'] * 100:.0f} cm")
            cols[1].metric("Min separation", "-" if sm["min_separation_m"] is None else f"{sm['min_separation_m']:.2f} m")
            if sm.get("energy_used_j"):
                cols[2].metric("Energy used", f"{sum(sm['energy_used_j']) / 1000:.2f} kJ",
                               f"{sm['coverage_per_wh']:.0f} % coverage per Wh", delta_color="off")
                cols[3].metric("Battery left (min)", f"{min(sm['battery_left_pct']):.0f} %",
                               f"{len(sm['returned_low_battery'])} returned on low battery", delta_color="off")
        st.image(PB["png"], width="stretch")
        st.dataframe(pd.DataFrame(sm["executor_log"]), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- tab: compare
with tabs[5]:
    if not R["baselines"]:
        st.info("Tick 'Also run thesis optimizer + manual baseline' under Optimizer and optimize again.")
    else:
        rows = []
        for name, (wps, cv) in {"swarm_planner": (m.waypoints, cov),
                                **{n: (b["waypoints"], base_cov[n]) for n, b in R["baselines"].items()}}.items():
            rows.append({"method": name, f"coverage @{horizon:g}s (%)": cv.coverage_at(horizon),
                         "final coverage (%)": float(cv.curve[-1]),
                         "time to 95% (s)": cv.time_to(95), "distance (m)": sum(path_length(p) for p in wps),
                         "redundant (%)": cv.redundant_pct, "waypoints": sum(len(p) for p in wps)})
        st.dataframe(pd.DataFrame(rows).style.format(precision=1), width="stretch", hide_index=True)
        cols = st.columns(len(R["baselines"]))
        for col, (name, b) in zip(cols, R["baselines"].items()):
            col.plotly_chart(plan_figure(b["waypoints"], name), width="stretch")
        if "thesis_optimizer" in R["baselines"]:
            th = R["baselines"]["thesis_optimizer"]
            st.caption(f"Thesis optimizer best grid {th['best']['grid_x']}x{th['best']['grid_y']} "
                       f"(fitness {th['best']['fitness']:.1f}). Static plans; the Resilience tab shows what "
                       "re-planning adds.")

# ----------------------------------------------------------------------------- tab: sizing
with tabs[6]:
    st.write("Plans the mission for 1..N drones and recommends the smallest swarm that reaches the target "
             "coverage inside the window.")
    nmax = st.slider("Max drones", 2, 10, 8)
    target = st.slider("Target coverage (%)", 50, 100, 95)
    if st.button("Recommend swarm size"):
        rec, rows = recommend_swarm_size(building, formation, nmax, target, cam, kin, PlannerConfig(horizon=horizon))
        df = pd.DataFrame(rows)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=df.n_drones, y=df.coverage_pct, name=f"coverage @{horizon:g}s (%)",
                             marker_color=["#e07b39" if n == rec else "#2a6fdb" for n in df.n_drones]))
        fig.add_trace(go.Scatter(x=df.n_drones, y=df.makespan_s, name="makespan (s)", mode="lines+markers",
                                 line=dict(color="#333")), secondary_y=True)
        fig.add_hline(y=target, line_dash="dash")
        fig.update_layout(title=f"Recommended: {rec} drones", height=420, xaxis_title="drones")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df.style.format(precision=1), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- tab: export
with tabs[7]:
    md = mission_to_dict(m)
    fname = f"mission_{m.building.name}_{n_drones}drones_{formation}.json"
    st.download_button("Download mission JSON", json.dumps(md, indent=2), file_name=fname, mime="application/json")
    st.code(f"python -m swarm_sim {fname} --gui               # fly it in PyBullet\n"
            f"python -m swarm_sim {fname} --fail 0@30         # with a drone lost at 30 s\n"
            f"python -m swarm_sim {fname} --conditions windy --seed 3   # drag, wind, sensor noise, battery\n"
            f"python -m swarm_planner check {fname} --slow 1@20x0.5   # fast what-if", language="bash")
    st.json(md["metrics"])
