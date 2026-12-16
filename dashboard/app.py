"""Swarm optimizer dashboard (replaces the Tkinter optimizer GUI).

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_planner import Camera, CoverageEvaluator, KinematicModel, PlannerConfig, l_shape, octagon, rectangle
from swarm_planner.formations import FORMATIONS, start_positions
from swarm_planner.kinematics import path_length, sample_positions
from swarm_planner.mission_io import legacy_waypoint_text, mission_to_dict
from swarm_planner.planner import optimize_mission, plan_mission, recommend_swarm_size

st.set_page_config(page_title="Swarm inspection optimizer", layout="wide")

PALETTE = ["#2a6fdb", "#e07b39", "#2e9e6b", "#b0428c", "#7a5cd6", "#c9a227", "#3aa6b9", "#d64545"]
METHOD_COLORS = {"manual_baseline": "#9e9e9e", "thesis_optimizer": "#e07b39", "swarm_planner": "#2a6fdb"}


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Mission")
    shape = st.selectbox("Building", ["rectangle", "octagon", "L-shape"])
    if shape == "rectangle":
        w = st.number_input("Width (m)", 5.0, 200.0, 50.0, 1.0)
        h = st.number_input("Height (m)", 5.0, 200.0, 20.0, 1.0)
        building = rectangle(w, h)
    elif shape == "octagon":
        r = st.number_input("Circumradius (m)", 3.0, 100.0, 16.75, 0.25,
                            help="Simulator configs use building size 33.5 m, i.e. R = 16.75 m. Thesis text: 17.34 m.")
        building = octagon(r)
    else:
        building = l_shape()
    cols_txt = st.text_input("Internal columns (x,y; x,y ...)", "",
                             help="e.g. '0,0; 10,3' adds 1 m square columns (thesis future work #3)")
    if cols_txt.strip():
        try:
            pts = [tuple(float(v) for v in p.split(",")) for p in cols_txt.split(";") if p.strip()]
            building = building.with_columns(pts, 1.0)
        except ValueError:
            st.warning("Could not parse columns")
    n_drones = st.slider("Drones", 1, 8, 2)
    formation = st.selectbox("Start formation", FORMATIONS, index=0)
    st.header("Flight")
    altitude = st.number_input("Altitude (m)", 0.5, 10.0, 2.0, 0.5)
    speed = st.number_input("Speed (m/s)", 0.2, 5.0, 1.0, 0.1)
    accel = st.number_input("Effective accel (m/s²)", 0.1, 5.0, 0.5, 0.1, help="sets the time lost per turn")
    footprint = st.selectbox("Footprint model", ["yaw", "axis"],
                             help="yaw: camera turns with the drone (physical). axis: MainSim's world-aligned tracker.")
    horizon = st.number_input("Mission window (s)", 10.0, 1000.0, 100.0, 10.0)
    st.header("Optimizer")
    n_iter = st.slider("BO iterations", 5, 60, 25)
    seed = st.number_input("Seed", 0, 10_000, 0)
    compare = st.checkbox("Also run thesis optimizer + manual baseline", value=True)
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
            out["baselines"]["thesis_optimizer"] = {"waypoints": th["waypoints"], "delays": None, "history": th["history"],
                                                     "best": th["best"]}
    prog.empty()
    live.empty()
    return out


if run:
    st.session_state["result"] = run_all()
    st.session_state["key"] = key

st.title("Drone swarm inspection optimizer")
if "result" not in st.session_state:
    st.info("Set the mission on the left and press **Optimize**. The default reproduces the thesis rectangle case.")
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
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(f"Coverage @ {horizon:g} s", f"{cov.coverage_at(horizon):.1f} %",
          delta=(f"{cov.coverage_at(horizon) - base_cov['thesis_optimizer'].coverage_at(horizon):+.1f} pts vs thesis"
                 if "thesis_optimizer" in base_cov else None))
c2.metric("Time to 95 %", "never" if math.isinf(cov.time_to(95)) else f"{cov.time_to(95):.0f} s")
c3.metric("Makespan", f"{m.makespan:.0f} s")
c4.metric("Total distance", f"{mt['total_distance_m']:.0f} m")
c5.metric("Redundant imaging", f"{cov.redundant_pct:.1f} %")
c6.metric("Min separation", f"{cov.min_separation:.2f} m")
st.caption(f"Best parameters: sweep heading {m.config.heading_deg:.1f}°, lane overlap {m.config.overlap:.3f}, "
           f"{len(m.lanes)} lanes. BO: {len(opt.history.y)} evaluations in {opt.elapsed_s:.1f} s.")

tabs = st.tabs(["Mission plan", "Optimization", "Coverage replay", "Timeline", "Compare with thesis",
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


def plan_figure(paths, title, lanes=None, delays=None):
    fig = go.Figure()
    building_traces(fig, m.building)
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


# ----------------------------------------------------------------------------- tab: plan
with tabs[0]:
    st.plotly_chart(plan_figure(m.waypoints, "Optimized plan (grey bands = imaged lanes)", m.lanes, m.delays),
                    width="stretch")
    df = pd.DataFrame([{"drone": k, "lanes": len(m.routes[k]), "waypoints": len(w), "distance (m)": path_length(w),
                        "flight time (s)": m.drone_times[k], "start delay (s)": m.delays[k],
                        "cells first imaged": int(cov.per_drone_cells[k])} for k, w in enumerate(m.waypoints)])
    st.dataframe(df.style.format(precision=1), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- tab: optimization
with tabs[1]:
    H = opt.history
    hdf = pd.DataFrame({"iteration": np.arange(1, len(H.y) + 1), "score": H.y,
                        "heading (deg)": [i.get("heading_deg") for i in H.info], "overlap": [x[1] for x in H.X],
                        "lane splits": [int(round(x[2])) for x in H.X], "phase": H.phase,
                        "coverage@window (%)": [i.get("coverage") for i in H.info],
                        "final coverage (%)": [i.get("final_coverage") for i in H.info],
                        "makespan (s)": [i.get("makespan") for i in H.info]})
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hdf.iteration, y=hdf.score, mode="markers", name="evaluation",
                                 marker=dict(color=["#999" if p == "init" else "#2a6fdb" for p in hdf.phase], size=8)))
        fig.add_trace(go.Scatter(x=hdf.iteration, y=np.maximum.accumulate(hdf.score), mode="lines", name="best so far",
                                 line=dict(color="#e07b39", shape="hv")))
        fig.update_layout(title="Convergence (grey = initial design, blue = Expected Improvement)", height=380,
                          xaxis_title="iteration", yaxis_title="score")
        st.plotly_chart(fig, width="stretch")
    with b:
        surf = opt.optimizer.surface(60)
        if surf is not None:
            xs, ys, mu, sd, ei = surf
            which = st.radio("Surface", ["GP mean", "GP std", "Expected improvement"], horizontal=True)
            Z = {"GP mean": mu, "GP std": sd, "Expected improvement": ei}[which]
            fig = go.Figure(go.Heatmap(x=xs, y=ys, z=Z, colorscale="Viridis", colorbar=dict(title=which)))
            fig.add_trace(go.Scatter(x=[x[0] for x in H.X], y=hdf["overlap"], mode="markers",
                                     marker=dict(color="white", line=dict(color="black", width=1), size=7),
                                     name="evaluated"))
            bi = H.best_index
            fig.add_trace(go.Scatter(x=[H.X[bi][0]], y=[H.X[bi][1]], mode="markers",
                                     marker=dict(color="red", symbol="star", size=16), name="best"))
            edge_h = m.building.edge_headings()
            fig.update_layout(title="Surrogate over (heading, overlap), lane splits fixed at best", height=380,
                              legend=dict(orientation="h", y=-0.3), xaxis_title="sweep heading (wall directions)",
                              xaxis=dict(tickvals=list(range(len(edge_h))), ticktext=[f"{h:g}°" for h in edge_h]),
                              yaxis_title="lane overlap")
            st.plotly_chart(fig, width="stretch")
    hp = opt.optimizer.gp.hyperparameters
    st.caption("Fitted GP hyper-parameters (Matern 5/2, ARD, inputs scaled to [0,1]): " +
               ", ".join(f"{k} = {v:.3g}" for k, v in hp.items()))
    st.dataframe(hdf.style.format(precision=2), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- tab: replay
with tabs[2]:
    t = st.slider("Time (s)", 0.0, float(math.ceil(LONG)), float(min(horizon, LONG)), 1.0)
    img = ev.coverage_map(cov, t)
    minx, miny, maxx, maxy = m.building.bounds
    xs = minx + (np.arange(ev.nx) + 0.5) * ev.res
    ys = miny + (np.arange(ev.ny) + 0.5) * ev.res
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38],
                        subplot_titles=(f"Imaged floor at t = {t:.0f} s", "Coverage vs time"))
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=img, colorscale=[[0, "#f3efe6"], [1, "#4caf7a"]], showscale=False,
                             hoverinfo="skip"), row=1, col=1)
    building_traces(fig, m.building, 1, 1)
    for k, p in enumerate(m.waypoints):
        times, knots = m.kin.timeline(p, m.delays[k])
        tt = np.linspace(0, t, max(2, int(t * 2)))
        trail = sample_positions(times, knots, tt)
        c = PALETTE[k % len(PALETTE)]
        fig.add_trace(go.Scatter(x=trail[:, 0], y=trail[:, 1], mode="lines", line=dict(color=c, width=1),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=[trail[-1, 0]], y=[trail[-1, 1]], mode="markers",
                                 marker=dict(size=12, color=c, line=dict(color="white", width=1)),
                                 name=f"drone {k}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cov.times, y=cov.curve, name="swarm_planner", line=dict(color=METHOD_COLORS["swarm_planner"])),
                  row=1, col=2)
    for name, bc in base_cov.items():
        fig.add_trace(go.Scatter(x=bc.times, y=bc.curve, name=name, line=dict(color=METHOD_COLORS[name])), row=1, col=2)
    fig.add_vline(x=t, line_dash="dot", row=1, col=2)
    fig.add_vline(x=horizon, line_dash="dash", line_color="black", row=1, col=2)
    fig.update_yaxes(scaleanchor="x", row=1, col=1)
    fig.update_xaxes(range=[0, max(LONG, 200)], title="time (s)", row=1, col=2)
    fig.update_yaxes(range=[0, 101], title="coverage (%)", row=1, col=2)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- tab: timeline
with tabs[3]:
    fig = go.Figure()
    for k in range(len(m.waypoints)):
        d, ft = m.delays[k], m.drone_times[k]
        segs = [("waiting", 0, d, "#cccccc"), ("take-off", d, m.kin.takeoff_time, "#f2c14e"),
                ("inspection", d + m.kin.takeoff_time, ft, PALETTE[k % len(PALETTE)])]
        for label, s0, dur, c in segs:
            if dur <= 0:
                continue
            fig.add_trace(go.Bar(y=[f"drone {k}"], x=[dur], base=[s0], orientation="h", marker_color=c, name=label,
                                 showlegend=(k == 0), hovertemplate=f"{label}: %{{base:.0f}}-%{{x:.0f}} s<extra></extra>"))
    fig.add_vline(x=horizon, line_dash="dash", annotation_text="window")
    fig.update_layout(barmode="overlay", title="Per-drone schedule", xaxis_title="time (s)", height=120 + 50 * len(m.waypoints))
    st.plotly_chart(fig, width="stretch")
    st.caption("Start delays are added only when two airborne drones would come closer than "
               f"{m.config.min_separation:g} m (temporal-spatial deconfliction).")

# ----------------------------------------------------------------------------- tab: compare
with tabs[4]:
    if not R["baselines"]:
        st.info("Tick 'Also run thesis optimizer + manual baseline' and optimize again.")
    else:
        rows = []
        for name, (wps, dl, cv) in {"swarm_planner": (m.waypoints, m.delays, cov),
                                    **{n: (b["waypoints"], b["delays"], base_cov[n]) for n, b in R["baselines"].items()}}.items():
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
                       f"(fitness {th['best']['fitness']:.1f}). Its paths only visit grid points; in the thesis "
                       "the remaining gaps were filled by post-waypoint exploration inside PyBullet, which is not "
                       "part of this comparison.")

# ----------------------------------------------------------------------------- tab: sizing
with tabs[5]:
    st.write("Plans the mission for 1..N drones and recommends the smallest swarm that reaches the target "
             "coverage inside the window (thesis future work #1).")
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
with tabs[6]:
    md = mission_to_dict(m)
    st.download_button("Download mission JSON (for MainSim --mission)", json.dumps(md, indent=2),
                       file_name=f"mission_{m.building.name}_{n_drones}drones_{formation}.json", mime="application/json")
    st.download_button("Download MainSim copy-paste text", legacy_waypoint_text(m),
                       file_name=f"waypoints_{n_drones}drones.txt")
    st.json(md["metrics"])
