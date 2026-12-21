# Swarm-Smart-System-for-Drone-Inspection-Mission
This project was developed as part of my Master’s thesis. The main objectives of this work are:

1. To develop a flight path optimization algorithm for indoor swarm drone inspection missions.
2. To simulate the environment and drone flights based on the optimized flight paths.
3. To create a realistic simulation, incorporating practical flight dynamics and system constraints.

# Repository layout (2026 revision)

The thesis pipeline (Tkinter optimizer, then waypoints pasted into a 5,600-line PyBullet script) has been
rewritten as three small, connected parts. The original thesis code is kept in `legacy/` and is still run as the
baseline in every benchmark.

| Path | What it is |
|---|---|
| `swarm_planner/` | Optimizer. Offline: Bayesian optimisation of a coverage plan (lanes, min-max allocation, routing, deconfliction). Online: `execution.py` re-plans the remaining work when a drone is lost, lags or goes idle. |
| `swarm_sim/` | PyBullet simulation of a mission file (Crazyflie CF2X, DSL PID trajectory tracking, walls from the building), with the same re-planning layer and fault injection. Condition presets add drag, ground effect, downwash, wind gusts, sensor noise, a battery model with return-to-launch and a ray-cast camera. 10–20 s per run headless. |
| `dashboard/app.py` | Streamlit dashboard: optimise, inspect the Bayesian optimisation, replay coverage, test faults, fly in PyBullet, compare with the thesis optimizer, size the swarm, export. |
| `benchmarks/` | `run_benchmark.py` (planning, all methods) and `run_sim.py` (PyBullet Monte Carlo over seeds: ideal, indoor and windy conditions, loss, slow-drone and low-battery faults). |
| `legacy/` | Thesis code: `Optimizer Integrated.py`, `MainSim.py`. |
| `third_party/gym-pybullet-drones/` | The modified gym-pybullet-drones used by the thesis. |
| `docs/ENHANCEMENTS.md` | What changed, why, and the results. |

# How to run

Python 3.10 or 3.11 (pybullet wheels).

```bash
pip install -r requirements.txt
pytest tests

# plan (add --optimize for Bayesian optimisation), then fly it in PyBullet
python -m swarm_planner plan --building rectangle --drones 4 --optimize --out missions/rect4.json
python -m swarm_sim missions/rect4.json --gui                 # 3-D window
python -m swarm_sim missions/rect4.json --fail 0@30           # drone 0 lost at 30 s, the swarm re-plans
python -m swarm_sim missions/rect4.json --conditions windy --seed 3 --battery 0@0.35   # wind, noise, low battery
python -m swarm_planner check missions/rect4.json --slow 1@20x0.5   # fast what-if without PyBullet

streamlit run dashboard/app.py                                 # dashboard

python benchmarks/run_benchmark.py && python benchmarks/run_sim.py --jobs 4   # reproduce the results
```

Buildings: `rectangle`, `octagon`, `lshape`, `ushape`, any polygon through `swarm_planner.geometry.Building`, and
internal columns (`--columns 0,0 10,3`).

# Note
The simulation environment and dynamic integration code (gym-pybullet-drones) are modified versions of the original implementation developed by the research group at the University of Cambridge’s Prorok Lab. The modifications primarily focus on adapting the control logic to support a flight path optimization algorithm. Several flight dynamics limiters have been introduced to ensure stable and safe maneuvering, and a PID control system has been integrated to enhance trajectory tracking performance and overall control robustness.
# Please refers to this github page: https://github.com/utiasDSL/gym-pybullet-drones

# Contact
For further information or inquiries, please contact:
📧 lalumuhamadalhadad.work@gmail.com

# Documentations

<img width="738" height="446" alt="image" src="https://github.com/user-attachments/assets/7e22d0e2-946d-4cee-a45c-bc424a15d256" />
<img width="782" height="346" alt="image" src="https://github.com/user-attachments/assets/eefb660f-4ab6-4cdc-8e98-ae96c619f076" />
<img width="356" height="291" alt="image" src="https://github.com/user-attachments/assets/b9ad8d81-6fb6-498b-8f37-a816c03ec57c" />
<img width="385" height="168" alt="image" src="https://github.com/user-attachments/assets/8193e7d0-cb87-4210-a684-4671ba078920" />



