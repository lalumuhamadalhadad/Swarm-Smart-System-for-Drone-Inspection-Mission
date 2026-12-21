# PyBullet benchmark under realistic conditions

CF2X, DSL PID, 1 m/s, 2 m altitude. `ideal` = round-2 simulator (no drag, no wind, no noise, ideal footprint). `indoor` = drag + ground effect + downwash, 0.5 m/s draughts with 0.3 m/s gusts, 5 cm positioning noise with drifting bias, IMU noise, battery drain, ray-cast camera. `windy` = indoor with 2 m/s wind and 0.8 m/s gusts. Values are mean ± standard deviation over seeds; *worst 10 %* is the 10th percentile over all runs of all cases. Every drone flies home and lands after its last lane.

## Nominal flights: coverage at 100 s (%), 5 seeds per cell under indoor conditions

| case | manual | thesis | thesis + re-plan | new planner | new + re-plan | new planner predicted | new, ideal sim |
|---|---:|---:|---:|---:|---:|---:|---:|
| octagon_2drones_corner | 61.2 ± 0.4 | 64.3 ± 0.3 | 68.3 ± 1.0 | **69.7 ± 0.4** | 69.7 ± 0.4 | 63.7 | 64.4 |
| octagon_4drones_center | 95.8 ± 0.2 | 60.1 ± 0.4 | 93.3 ± 0.5 | **100.0 ± 0.0** | 100.0 ± 0.0 | 99.7 | 99.9 |
| octagon_4drones_corner | 98.6 ± 0.1 | 64.7 ± 0.2 | 97.8 ± 0.2 | **100.0 ± 0.0** | 100.0 ± 0.0 | 99.9 | 100.0 |
| octagon_5drones_corner | 99.3 ± 0.1 | 69.9 ± 0.5 | 98.9 ± 0.4 | **100.0 ± 0.0** | 100.0 ± 0.0 | 99.8 | 100.0 |
| rectangle_2drones_corner | 45.4 ± 0.5 | 61.9 ± 0.4 | 61.9 ± 0.4 | **60.3 ± 0.4** | 60.3 ± 0.4 | 54.9 | 55.2 |
| rectangle_4drones_center | 86.3 ± 0.1 | 99.9 ± 0.0 | 99.9 ± 0.0 | **96.8 ± 0.1** | 96.9 ± 0.2 | 94.2 | 94.5 |
| rectangle_4drones_corner | 86.7 ± 0.3 | 99.6 ± 0.1 | 99.6 ± 0.1 | **98.4 ± 0.1** | 98.4 ± 0.1 | 97.1 | 97.3 |
| rectangle_4drones_single_point | 81.0 ± 0.4 | 80.3 ± 0.2 | 80.3 ± 0.2 | **98.3 ± 0.0** | 98.3 ± 0.0 | 97.1 | 97.4 |
| rectangle_5drones_corner | 97.8 ± 0.1 | 99.4 ± 0.1 | 99.8 ± 0.1 | **100.0 ± 0.0** | 100.0 ± 0.0 | 100.0 | 100.0 |
| **all cases, mean** | 83.6 | 77.8 | 88.9 | 91.5 | 91.5 | | |
| **all cases, worst 10 %** | 52.0 | 61.0 | 64.3 | 64.2 | 64.2 | | |

## Conditions compared (all cases pooled)

| method | conditions | cov@100 s | worst 10 % | final | time to 95 % (median, reached) | crashes | min separation (m, p10) | tracking error mean / p95 (m) | energy per mission (kJ) | coverage per Wh |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| manual | ideal | 80.8 | 54.9 | 99.4 | 114 s (9/9) | 0 / 9 runs | 0.33 | 0.014 / 0.056 | - | - |
| manual | indoor | 83.6 | 52.0 | 99.9 | 111 s (45/45) | 0 / 45 runs | 0.33 | 0.096 / 0.177 | 4.29 | 86 |
| thesis | ideal | 69.4 | 53.0 | 76.6 | never (2/9) | 2 / 9 runs | 0.44 | 0.016 / 0.057 | - | - |
| thesis | indoor | 77.8 | 61.0 | 84.3 | 156 s (25/45) | 3 / 45 runs | 0.29 | 0.089 / 0.167 | 3.28 | 106 |
| thesis + re-plan | ideal | 82.5 | 56.7 | 95.9 | 130 s (8/9) | 0 / 9 runs | 1.00 | 0.015 / 0.057 | - | - |
| thesis + re-plan | indoor | 88.9 | 64.3 | 98.2 | 94 s (40/45) | 0 / 45 runs | 0.90 | 0.095 / 0.178 | 4.12 | 90 |
| thesis + re-plan | windy | 89.3 | 66.3 | 98.2 | 94 s (40/45) | 0 / 45 runs | 0.88 | 0.102 / 0.193 | 4.14 | 89 |
| new planner | ideal | 89.9 | 62.6 | 99.8 | 95 s (9/9) | 0 / 9 runs | 1.00 | 0.012 / 0.054 | - | - |
| new planner | indoor | 91.5 | 64.2 | 100.0 | 90 s (45/45) | 0 / 45 runs | 0.96 | 0.092 / 0.173 | 3.77 | 97 |
| new planner + re-plan | ideal | 89.9 | 62.6 | 99.8 | 95 s (9/9) | 0 / 9 runs | 1.00 | 0.012 / 0.054 | - | - |
| new planner + re-plan | indoor | 91.5 | 64.2 | 100.0 | 90 s (45/45) | 0 / 45 runs | 0.91 | 0.092 / 0.174 | 3.76 | 97 |
| new planner + re-plan | windy | 91.9 | 64.9 | 100.0 | 89 s (45/45) | 0 / 45 runs | 0.88 | 0.099 / 0.189 | 3.81 | 96 |

Coverage per Wh is final coverage divided by the energy all drones drew (battery model calibrated to a 7.9 W hover, 3330 J pack).

## Drone 0 loses power at 30 s (indoor, 3 seeds)

| case | method | final static | final re-plan | cov@100 s static | cov@100 s re-plan | time to 95 % static | time to 95 % re-plan |
|---|---|---:|---:|---:|---:|---|---|
| octagon_2drones_corner | thesis | 49.6 ± 0.4 | 65.0 ± 0.3 | 49.6 ± 0.4 | 46.9 ± 0.2 | never (0/3) | never (0/3) |
| octagon_2drones_corner | new planner | 67.4 ± 0.1 | 99.9 ± 0.0 | 47.1 ± 0.3 | 49.7 ± 0.1 | never (0/3) | 284 s (3/3) |
| octagon_4drones_center | thesis | 56.4 ± 0.3 | 94.9 ± 0.3 | 56.4 ± 0.3 | 84.1 ± 0.8 | never (0/3) | 125 s (2/3) |
| octagon_4drones_center | new planner | 91.4 ± 0.1 | 100.0 ± 0.0 | 89.5 ± 0.2 | 88.1 ± 2.3 | never (0/3) | 126 s (3/3) |
| octagon_4drones_corner | thesis | 59.7 ± 0.6 | 96.6 ± 0.2 | 59.7 ± 0.6 | 87.8 ± 1.3 | never (0/3) | 119 s (3/3) |
| octagon_4drones_corner | new planner | 92.1 ± 0.1 | 99.9 ± 0.1 | 91.4 ± 0.2 | 90.0 ± 1.1 | never (0/3) | 119 s (3/3) |
| octagon_5drones_corner | thesis | 68.5 ± 0.3 | 98.7 ± 0.1 | 68.5 ± 0.3 | 97.3 ± 1.0 | never (0/3) | 94 s (3/3) |
| octagon_5drones_corner | new planner | 95.8 ± 0.2 | 100.0 ± 0.0 | 95.8 ± 0.2 | 99.5 ± 0.3 | 77 s (3/3) | 88 s (3/3) |
| rectangle_2drones_corner | thesis | 59.2 ± 0.3 | 85.9 ± 4.1 | 39.8 ± 0.6 | 30.6 ± 0.4 | never (0/3) | never (0/3) |
| rectangle_2drones_corner | new planner | 74.8 ± 0.2 | 99.9 ± 0.0 | 41.5 ± 0.1 | 41.2 ± 0.2 | never (0/3) | 321 s (3/3) |
| rectangle_4drones_center | thesis | 86.4 ± 0.2 | 100.0 ± 0.0 | 86.4 ± 0.2 | 78.2 ± 0.5 | never (0/3) | 136 s (3/3) |
| rectangle_4drones_center | new planner | 81.1 ± 0.1 | 100.0 ± 0.0 | 79.3 ± 0.1 | 76.2 ± 0.4 | never (0/3) | 134 s (3/3) |
| rectangle_4drones_corner | thesis | 86.6 ± 0.3 | 99.6 ± 0.1 | 86.5 ± 0.3 | 86.1 ± 2.0 | never (0/3) | 124 s (3/3) |
| rectangle_4drones_corner | new planner | 86.8 ± 0.3 | 99.9 ± 0.0 | 84.0 ± 0.2 | 88.0 ± 1.7 | never (0/3) | 118 s (3/3) |
| rectangle_4drones_single_point | thesis | 98.6 ± 0.1 | 100.0 ± 0.0 | 73.8 ± 0.2 | 82.7 ± 0.2 | 193 s (3/3) | 136 s (3/3) |
| rectangle_4drones_single_point | new planner | 82.9 ± 0.5 | 100.0 ± 0.0 | 81.6 ± 0.5 | 76.9 ± 1.9 | never (0/3) | 129 s (3/3) |
| rectangle_5drones_corner | thesis | 88.1 ± 0.2 | 99.7 ± 0.1 | 87.0 ± 0.0 | 95.3 ± 2.3 | never (0/3) | 101 s (3/3) |
| rectangle_5drones_corner | new planner | 91.5 ± 0.0 | 100.0 ± 0.0 | 88.8 ± 0.1 | 94.5 ± 0.7 | never (0/3) | 101 s (3/3) |
| **all cases** | thesis | 72.6 | **93.4** | 67.5 | 76.6 | never (3/27) | 128 s (20/27) |
| **all cases** | new planner | 84.9 | **99.9** | 77.7 | 78.2 | never (3/27) | 126 s (27/27) |

## Drone 1 slowed to 50 % at 20 s (indoor, 3 seeds)

| case | method | final static | final re-plan | cov@100 s static | cov@100 s re-plan | time to 95 % static | time to 95 % re-plan |
|---|---|---:|---:|---:|---:|---|---|
| octagon_2drones_corner | thesis | 64.2 ± 0.6 | 80.3 ± 0.3 | 55.2 ± 0.4 | 54.4 ± 0.4 | never (0/3) | never (0/3) |
| octagon_2drones_corner | new planner | 99.8 ± 0.1 | 99.9 ± 0.0 | 57.5 ± 0.5 | 61.3 ± 0.6 | 273 s (3/3) | 189 s (3/3) |
| octagon_4drones_center | thesis | 60.0 ± 0.2 | 98.3 ± 0.1 | 60.0 ± 0.2 | 91.7 ± 0.3 | never (0/3) | 108 s (3/3) |
| octagon_4drones_center | new planner | 100.0 ± 0.0 | 100.0 ± 0.0 | 90.8 ± 0.1 | 92.2 ± 0.8 | 124 s (3/3) | 105 s (3/3) |
| octagon_4drones_corner | thesis | 64.7 ± 0.3 | 99.7 ± 0.2 | 64.7 ± 0.3 | 92.4 ± 0.5 | never (0/3) | 104 s (3/3) |
| octagon_4drones_corner | new planner | 100.0 ± 0.0 | 100.0 ± 0.0 | 95.8 ± 0.4 | 95.6 ± 0.3 | 97 s (3/3) | 96 s (3/3) |
| octagon_5drones_corner | thesis | 70.7 ± 4.9 | 99.1 ± 0.1 | 70.6 ± 4.9 | 98.8 ± 0.4 | never (0/3) | 91 s (3/3) |
| octagon_5drones_corner | new planner | 100.0 ± 0.0 | 100.0 ± 0.1 | 97.9 ± 0.1 | 100.0 ± 0.1 | 77 s (3/3) | 73 s (3/3) |
| rectangle_2drones_corner | thesis | 99.8 ± 0.1 | 99.9 ± 0.0 | 49.1 ± 0.5 | 42.0 ± 4.6 | 273 s (3/3) | 255 s (3/3) |
| rectangle_2drones_corner | new planner | 98.9 ± 0.0 | 99.9 ± 0.0 | 49.4 ± 0.1 | 49.0 ± 0.4 | 310 s (3/3) | 217 s (3/3) |
| rectangle_4drones_center | thesis | 100.0 ± 0.0 | 100.0 ± 0.0 | 94.2 ± 0.2 | 94.3 ± 0.3 | 111 s (3/3) | 105 s (3/3) |
| rectangle_4drones_center | new planner | 100.0 ± 0.0 | 100.0 ± 0.0 | 88.9 ± 0.3 | 89.3 ± 0.2 | 125 s (3/3) | 118 s (3/3) |
| rectangle_4drones_corner | thesis | 99.7 ± 0.1 | 99.8 ± 0.0 | 93.0 ± 0.1 | 92.6 ± 1.0 | 114 s (3/3) | 105 s (3/3) |
| rectangle_4drones_corner | new planner | 100.0 ± 0.0 | 100.0 ± 0.0 | 95.0 ± 0.3 | 95.6 ± 0.2 | 100 s (3/3) | 99 s (3/3) |
| rectangle_4drones_single_point | thesis | 99.6 ± 0.3 | 100.0 ± 0.0 | 71.8 ± 1.1 | 84.8 ± 0.4 | 161 s (3/3) | 122 s (3/3) |
| rectangle_4drones_single_point | new planner | 100.0 ± 0.0 | 100.0 ± 0.0 | 92.8 ± 0.3 | 92.8 ± 0.3 | 103 s (3/3) | 103 s (3/3) |
| rectangle_5drones_corner | thesis | 100.0 ± 0.0 | 99.8 ± 0.1 | 99.3 ± 0.0 | 95.8 ± 0.6 | 77 s (3/3) | 99 s (3/3) |
| rectangle_5drones_corner | new planner | 100.0 ± 0.0 | 99.9 ± 0.1 | 97.9 ± 0.0 | 98.6 ± 0.2 | 87 s (3/3) | 95 s (3/3) |
| **all cases** | thesis | 84.3 | **97.4** | 73.1 | 83.0 | 273 s (15/27) | 108 s (24/27) |
| **all cases** | new planner | 99.8 | **100.0** | 85.1 | 86.0 | 103 s (27/27) | 103 s (27/27) |

## Drone 0 takes off with a 35 % battery (returns to launch at 15 %) (indoor, 3 seeds)

| case | method | final static | final re-plan | cov@100 s static | cov@100 s re-plan | time to 95 % static | time to 95 % re-plan |
|---|---|---:|---:|---:|---:|---|---|
| octagon_2drones_corner | thesis | 63.6 ± 0.4 | 75.3 ± 0.8 | 63.6 ± 0.4 | 64.4 ± 1.0 | never (0/3) | never (0/3) |
| octagon_2drones_corner | new planner | 84.0 ± 0.3 | 99.8 ± 0.1 | 63.4 ± 0.2 | 66.0 ± 0.1 | never (0/3) | 232 s (3/3) |
| octagon_4drones_center | thesis | 59.9 ± 0.3 | 97.1 ± 0.5 | 59.9 ± 0.3 | 92.1 ± 1.4 | never (0/3) | 109 s (3/3) |
| octagon_4drones_center | new planner | 99.4 ± 0.1 | 99.4 ± 0.1 | 99.4 ± 0.1 | 99.4 ± 0.1 | 87 s (3/3) | 87 s (3/3) |
| octagon_4drones_corner | thesis | 64.7 ± 0.2 | 99.6 ± 0.2 | 64.7 ± 0.2 | 95.6 ± 0.4 | never (0/3) | 98 s (3/3) |
| octagon_4drones_corner | new planner | 99.5 ± 0.1 | 99.5 ± 0.1 | 99.4 ± 0.1 | 99.4 ± 0.1 | 86 s (3/3) | 86 s (3/3) |
| octagon_5drones_corner | thesis | 70.0 ± 0.3 | 99.1 ± 0.1 | 70.0 ± 0.3 | 99.1 ± 0.1 | never (0/3) | 84 s (3/3) |
| octagon_5drones_corner | new planner | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 71 s (3/3) | 71 s (3/3) |
| rectangle_2drones_corner | thesis | 76.1 ± 0.4 | 99.8 ± 0.1 | 56.6 ± 0.6 | 54.7 ± 1.5 | never (0/3) | 291 s (3/3) |
| rectangle_2drones_corner | new planner | 83.9 ± 0.6 | 100.0 ± 0.0 | 55.5 ± 0.3 | 55.6 ± 0.3 | never (0/3) | 265 s (3/3) |
| rectangle_4drones_center | thesis | 96.7 ± 0.1 | 100.0 ± 0.0 | 96.7 ± 0.1 | 97.6 ± 0.2 | 86 s (3/3) | 84 s (3/3) |
| rectangle_4drones_center | new planner | 95.5 ± 0.5 | 100.0 ± 0.0 | 93.7 ± 0.5 | 94.1 ± 0.7 | 110 s (2/3) | 104 s (3/3) |
| rectangle_4drones_corner | thesis | 98.6 ± 0.1 | 99.7 ± 0.0 | 98.5 ± 0.1 | 99.6 ± 0.1 | 81 s (3/3) | 81 s (3/3) |
| rectangle_4drones_corner | new planner | 96.0 ± 0.2 | 100.0 ± 0.0 | 95.1 ± 0.2 | 94.0 ± 0.5 | 100 s (3/3) | 103 s (3/3) |
| rectangle_4drones_single_point | thesis | 99.1 ± 0.5 | 100.0 ± 0.0 | 77.0 ± 0.2 | 78.6 ± 1.9 | 167 s (3/3) | 147 s (3/3) |
| rectangle_4drones_single_point | new planner | 96.0 ± 0.2 | 100.0 ± 0.0 | 94.6 ± 0.1 | 93.5 ± 0.8 | 101 s (3/3) | 104 s (3/3) |
| rectangle_5drones_corner | thesis | 100.0 ± 0.0 | 99.8 ± 0.1 | 99.3 ± 0.0 | 99.7 ± 0.1 | 74 s (3/3) | 76 s (3/3) |
| rectangle_5drones_corner | new planner | 98.6 ± 0.1 | 100.0 ± 0.0 | 98.5 ± 0.1 | 99.5 ± 0.7 | 83 s (3/3) | 83 s (3/3) |
| **all cases** | thesis | 81.0 | **96.7** | 76.3 | 86.8 | never (12/27) | 98 s (24/27) |
| **all cases** | new planner | 94.8 | **99.9** | 88.9 | 89.1 | 100 s (20/27) | 102 s (27/27) |

Crashes over all realistic runs: manual 0 in 45 runs, thesis 8 in 297 runs, new planner 0 in 297 runs.

