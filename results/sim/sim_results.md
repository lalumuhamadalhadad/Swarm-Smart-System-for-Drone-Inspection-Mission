## Nominal flights (PyBullet, CF2X, DSL PID, 1 m/s)

| case | manual | thesis | thesis + re-planning | new planner | new + re-planning | new planner predicted | crashes (m/t/n) |
|---|---:|---:|---:|---:|---:|---:|---|
| octagon_2drones_corner | 57.8 | 48.8 | 56.8 | **64.4** | 64.4 | 63.7 | 0/0/0 |
| octagon_4drones_center | 91.9 | 46.1 | 89.7 | **100.0** | 100.0 | 99.8 | 0/0/0 |
| octagon_4drones_corner | 97.1 | 48.5 | 93.0 | **99.9** | 99.9 | 99.7 | 0/0/0 |
| octagon_4drones_perimeter | 97.1 | 48.5 | 93.0 | **99.9** | 99.9 | 99.7 | 0/0/0 |
| octagon_5drones_corner | 98.1 | 53.1 | 97.8 | **100.0** | 100.0 | 99.9 | 0/0/0 |
| rectangle_2drones_corner | 43.2 | 55.1 | 55.1 | **55.2** | 55.2 | 54.9 | 0/0/0 |
| rectangle_4drones_center | 81.9 | 91.3 | 91.4 | **94.5** | 94.5 | 94.2 | 0/0/0 |
| rectangle_4drones_corner | 83.5 | 90.5 | 92.0 | **97.3** | 97.3 | 97.1 | 0/0/0 |
| rectangle_4drones_single_point | 76.3 | 73.9 | 73.9 | **97.7** | 97.7 | 97.5 | 0/2/0 |
| rectangle_5drones_corner | 97.0 | 90.5 | 92.0 | **100.0** | 100.0 | 100.0 | 0/0/0 |
| **mean** | 82.4 | 64.6 | 83.5 | **90.9** | 90.9 | | |

Coverage (%) at 100 s. Re-planning only changes the plan when a drone goes idle while others still have work, or when the plan ends with gaps.

## Drone 0 loses power at 30 s

| case | method | cov@100 s static | cov@100 s re-plan | final static | final re-plan | time to 95 % static | time to 95 % re-plan |
|---|---|---:|---:|---:|---:|---:|---:|
| octagon_2drones_corner | thesis_optimizer | 35.7 | 39.0 | 35.7 | 50.4 | never | never |
| octagon_2drones_corner | swarm_planner | 42.1 | 42.3 | 63.3 | 94.0 | never | never |
| octagon_4drones_center | thesis_optimizer | 42.4 | 77.4 | 42.4 | 80.8 | never | never |
| octagon_4drones_center | swarm_planner | 86.5 | 84.9 | 86.5 | 99.9 | never | 123.5 |
| octagon_4drones_corner | thesis_optimizer | 45.7 | 81.3 | 45.7 | 81.3 | never | never |
| octagon_4drones_corner | swarm_planner | 85.9 | 84.1 | 85.9 | 99.8 | never | 114.2 |
| octagon_4drones_perimeter | thesis_optimizer | 45.7 | 81.3 | 45.7 | 81.3 | never | never |
| octagon_4drones_perimeter | swarm_planner | 85.9 | 84.1 | 85.9 | 99.8 | never | 114.2 |
| octagon_5drones_corner | thesis_optimizer | 53.1 | 89.7 | 53.1 | 89.7 | never | never |
| octagon_5drones_corner | swarm_planner | 92.5 | 98.9 | 92.5 | 99.9 | never | 93.8 |
| rectangle_2drones_corner | thesis_optimizer | 35.0 | 22.9 | 52.7 | 66.5 | never | never |
| rectangle_2drones_corner | swarm_planner | 37.0 | 36.5 | 62.7 | 98.1 | never | 331.5 |
| rectangle_4drones_center | thesis_optimizer | 77.2 | 66.3 | 77.2 | 99.9 | never | 161.1 |
| rectangle_4drones_center | swarm_planner | 75.9 | 71.5 | 79.0 | 99.9 | never | 149.2 |
| rectangle_4drones_corner | thesis_optimizer | 76.6 | 72.0 | 76.6 | 92.4 | never | never |
| rectangle_4drones_corner | swarm_planner | 80.4 | 84.4 | 81.7 | 99.5 | never | 123.3 |
| rectangle_4drones_single_point | thesis_optimizer | 66.2 | 71.5 | 85.8 | 99.6 | never | 143.1 |
| rectangle_4drones_single_point | swarm_planner | 78.8 | 74.3 | 80.2 | 99.8 | never | 129.9 |
| rectangle_5drones_corner | thesis_optimizer | 78.3 | 85.8 | 79.6 | 98.8 | never | 121.0 |
| rectangle_5drones_corner | swarm_planner | 85.9 | 88.6 | 85.9 | 100.0 | never | 107.9 |

## Drone 1 slowed to 50 % at 20 s

| case | method | cov@100 s static | cov@100 s re-plan | final static | final re-plan | time to 95 % static | time to 95 % re-plan |
|---|---|---:|---:|---:|---:|---:|---:|
| octagon_2drones_corner | thesis_optimizer | 44.0 | 45.7 | 49.0 | 63.1 | never | never |
| octagon_2drones_corner | swarm_planner | 51.9 | 52.7 | 94.9 | 99.1 | never | 200.4 |
| octagon_4drones_center | thesis_optimizer | 46.1 | 85.7 | 46.1 | 90.1 | never | never |
| octagon_4drones_center | swarm_planner | 89.2 | 89.4 | 100.0 | 100.0 | 137.1 | 111.5 |
| octagon_4drones_corner | thesis_optimizer | 48.6 | 87.0 | 48.6 | 87.0 | never | never |
| octagon_4drones_corner | swarm_planner | 90.1 | 92.1 | 99.9 | 99.9 | 137.6 | 104.5 |
| octagon_4drones_perimeter | thesis_optimizer | 48.6 | 87.0 | 48.6 | 87.0 | never | never |
| octagon_4drones_perimeter | swarm_planner | 90.1 | 92.1 | 99.9 | 99.9 | 137.6 | 104.5 |
| octagon_5drones_corner | thesis_optimizer | 53.2 | 97.4 | 53.2 | 97.4 | never | 95.3 |
| octagon_5drones_corner | swarm_planner | 93.8 | 99.7 | 100.0 | 99.7 | 110.7 | 93.6 |
| rectangle_2drones_corner | thesis_optimizer | 43.2 | 43.2 | 87.7 | 95.1 | never | 281.0 |
| rectangle_2drones_corner | swarm_planner | 44.2 | 43.4 | 95.8 | 99.6 | 336.0 | 235.9 |
| rectangle_4drones_center | thesis_optimizer | 85.1 | 80.7 | 91.7 | 99.7 | never | 128.1 |
| rectangle_4drones_center | swarm_planner | 84.8 | 84.6 | 99.9 | 99.9 | 135.2 | 120.7 |
| rectangle_4drones_corner | thesis_optimizer | 83.5 | 76.7 | 90.5 | 99.3 | never | 142.8 |
| rectangle_4drones_corner | swarm_planner | 90.3 | 91.9 | 99.9 | 99.8 | 133.0 | 104.0 |
| rectangle_4drones_single_point | thesis_optimizer | 66.8 | 73.5 | 98.6 | 99.7 | 192.5 | 125.4 |
| rectangle_4drones_single_point | swarm_planner | 89.1 | 88.3 | 99.8 | 99.8 | 132.2 | 109.8 |
| rectangle_5drones_corner | thesis_optimizer | 90.6 | 80.5 | 91.9 | 99.6 | never | 116.4 |
| rectangle_5drones_corner | swarm_planner | 97.0 | 96.6 | 100.0 | 100.0 | 90.3 | 98.6 |

