# greenhouse-robot-sim

[![Thesis](https://img.shields.io/badge/thesis-UTB%202024-2e8b3a)](https://repositorio.utb.edu.co/items/bf6eacab-a67f-424b-af54-5a7547f97dbf)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Simulation lab for a differential-drive robot working in a greenhouse. Plan a
route with A* or RRT, track it with a Lyapunov controller, pure pursuit or MPC,
change the gains while the robot is moving and watch the error live.

It is the simulation environment from my master's thesis,
*Simulation Environment Development and Control for Path Tracking in
Greenhouse Harvesting and Crop Transportation with Mobile Robots*
(Universidad Tecnológica de Bolívar, 2024), rewritten in Python.

![The lab running the charger-to-storage scenario](docs/media/lab.gif)

## Run it

Requirements: [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DuvanMarrugo14/greenhouse-robot-sim.git
cd greenhouse-robot-sim
uv run greenhouse-lab
```

- Pick a scenario: charger to storage, harvest aisles, custom points, circle,
  figure eight, square or go to pose. In *Custom points*, right-click on the
  ground to add waypoints.
- Choose the planner and the controller, then press **Play**. Gains, speed and
  velocity limits apply while the robot moves.
- The plots show the position error, the linear and angular velocities and the
  wheel speeds.

Here the pure pursuit lookahead drops from 1.2 m to 0.6 m and then to 0.2 m
while the robot drives a square, and the corners get tighter each time:

![Changing the lookahead while the robot runs](docs/media/live-tuning.gif)

## Scenarios

| Harvest aisles, MPC | Custom points, A* and pure pursuit |
|---|---|
| ![](docs/media/harvest.gif) | ![](docs/media/custom-points.gif) |
| **Figure eight, MPC** | **Square, Lyapunov** |
| ![](docs/media/figure-eight.gif) | ![](docs/media/square.gif) |
| **Circle, pure pursuit** | **Go to pose** |
| ![](docs/media/circle.gif) | ![](docs/media/go-to-pose.gif) |

## Results

Same robot and speed limit for every controller, routes planned with RRT
(charger to storage, harvest aisles) or given as a reference (figure eight).

| Route | Controller | Time | MSE | Max error |
|---|---|---|---|---|
| Charger to storage | Lyapunov | 18.2 s | 35 mm² | 34 mm |
| | Pure pursuit | 22.1 s | 208 mm² | 87 mm |
| | MPC | 16.6 s | 93 mm² | 47 mm |
| Harvest aisles | Lyapunov | 49.1 s | 363 mm² | 66 mm |
| | Pure pursuit | 58.7 s | 1100 mm² | 131 mm |
| | MPC | 46.2 s | 216 mm² | 63 mm |
| Figure eight | Lyapunov | 25.5 s | 381 mm² | 34 mm |
| | Pure pursuit | 31.9 s | 1290 mm² | 76 mm |
| | MPC | 24.5 s | 52 mm² | 16 mm |

- MPC finishes first on every route and has the lowest error on the curved
  paths.
- Lyapunov is the most accurate on the short delivery route and stays close
  to MPC elsewhere, with much less computation per step.
- Pure pursuit is the slowest and cuts corners the most, with two to four
  times the error of the other two.

## Citation

```bibtex
@mastersthesis{marrugo2024greenhouse,
  title   = {Simulation Environment Development and Control for Path Tracking in Greenhouse Harvesting and Crop Transportation with Mobile Robots},
  author  = {Marrugo-Tob{\'o}n, Duv{\'a}n Andr{\'e}s},
  school  = {Universidad Tecnol{\'o}gica de Bol{\'i}var},
  address = {Cartagena, Colombia},
  year    = {2024},
  url     = {https://repositorio.utb.edu.co/items/bf6eacab-a67f-424b-af54-5a7547f97dbf}
}
```

Publications from the same work:

- D. A. Marrugo-Tobón, J. L. Villa, R. Q. Fuentes-Aguilar and Y. Y. Rios,
  "Kinematic Constraint-Based Linear Feedback Control Design for
  Differential-Drive Mobile Robot Trajectory Tracking," *2023 IEEE 6th
  Colombian Conference on Automatic Control (CCAC)*, Popayán, Colombia, 2023,
  pp. 1-6. [IEEE Xplore](https://ieeexplore.ieee.org/document/10333607)
- D. A. Marrugo and J. L. Villa, "MPC-Based Path Tracking of a
  Differential-Drive Mobile Robot with Optimization for Improved Control
  Performance," *Applied Computer Sciences in Engineering (WEA 2023)*, CCIS
  vol. 1928, Springer, 2023.
  [doi:10.1007/978-3-031-46739-4_25](https://doi.org/10.1007/978-3-031-46739-4_25)
- D. A. Marrugo, A. L. Vitola, J. C. Peña, J. Duque and J. L. Villa, "Full
  State Feedback of DC-Motor Position and Speed Control Using LQR and Kalman
  Filter," *Applied Computer Sciences in Engineering (WEA 2022)*, CCIS vol.
  1685, pp. 400-411, Springer, 2022.
  [doi:10.1007/978-3-031-20611-5_33](https://doi.org/10.1007/978-3-031-20611-5_33)

## License

[MIT](LICENSE).
