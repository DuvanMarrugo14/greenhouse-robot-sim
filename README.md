# greenhouse-robot-sim

[![Thesis](https://img.shields.io/badge/thesis-UTB%202024-2e8b3a)](https://repositorio.utb.edu.co/items/bf6eacab-a67f-424b-af54-5a7547f97dbf)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A simulation lab for a differential-drive robot working in a greenhouse. Plan
a route with A* or RRT, track it with a Lyapunov controller, pure pursuit or
MPC, change the gains while the robot is moving and watch the error and the
velocities live.

It is the simulation environment from my master's thesis,
*Simulation Environment Development and Control for Path Tracking in
Greenhouse Harvesting and Crop Transportation with Mobile Robots*
(Universidad Tecnológica de Bolívar, 2024), rewritten as an installable package.

![The lab running the charger-to-storage scenario](docs/media/lab.gif)

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DuvanMarrugo14/greenhouse-robot-sim.git
cd greenhouse-robot-sim
uv run greenhouse-lab
```

In the lab:

1. Pick a **scenario**: charger to storage, harvest aisles, custom points,
   circle, figure eight, square or go to pose.
2. For routes in the greenhouse, choose the **planner** (RRT, A* or straight
   lines) and the obstacle clearance. In *Custom points*, right-click on the
   ground to add points: the first is the start and the last the goal.
3. Choose the **controller** and press **Play** (or Space). Gains, speed and
   velocity limits apply immediately; the offset and time step restart the run.
4. Use **Step** to advance one time step, **Reset** to start over, and the
   **Iso / Top / Follow** buttons to move the camera.

The panel at the bottom plots the position error, the linear and angular
velocities and the wheel speeds. The *Info* box shows time, current error,
MSE, IAE and progress along the path.

Here the pure pursuit lookahead goes from 1.2 m to 0.6 m and then to 0.2 m
while the robot drives a square, and the corners get tighter each time:

![Changing the lookahead while the robot runs](docs/media/live-tuning.gif)

## Scenarios

| Harvest aisles · MPC | Custom points · A* and pure pursuit |
|---|---|
| ![](docs/media/harvest.gif) | ![](docs/media/custom-points.gif) |
| **Figure eight · MPC** | **Square · Lyapunov** |
| ![](docs/media/figure-eight.gif) | ![](docs/media/square.gif) |
| **Circle · pure pursuit** | **Go to pose** |
| ![](docs/media/circle.gif) | ![](docs/media/go-to-pose.gif) |

## Command line

`greenhouse-sim` runs one mission without the lab and prints the metrics:

```bash
uv run greenhouse-sim                                # charger to storage with RRT, 3D animation
uv run greenhouse-sim --mission harvest --controller mpc
uv run greenhouse-sim --planner astar --plots        # A* and matplotlib plots
uv run greenhouse-sim --gif run.gif                  # record the animation
uv run greenhouse-sim --help
```

## Use it as a library

```python
import greenhouse_sim as gs

world = gs.Greenhouse.default()
grid = world.occupancy_grid(resolution=0.05, clearance=0.2)

path = gs.rrt(grid, start=world.charge_point, goal=world.deposit_point, seed=7)
path = gs.shortcut(path, grid)

robot = gs.DifferentialDrive(offset=0.07, max_speed=1.0, max_turn_rate=2.5)
result = gs.follow_path(path, robot=robot, controller=gs.MPC(horizon=10, q=5.0, r=0.5))
print(result.reached, result.mse, result.iae)

gs.Simulator(world, robot).animate(result, path=path)
```

To step the simulation yourself, for example to change a gain halfway:

```python
sim = gs.Simulation(gs.Lyapunov(kx=0.2, ky=0.2), path)
for _ in range(100):
    sim.step()
sim.controller.kx = sim.controller.ky = 1.0
result = sim.run()
```

| Module | What it gives you |
|---|---|
| `Greenhouse` | The layout (plants, posts, crates, container, storage, charger), `occupancy_grid()`, `harvest_route()` and `open_field()`. |
| `OccupancyGrid` | Map in meters: `is_free`, `segment_is_free`, `inflate`, and `from_image` to build it from a top-down picture. |
| `astar`, `rrt`, `shortcut`, `plan_route` | Planners. `plan_route` visits a list of waypoints in order. |
| `Lyapunov`, `PurePursuit`, `MPC`, `PoseControl` | Controllers. Their parameters are plain attributes. |
| `Simulation`, `follow_path`, `go_to_pose` | Run a controller and get a `TrackingResult` with poses, velocities, wheel speeds, error, MSE and IAE. |
| `Simulator` | Off-screen or windowed 3D: `animate`, `save_gif`, `screenshot`, `top_view_image`. |

More in [examples/](examples): [quickstart.py](examples/quickstart.py) and
[compare_controllers.py](examples/compare_controllers.py), which runs every
controller on three routes and prints a table.

## Controllers

All path controllers track a point at distance `offset` in front of the wheel
axle and use the closest path point ahead of the robot as the reference.

- **Lyapunov.** `[u, w] = J(φ)⁻¹ (v_ref + K e)`, with `J` the Jacobian of the
  control point and `K = diag(kx, ky)`. The error decays exponentially, which
  follows from the Lyapunov function `V = eᵀe / 2`.
- **Pure pursuit.** Steers toward the path point `lookahead` meters ahead:
  `w = 2 v sin α / d`.
- **MPC.** Predicts `horizon` steps with the robot model and minimizes
  `q Σ|p_k − r_k|² + r Σ|Δu_k|²` with a few Gauss–Newton iterations,
  warm-started from the previous solution.
- **Pose.** Drives the axle center to a position and heading with a control
  law in polar coordinates.

On the routes in `compare_controllers.py`, MPC gives the lowest error and the
shortest time, Lyapunov is close behind at a fraction of the computation, and
pure pursuit cuts corners the most.

## 3D models

The scene uses the STL models in
[`src/greenhouse_sim/models`](src/greenhouse_sim/models): greenhouse
structure, plants, crates, container, storage area, charging station and a
Husky-type robot. Each model is set on the ground and centered on its object
in `Greenhouse`, so moving an object moves its model. To use other models,
put them in a folder with the same layout and pass it with `--stl`, or run
with `--simple` to draw basic shapes instead:

```
models/
├── objects/greenhouse.stl, chargePoint.stl, container.stl, deposit.stl
├── obstacles/plastic.stl
├── plants/Bamboo.stl
└── robot/Husky.stl
```

Scales and rotations are in `STL_LAYOUT` in
[viewer.py](src/greenhouse_sim/viewer.py). Planning only uses the obstacles
defined in `Greenhouse`; the models are for display.

## Citation

If you use this simulator, please cite the thesis:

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
  pp. 1–6. [IEEE Xplore](https://ieeexplore.ieee.org/document/10333607)
- D. A. Marrugo and J. L. Villa, "MPC-Based Path Tracking of a
  Differential-Drive Mobile Robot with Optimization for Improved Control
  Performance," *Applied Computer Sciences in Engineering (WEA 2023)*, CCIS
  vol. 1928, Springer, 2023.
  [doi:10.1007/978-3-031-46739-4_25](https://doi.org/10.1007/978-3-031-46739-4_25)
- D. A. Marrugo, A. L. Vitola, J. C. Peña, J. Duque and J. L. Villa, "Full
  State Feedback of DC-Motor Position and Speed Control Using LQR and Kalman
  Filter," *Applied Computer Sciences in Engineering (WEA 2022)*, CCIS vol.
  1685, pp. 400–411, Springer, 2022.
  [doi:10.1007/978-3-031-20611-5_33](https://doi.org/10.1007/978-3-031-20611-5_33)

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## Tests

```bash
uv run pytest
```

## License

[MIT](LICENSE).
