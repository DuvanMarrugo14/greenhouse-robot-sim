# greenhouse-robot-sim

[![Thesis](https://img.shields.io/badge/thesis-UTB%202024-2e8b3a)](https://repositorio.utb.edu.co/items/bf6eacab-a67f-424b-af54-5a7547f97dbf)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A Python simulator for a differential-drive robot that works in a greenhouse:
it builds a map of the obstacles, plans a route with A* or RRT, follows it with
a trajectory-tracking controller and shows the result in 3D with
[PyVista](https://pyvista.org).

It is the simulation environment from my master's thesis,
*Simulation Environment Development and Control for Path Tracking in
Greenhouse Harvesting and Crop Transportation with Mobile Robots*
(Universidad Tecnológica de Bolívar, 2024), rewritten as an installable package.

![Robot going from the charger to the storage area](docs/media/deliver.gif)

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DuvanMarrugo14/greenhouse-robot-sim.git
cd greenhouse-robot-sim
uv run greenhouse-sim
```

This plans a route from the charger to the storage area, prints the tracking
error and opens the 3D animation. Other options:

```bash
uv run greenhouse-sim --mission harvest          # sweep every aisle between plant rows
uv run greenhouse-sim --planner astar --plots    # A* instead of RRT, plus error and velocity plots
uv run greenhouse-sim --gif run.gif              # record the animation instead of opening a window
uv run greenhouse-sim --simple                   # draw the scene with basic shapes (faster)
uv run greenhouse-sim --help
```

![Harvest route](docs/media/harvest.gif)

## Use it as a library

```python
import greenhouse_sim as gs

world = gs.Greenhouse.default()
grid = world.occupancy_grid(resolution=0.05, clearance=0.2)

path = gs.rrt(grid, start=world.charge_point, goal=world.deposit_point, seed=7)
path = gs.shortcut(path, grid)

robot = gs.DifferentialDrive(offset=0.07, wheel_radius=0.15, track=0.4)
result = gs.follow_path(path, robot=robot, speed=0.4, gains=(0.6, 0.6))
print(result.reached, result.mse, result.iae)

gs.Simulator(world, robot).animate(result, path=path)
```

| Module | What it gives you |
|---|---|
| `Greenhouse` | The layout (plants, crates, container, storage, charger), `occupancy_grid()` and `harvest_route()`. Add or move objects to build your own scene. |
| `OccupancyGrid` | Map in meters: `is_free`, `segment_is_free`, `inflate`, `obstacle_boxes`, and `from_image` to build it from a top-down picture. |
| `astar`, `rrt`, `shortcut` | Path planners and a shortcut smoother. They return an `(N, 2)` array of waypoints. |
| `follow_path`, `go_to_pose` | Controllers. They return a `TrackingResult` with the poses, velocities, wheel speeds, error, MSE and IAE. |
| `Simulator` | 3D scene: `animate`, `save_gif`, `screenshot`, and `top_view_image` for image-based obstacle detection. |
| `greenhouse_sim.plots` | `plot_map` and `plot_signals` with matplotlib. |

See [examples/quickstart.py](examples/quickstart.py) for a complete script.

### Controllers

`follow_path` controls a point at distance `offset` in front of the wheel axle.
At each step it takes the closest point of the path ahead of the robot as the
reference and computes the linear and angular velocities as

    [u, w] = J(φ)⁻¹ (v_ref + K e)

where `J` is the Jacobian of the control point, `v_ref` the reference velocity
along the path and `e` the position error. With this law the error decays
exponentially, which can be shown with the Lyapunov function `V = eᵀe / 2`.

`go_to_pose` drives the robot to a position and heading using a control law
in polar coordinates (distance and bearing to the goal).

## 3D models

The scene uses the STL models in
[`src/greenhouse_sim/models`](src/greenhouse_sim/models): the greenhouse
structure, plants, crates, container, storage area, charging station and a
Husky-type robot. To use your own, put them in a folder with the same layout
and pass it with `--stl` (or `Simulator(stl_dir=...)`):

```
models/
├── objects/greenhouse.stl, chargePoint.stl, container.stl, deposit.stl
├── obstacles/plastic.stl
├── plants/Bamboo.stl
└── robot/Husky.stl
```

Any file that is missing is drawn with a basic shape. Scales and rotations
are in `STL_LAYOUT` in [viewer.py](src/greenhouse_sim/viewer.py). The models
only change how the scene looks; planning uses the obstacles defined in
`Greenhouse`.

## Videos from the thesis

Recorded with the original scripts.

| Greenhouse | Harvest route | RRT path tracking |
|---|---|---|
| ![](docs/media/thesis-greenhouse-tour.gif) | ![](docs/media/thesis-harvest-route.gif) | ![](docs/media/thesis-rrt-tracking.gif) |
| **A\* search** | **Circle tracking** | **Figure-eight tracking** |
| ![](docs/media/thesis-astar-search.gif) | ![](docs/media/thesis-circle-tracking.gif) | ![](docs/media/thesis-lemniscate-tracking.gif) |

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
