"""Run the three path controllers on the same route and compare them.

    uv run python examples/compare_controllers.py
"""
import numpy as np

import greenhouse_sim as gs
from greenhouse_sim.scenarios import figure_eight

world = gs.Greenhouse.default()
grid = world.occupancy_grid()
routes = {
    "charger -> storage": gs.plan_route(grid, [world.charge_point, world.deposit_point], "A*"),
    "harvest aisles": world.harvest_route(),
    "figure eight": figure_eight(),
}
controllers = [gs.Lyapunov(kx=0.5, ky=0.5), gs.PurePursuit(lookahead=0.4), gs.MPC(horizon=10, q=5.0, r=0.5)]

print(f"{'route':20} {'controller':13} {'time [s]':>9} {'MSE [m²]':>10} {'max error [m]':>14}")
for name, path in routes.items():
    for controller in controllers:
        result = gs.follow_path(path, controller=controller)
        max_error = np.hypot(*result.error.T).max()
        print(f"{name:20} {controller.name:13} {result.t[-1]:9.1f} {result.mse:10.2e} {max_error:14.3f}")
