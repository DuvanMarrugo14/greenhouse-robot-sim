"""Plan a route from the charger to the storage area and follow it.

    uv run python examples/quickstart.py
"""
import matplotlib.pyplot as plt

import greenhouse_sim as gs
from greenhouse_sim.plots import plot_map, plot_signals

world = gs.Greenhouse.default()
grid = world.occupancy_grid(resolution=0.05, clearance=0.2)

path = gs.rrt(grid, start=world.charge_point, goal=world.deposit_point, seed=7)
path = gs.shortcut(path, grid, seed=7)

robot = gs.DifferentialDrive(offset=0.07, wheel_radius=0.15, track=0.4)
result = gs.follow_path(path, robot=robot, speed=0.4, gains=(0.6, 0.6))
print(f"reached={result.reached}  time={result.t[-1]:.1f} s  MSE={result.mse:.2e}  IAE={result.iae:.2e}")

plot_map(grid, path, result)
plot_signals(result)
plt.show(block=False)

gs.Simulator(world, robot).animate(result, path=path)
