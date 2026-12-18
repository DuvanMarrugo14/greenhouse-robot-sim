from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from greenhouse_sim.control import TrackingResult
from greenhouse_sim.grid import OccupancyGrid


def plot_map(
    grid: OccupancyGrid,
    path: np.ndarray | None = None,
    result: TrackingResult | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Top view of the occupancy grid with the planned path and the robot's trajectory."""
    ax = ax or plt.figure(figsize=(8, 5.5)).gca()
    ax.imshow(grid.occupied, origin="lower", extent=grid.bounds, cmap="Greys", alpha=0.6)
    if path is not None:
        ax.plot(path[:, 0], path[:, 1], "o--", color="#1f5fd6", markersize=3, label="planned path")
    if result is not None:
        ax.plot(result.point[:, 0], result.point[:, 1], color="#e0221b", linewidth=2, label="robot")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    if path is not None or result is not None:
        ax.legend(loc="upper right")
    return ax


def plot_signals(result: TrackingResult) -> plt.Figure:
    """Tracking error, body velocities and wheel speeds over time."""
    t = result.t[:-1]
    left, right = result.wheel_speeds
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(t, result.error[:, 0], label="error x")
    axes[0].plot(t, result.error[:, 1], label="error y")
    axes[0].set_ylabel("Error [m]")
    axes[1].plot(t, result.u, label="u [m/s]")
    axes[1].plot(t, result.w, label="w [rad/s]")
    axes[1].set_ylabel("Velocity")
    axes[2].plot(t, left, label="left")
    axes[2].plot(t, right, label="right")
    axes[2].set_ylabel("Wheel speed [rad/s]")
    axes[2].set_xlabel("Time [s]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    fig.tight_layout()
    return fig
