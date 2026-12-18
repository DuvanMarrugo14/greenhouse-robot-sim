"""Ready-made scenarios for the lab, and a planner that visits a list of waypoints in order."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenhouse_sim.grid import OccupancyGrid
from greenhouse_sim.planning import PlanningError, astar, rrt, shortcut
from greenhouse_sim.world import Greenhouse

PLANNERS = ("RRT", "A*", "Straight lines")


@dataclass
class Scenario:
    """A world plus what the robot has to do in it.

    `kind` is "path" or "pose". Path scenarios either have a fixed `path`
    (circle, figure eight) or a list of `points` joined with `planner`.
    Pose scenarios drive from `start` to `goal`, both (x, y, heading).
    """

    name: str
    description: str
    world: Greenhouse
    kind: str = "path"
    points: np.ndarray | None = None
    planner: str = "RRT"
    clearance: float = 0.2
    path: np.ndarray | None = None
    start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def editable(self) -> bool:
        return self.kind == "pose" or self.path is None


def plan_route(
    grid: OccupancyGrid,
    points: np.ndarray,
    planner: str = "RRT",
    seed: int | None = None,
    smooth: bool = True,
) -> np.ndarray:
    """Joins `points` in order: each pair is connected with RRT, A* or a straight line."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        raise PlanningError("Add at least a start and a goal.")
    if planner == "Straight lines":
        return points.copy()
    if planner not in PLANNERS:
        raise ValueError(f"Unknown planner {planner!r}. Use one of {PLANNERS}.")
    pieces = []
    for k, (a, b) in enumerate(zip(points[:-1], points[1:])):
        segment_seed = None if seed is None else seed + k
        if planner == "A*":
            segment = astar(grid, tuple(a), tuple(b))
        else:
            segment = rrt(grid, tuple(a), tuple(b), seed=segment_seed)
        if smooth:
            segment = shortcut(segment, grid, seed=segment_seed)
        pieces.append(segment if not pieces else segment[1:])
    return np.vstack(pieces)


def circle(radius: float = 1.5, n: int = 240) -> np.ndarray:
    angle = np.linspace(-np.pi / 2, 1.5 * np.pi, n)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def figure_eight(width: float = 2.0, height: float = 1.0, n: int = 360) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([width * np.sin(t), height * np.sin(2 * t)])


def square(side: float = 3.0) -> np.ndarray:
    h = side / 2
    return np.array([[-h, -h], [h, -h], [h, h], [-h, h], [-h, -h]])


def scenarios() -> dict[str, Scenario]:
    greenhouse = Greenhouse.default()
    field = Greenhouse.open_field()
    items = [
        Scenario(
            "Charger to storage",
            "Plan from the charging station to the storage area, around the crates and the greenhouse.",
            greenhouse,
            points=np.array([greenhouse.charge_point, greenhouse.deposit_point]),
            planner="RRT",
        ),
        Scenario(
            "Harvest aisles",
            "Leave the charger and sweep every aisle between the plant rows.",
            greenhouse,
            points=greenhouse.harvest_route(),
            planner="Straight lines",
            clearance=0.1,
        ),
        Scenario(
            "Custom points",
            "Right-click on the ground to add points. The first one is the start and the last one the goal.",
            greenhouse,
            points=np.empty((0, 2)),
            planner="A*",
        ),
        Scenario("Circle", "Track a 1.5 m circle in an open field.", field, path=circle()),
        Scenario("Figure eight", "Track a figure eight in an open field.", field, path=figure_eight()),
        Scenario("Square", "Sharp 90° corners: shows how each controller handles them.", field, path=square()),
        Scenario(
            "Go to pose",
            "Drive the axle center to a goal position and heading. Right-click to move the goal.",
            field,
            kind="pose",
            start=(-2.0, -1.5, 0.0),
            goal=(1.5, 1.5, np.pi / 2),
        ),
    ]
    return {s.name: s for s in items}
