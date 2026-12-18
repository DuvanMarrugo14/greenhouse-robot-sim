from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from greenhouse_sim.grid import OccupancyGrid, Point


@dataclass(frozen=True)
class Box:
    name: str
    x: float
    y: float
    width: float
    depth: float
    height: float
    color: str
    solid: bool = True

    def covers(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return (np.abs(xs - self.x) <= self.width / 2) & (np.abs(ys - self.y) <= self.depth / 2)


@dataclass(frozen=True)
class Cylinder:
    name: str
    x: float
    y: float
    radius: float
    height: float
    color: str
    solid: bool = True

    def covers(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return (xs - self.x) ** 2 + (ys - self.y) ** 2 <= self.radius**2


Shape = Box | Cylinder


@dataclass
class Greenhouse:
    """Layout of the simulated greenhouse.

    `bounds` is the working area (x_min, x_max, y_min, y_max) in meters and
    `footprint` the area covered by the greenhouse structure, or None for an
    open field. Every object with `solid=True` is an obstacle for planning.
    """

    bounds: tuple[float, float, float, float]
    footprint: tuple[float, float, float, float] | None = None
    objects: list[Shape] = field(default_factory=list)
    plant_rows: list[float] = field(default_factory=list)
    plant_columns: list[float] = field(default_factory=list)
    charge_point: Point = (0.0, -2.0)
    deposit_point: Point = (5.8, 2.55)

    @classmethod
    def default(cls) -> Greenhouse:
        """The greenhouse used in the thesis: 45 tomato plants, crates and a storage area."""
        columns = [round(x, 2) for x in np.arange(0.7, 4.75, 0.5)]
        rows = [round(y, 2) for y in np.arange(0.3, 2.35, 0.5)]
        footprint = (0.0, 5.31, -0.19, 2.77)

        objects: list[Shape] = []
        for y in rows:
            for x in columns:
                objects.append(Cylinder("plant", x, y, 0.08, 0.72, "#2e8b3a"))
        posts = {(round(float(x), 2), y) for x in np.linspace(0.0, 5.31, 10) for y in (-0.19, 2.77)}
        posts |= {(0.0, round(float(y), 2)) for y in np.linspace(-0.19, 2.77, 6)}
        for x, y in sorted(posts):
            objects.append(Cylinder("post", x, y, 0.03, 1.25, "#9a9a9a"))

        for x, y in [(1.14, -1.5), (2.9, -1.91), (4.0, -1.67), (4.8, -0.8), (6.8, 0.1)]:
            objects.append(Box("crate", x, y, 0.24, 0.16, 0.14, "#1f3fbf"))
        objects += [
            Box("container", 5.7, 0.43, 0.38, 0.55, 0.38, "#7a7a7a"),
            Box("deposit", 6.6, 2.53, 0.67, 0.6, 0.43, "#e6c619"),
            Box("charger", -0.5, -2.0, 0.41, 0.52, 0.41, "#f08c1a"),
        ]
        return cls(
            bounds=(-1.0, 7.0, -2.5, 3.0),
            footprint=footprint,
            objects=objects,
            plant_rows=rows,
            plant_columns=columns,
        )

    @classmethod
    def open_field(cls, size: float = 6.0) -> Greenhouse:
        """An empty square area, useful for testing controllers on their own."""
        half = size / 2
        return cls(bounds=(-half, half, -half, half), charge_point=(0.0, 0.0), deposit_point=(1.0, 1.0))

    @property
    def obstacles(self) -> list[Shape]:
        return [o for o in self.objects if o.solid]

    def occupancy_grid(self, resolution: float = 0.05, clearance: float = 0.2) -> OccupancyGrid:
        """Rasterizes the obstacles, grown by `clearance` meters, into a grid."""
        x_min, x_max, y_min, y_max = self.bounds
        cols = int(round((x_max - x_min) / resolution))
        rows = int(round((y_max - y_min) / resolution))
        xs = x_min + (np.arange(cols) + 0.5) * resolution
        ys = y_min + (np.arange(rows) + 0.5) * resolution
        gx, gy = np.meshgrid(xs, ys)
        occupied = np.zeros((rows, cols), dtype=bool)
        for obstacle in self.obstacles:
            occupied |= obstacle.covers(gx, gy)
        return OccupancyGrid(occupied, x_min, y_min, resolution).inflate(clearance)

    def harvest_route(self) -> np.ndarray:
        """Waypoints that leave the charger, enter the greenhouse and sweep every aisle."""
        x_left = (self.footprint[0] + self.plant_columns[0]) / 2 - 0.06
        x_right = self.plant_columns[-1] + 0.3
        aisles = [(a + b) / 2 for a, b in zip(self.plant_rows[:-1], self.plant_rows[1:])]
        points = [self.charge_point, (x_left, self.footprint[2] - 0.5)]
        for i, y in enumerate(aisles):
            ends = (x_left, x_right) if i % 2 == 0 else (x_right, x_left)
            points += [(ends[0], y), (ends[1], y)]
        return np.array(points, dtype=float)
