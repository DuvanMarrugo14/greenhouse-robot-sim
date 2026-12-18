from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

Point = tuple[float, float]


@dataclass
class OccupancyGrid:
    """2D map where `occupied[row, col]` is True for blocked cells.

    Row 0 is the bottom of the map (y_min) and column 0 is the left (x_min).
    Positions are given in meters.
    """

    occupied: np.ndarray
    x_min: float
    y_min: float
    resolution: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.occupied.shape

    @property
    def x_max(self) -> float:
        return self.x_min + self.shape[1] * self.resolution

    @property
    def y_max(self) -> float:
        return self.y_min + self.shape[0] * self.resolution

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.x_min, self.x_max, self.y_min, self.y_max

    def index(self, x: float, y: float) -> tuple[int, int]:
        col = int(np.floor((x - self.x_min) / self.resolution))
        row = int(np.floor((y - self.y_min) / self.resolution))
        return row, col

    def position(self, row: int, col: int) -> Point:
        return (
            self.x_min + (col + 0.5) * self.resolution,
            self.y_min + (row + 0.5) * self.resolution,
        )

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x < self.x_max and self.y_min <= y < self.y_max

    def is_free(self, x: float, y: float) -> bool:
        if not self.contains(x, y):
            return False
        row, col = self.index(x, y)
        return not self.occupied[row, col]

    def segment_is_free(self, start: Point, end: Point) -> bool:
        """True if every cell the straight segment passes through is free."""
        if not (self.is_free(*start) and self.is_free(*end)):
            return False
        x0 = (start[0] - self.x_min) / self.resolution
        y0 = (start[1] - self.y_min) / self.resolution
        dx = (end[0] - start[0]) / self.resolution
        dy = (end[1] - start[1]) / self.resolution
        col, row = int(np.floor(x0)), int(np.floor(y0))
        end_col, end_row = self.index(*end)[1], self.index(*end)[0]
        step_c, step_r = int(np.sign(dx)), int(np.sign(dy))
        t_max_c = ((col + (step_c > 0)) - x0) / dx if dx else np.inf
        t_max_r = ((row + (step_r > 0)) - y0) / dy if dy else np.inf
        t_delta_c = abs(1 / dx) if dx else np.inf
        t_delta_r = abs(1 / dy) if dy else np.inf
        while (row, col) != (end_row, end_col):
            if t_max_c < t_max_r:
                col += step_c
                t_max_c += t_delta_c
            elif t_max_r < t_max_c:
                row += step_r
                t_max_r += t_delta_r
            else:
                if self.occupied[row + step_r, col] or self.occupied[row, col + step_c]:
                    return False
                col += step_c
                row += step_r
                t_max_c += t_delta_c
                t_max_r += t_delta_r
            if min(t_max_c, t_max_r) > 1.0 + 1e-9 and (row, col) != (end_row, end_col):
                return not self.occupied[end_row, end_col]
            if self.occupied[row, col]:
                return False
        return True

    def path_is_free(self, path: np.ndarray) -> bool:
        return all(self.segment_is_free(tuple(a), tuple(b)) for a, b in zip(path[:-1], path[1:]))

    def inflate(self, radius: float) -> OccupancyGrid:
        """Grows every obstacle by `radius` meters, e.g. to account for the robot's size."""
        cells = int(np.ceil(radius / self.resolution))
        if cells <= 0:
            return OccupancyGrid(self.occupied.copy(), self.x_min, self.y_min, self.resolution)
        yy, xx = np.mgrid[-cells : cells + 1, -cells : cells + 1]
        disk = xx**2 + yy**2 <= cells**2
        grown = ndimage.binary_dilation(self.occupied, structure=disk)
        return OccupancyGrid(grown, self.x_min, self.y_min, self.resolution)

    def obstacle_boxes(self) -> list[tuple[float, float, float, float]]:
        """Bounding box (x_min, y_min, x_max, y_max) of each connected obstacle."""
        labels, _ = ndimage.label(self.occupied)
        boxes = []
        for rows, cols in ndimage.find_objects(labels):
            boxes.append((
                self.x_min + cols.start * self.resolution,
                self.y_min + rows.start * self.resolution,
                self.x_min + cols.stop * self.resolution,
                self.y_min + rows.stop * self.resolution,
            ))
        return boxes

    @classmethod
    def from_image(
        cls,
        path: str | Path,
        bounds: tuple[float, float, float, float],
        threshold: int = 200,
        crop_to_frame: bool = False,
    ) -> OccupancyGrid:
        """Builds a grid from a top-down image where dark pixels are obstacles.

        `bounds` is (x_min, x_max, y_min, y_max) in meters, covering the whole
        image. With `crop_to_frame`, the image is first cropped to the largest
        dark region, which is useful for screenshots that draw a frame around
        the map. Cells must be square, so the image is resampled if needed.
        """
        image = ImageOps.grayscale(Image.open(path))
        dark = np.array(image) < threshold
        if crop_to_frame:
            labels, count = ndimage.label(dark)
            if count:
                sizes = ndimage.sum(dark, labels, range(1, count + 1))
                rows, cols = ndimage.find_objects(labels)[int(np.argmax(sizes))]
                dark = dark[rows, cols]

        x_min, x_max, y_min, y_max = bounds
        height, width = dark.shape
        resolution = (x_max - x_min) / width
        target_rows = max(1, round((y_max - y_min) / resolution))
        if target_rows != height:
            resized = Image.fromarray(dark.astype(np.uint8) * 255).resize((width, target_rows), Image.NEAREST)
            dark = np.array(resized) > 0
        return cls(np.flipud(dark), x_min, y_min, resolution)
