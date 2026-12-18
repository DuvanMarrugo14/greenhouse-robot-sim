from __future__ import annotations

import heapq
import math

import numpy as np

from greenhouse_sim.grid import OccupancyGrid, Point


class PlanningError(RuntimeError):
    pass


def _check_endpoints(grid: OccupancyGrid, start: Point, goal: Point) -> None:
    for label, point in (("start", start), ("goal", goal)):
        if not grid.is_free(*point):
            raise PlanningError(f"The {label} {tuple(point)} is outside the map or inside an obstacle.")


def astar(grid: OccupancyGrid, start: Point, goal: Point) -> np.ndarray:
    """Shortest 8-connected path on the grid. Returns an (N, 2) array of waypoints in meters."""
    _check_endpoints(grid, start, goal)
    rows, cols = grid.shape
    s = grid.index(*start)
    g = grid.index(*goal)
    moves = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]

    def heuristic(cell: tuple[int, int]) -> float:
        dr, dc = abs(cell[0] - g[0]), abs(cell[1] - g[1])
        return (dr + dc) + (math.sqrt(2) - 2) * min(dr, dc)

    cost = {s: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    queue = [(heuristic(s), s)]
    closed = set()
    while queue:
        _, cell = heapq.heappop(queue)
        if cell == g:
            break
        if cell in closed:
            continue
        closed.add(cell)
        for dr, dc, step in moves:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols) or grid.occupied[nxt]:
                continue
            if dr and dc and (grid.occupied[cell[0] + dr, cell[1]] or grid.occupied[cell[0], cell[1] + dc]):
                continue
            new_cost = cost[cell] + step
            if new_cost < cost.get(nxt, math.inf):
                cost[nxt] = new_cost
                parent[nxt] = cell
                heapq.heappush(queue, (new_cost + heuristic(nxt), nxt))
    else:
        raise PlanningError("A* could not find a path between start and goal.")

    cells = [g]
    while cells[-1] != s:
        cells.append(parent[cells[-1]])
    points = [grid.position(*c) for c in reversed(cells)]
    points[0], points[-1] = tuple(start), tuple(goal)
    return np.array(points, dtype=float)


def rrt(
    grid: OccupancyGrid,
    start: Point,
    goal: Point,
    step: float = 0.25,
    max_iterations: int = 5000,
    goal_bias: float = 0.1,
    seed: int | None = None,
) -> np.ndarray:
    """Rapidly-exploring Random Tree. Returns an (N, 2) array of waypoints in meters.

    The tree grows `step` meters towards a random sample at each iteration,
    sampling the goal itself with probability `goal_bias`. The result is not
    optimal; pass it through `shortcut` to remove detours.
    """
    _check_endpoints(grid, start, goal)
    rng = np.random.default_rng(seed)
    x_min, x_max, y_min, y_max = grid.bounds
    nodes = np.empty((max_iterations + 2, 2))
    parents = np.full(max_iterations + 2, -1)
    nodes[0] = start
    count = 1
    goal_arr = np.asarray(goal, dtype=float)

    for _ in range(max_iterations):
        if rng.random() < goal_bias:
            sample = goal_arr
        else:
            sample = rng.uniform((x_min, y_min), (x_max, y_max))
        distances = np.hypot(*(nodes[:count] - sample).T)
        nearest = int(np.argmin(distances))
        if distances[nearest] < 1e-9:
            continue
        direction = (sample - nodes[nearest]) / distances[nearest]
        new = nodes[nearest] + direction * min(step, distances[nearest])
        if not grid.segment_is_free(tuple(nodes[nearest]), tuple(new)):
            continue
        nodes[count], parents[count] = new, nearest
        count += 1
        if np.hypot(*(goal_arr - new)) <= step and grid.segment_is_free(tuple(new), tuple(goal_arr)):
            nodes[count], parents[count] = goal_arr, count - 1
            count += 1
            break
    else:
        raise PlanningError(f"RRT did not reach the goal in {max_iterations} iterations.")

    path = [count - 1]
    while parents[path[-1]] != -1:
        path.append(parents[path[-1]])
    return nodes[path[::-1]].copy()


def path_length(path: np.ndarray) -> float:
    return float(np.sum(np.hypot(*np.diff(path, axis=0).T)))


def shortcut(path: np.ndarray, grid: OccupancyGrid, iterations: int = 300, seed: int | None = None) -> np.ndarray:
    """Removes detours by joining random pairs of points on the path when the straight line is free."""
    rng = np.random.default_rng(seed)
    path = np.asarray(path, dtype=float)
    for _ in range(iterations):
        if len(path) < 3:
            break
        segment_lengths = np.hypot(*np.diff(path, axis=0).T)
        cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        a, b = np.sort(rng.uniform(0, cumulative[-1], 2))
        i = int(np.searchsorted(cumulative, a, side="right")) - 1
        j = int(np.searchsorted(cumulative, b, side="right")) - 1
        if i >= j:
            continue
        p = _point_at(path, cumulative, i, a)
        q = _point_at(path, cumulative, j, b)
        if grid.segment_is_free(tuple(p), tuple(q)):
            path = np.vstack([path[: i + 1], p, q, path[j + 1 :]])
    return _drop_duplicates(path)


def _point_at(path: np.ndarray, cumulative: np.ndarray, index: int, distance: float) -> np.ndarray:
    length = cumulative[index + 1] - cumulative[index]
    ratio = 0.0 if length == 0 else (distance - cumulative[index]) / length
    return path[index] + ratio * (path[index + 1] - path[index])


def _drop_duplicates(path: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    keep = [0] + [i for i in range(1, len(path)) if np.hypot(*(path[i] - path[i - 1])) > tolerance]
    return path[keep]


def resample(path: np.ndarray, spacing: float = 0.01) -> np.ndarray:
    """Points every `spacing` meters along the path, keeping both ends."""
    path = np.asarray(path, dtype=float)
    cumulative = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    distances = np.append(np.arange(0.0, cumulative[-1], spacing), cumulative[-1])
    return np.column_stack([np.interp(distances, cumulative, path[:, k]) for k in (0, 1)])
