import numpy as np
import pytest

from greenhouse_sim import Greenhouse, OccupancyGrid, PlanningError, astar, path_length, resample, rrt, shortcut


@pytest.fixture(scope="module")
def world():
    return Greenhouse.default()


@pytest.fixture(scope="module")
def grid(world):
    return world.occupancy_grid()


def test_grid_marks_obstacles(world, grid):
    crate = next(o for o in world.objects if o.name == "crate")
    assert not grid.is_free(crate.x, crate.y)
    assert grid.is_free(*world.charge_point)
    assert not grid.is_free(100.0, 0.0)


def test_segment_check_never_misses_an_obstacle(grid):
    rng = np.random.default_rng(0)
    x_min, x_max, y_min, y_max = grid.bounds
    for _ in range(300):
        a, b = rng.uniform((x_min, y_min), (x_max, y_max), size=(2, 2))
        if grid.segment_is_free(tuple(a), tuple(b)):
            samples = a + np.linspace(0, 1, 2000)[:, None] * (b - a)
            assert all(grid.is_free(x, y) for x, y in samples)


def test_astar_finds_a_free_path(world, grid):
    path = astar(grid, world.charge_point, world.deposit_point)
    assert np.allclose(path[0], world.charge_point)
    assert np.allclose(path[-1], world.deposit_point)
    assert grid.path_is_free(path)


@pytest.mark.parametrize("seed", range(5))
def test_rrt_and_shortcut_stay_collision_free(world, grid, seed):
    path = rrt(grid, world.charge_point, world.deposit_point, seed=seed)
    smooth = shortcut(path, grid, seed=seed)
    assert grid.path_is_free(path)
    assert grid.path_is_free(smooth)
    assert path_length(smooth) <= path_length(path) + 1e-9
    assert np.allclose(smooth[0], path[0]) and np.allclose(smooth[-1], path[-1])


def test_planners_reject_blocked_goal(world, grid):
    crate = next(o for o in world.objects if o.name == "crate")
    with pytest.raises(PlanningError):
        astar(grid, world.charge_point, (crate.x, crate.y))
    with pytest.raises(PlanningError):
        rrt(grid, world.charge_point, (crate.x, crate.y))


def test_resample_keeps_ends_and_spacing():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    points = resample(path, spacing=0.1)
    assert np.allclose(points[0], path[0]) and np.allclose(points[-1], path[-1])
    assert np.allclose(np.hypot(*np.diff(points, axis=0).T)[:-1], 0.1)


def test_grid_from_image_matches_geometry(tmp_path):
    image = np.full((50, 100), 255, dtype=np.uint8)
    image[10:20, 30:40] = 0
    from PIL import Image

    Image.fromarray(image).save(tmp_path / "map.png")
    grid = OccupancyGrid.from_image(tmp_path / "map.png", bounds=(0.0, 10.0, 0.0, 5.0))
    assert grid.shape == (50, 100)
    (x0, y0, x1, y1), = grid.obstacle_boxes()
    assert (x0, x1) == pytest.approx((3.0, 4.0))
    assert (y0, y1) == pytest.approx((3.0, 4.0))
