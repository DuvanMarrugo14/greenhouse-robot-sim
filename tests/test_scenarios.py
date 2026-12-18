import numpy as np
import pytest

from greenhouse_sim import PlanningError, follow_path
from greenhouse_sim.scenarios import PLANNERS, plan_route, scenarios


@pytest.fixture(scope="module")
def all_scenarios():
    return scenarios()


@pytest.mark.parametrize("planner", ["RRT", "A*"])
def test_route_visits_every_waypoint_in_order(all_scenarios, planner):
    world = all_scenarios["Custom points"].world
    grid = world.occupancy_grid()
    points = np.array([world.charge_point, (2.6, -0.6), world.deposit_point])
    path = plan_route(grid, points, planner, seed=3)
    assert grid.path_is_free(path)
    for point in points:
        assert np.hypot(*(path - point).T).min() < 1e-9
    hits = [int(np.argmin(np.hypot(*(path - p).T))) for p in points]
    assert hits == sorted(hits)


def test_route_needs_two_points(all_scenarios):
    grid = all_scenarios["Custom points"].world.occupancy_grid()
    with pytest.raises(PlanningError):
        plan_route(grid, np.array([[0.0, -2.0]]))


@pytest.mark.parametrize("name", list(scenarios()))
def test_scenarios_are_ready_to_run(all_scenarios, name):
    s = all_scenarios[name]
    if s.kind == "pose" or (s.path is None and len(s.points) == 0):
        return
    grid = s.world.occupancy_grid(clearance=s.clearance)
    path = s.path if s.path is not None else plan_route(grid, s.points, s.planner, seed=1)
    if s.path is None:
        assert grid.path_is_free(path)
    assert follow_path(path).reached


def test_planner_names():
    assert PLANNERS == ("RRT", "A*", "Straight lines")
