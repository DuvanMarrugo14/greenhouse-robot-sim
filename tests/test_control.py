import numpy as np
import pytest

from greenhouse_sim import DifferentialDrive, Greenhouse, follow_path, go_to_pose


def test_follows_a_circle_closely():
    angles = np.linspace(0, 2 * np.pi, 200)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    result = follow_path(circle, speed=0.3)
    assert result.reached
    assert result.mse < 1e-3
    assert np.allclose(result.point[-1], circle[-1], atol=0.03)


def test_recovers_from_an_initial_offset():
    path = np.array([[0.0, 0.0], [3.0, 0.0]])
    result = follow_path(path, start=(0.0, 0.5, 0.0))
    assert result.reached
    assert abs(result.error[-1]).max() < 0.03


def test_sweeps_the_harvest_route():
    world = Greenhouse.default()
    route = world.harvest_route()
    result = follow_path(route)
    assert result.reached
    assert np.hypot(*result.error.T).max() < 0.1


def test_wheel_speeds_match_body_velocities():
    robot = DifferentialDrive(wheel_radius=0.1, track=0.4)
    left, right = robot.wheel_speeds(np.array([0.5]), np.array([1.0]))
    assert robot.wheel_radius * (left + right) / 2 == pytest.approx(0.5)
    assert robot.wheel_radius * (right - left) / robot.track == pytest.approx(1.0)


def test_go_to_pose_reaches_position_and_heading():
    result = go_to_pose((0.0, 1.0, np.pi / 2), start=(0.0, 0.0, 0.0))
    assert result.reached
    x, y, phi = result.pose[-1]
    assert np.hypot(x, y - 1.0) < 0.03
    assert abs(phi - np.pi / 2) < 0.1


def test_metrics_are_consistent():
    result = follow_path(np.array([[0.0, 0.0], [2.0, 0.0]]), start=(0.0, 0.2, 0.0))
    errors = np.hypot(*result.error.T)
    assert result.mse == pytest.approx(np.mean(errors**2))
    assert result.iae == pytest.approx(errors.sum() * result.dt)
