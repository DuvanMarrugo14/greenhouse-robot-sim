import numpy as np
import pytest

from greenhouse_sim import Greenhouse, OccupancyGrid, follow_path
from greenhouse_sim.viewer import Simulator


def test_top_view_image_gives_back_the_obstacles(tmp_path):
    world = Greenhouse.default()
    Simulator.top_view_image(world, tmp_path / "top.png", pixels_per_meter=20)
    from_image = OccupancyGrid.from_image(tmp_path / "top.png", world.bounds)
    expected = world.occupancy_grid(resolution=from_image.resolution, clearance=0.0)
    assert from_image.shape == expected.shape
    disagreement = np.mean(from_image.occupied != expected.occupied)
    assert disagreement < 0.01


def test_screenshot_and_gif(tmp_path):
    world = Greenhouse.default()
    path = np.array([[0.0, -2.0], [0.0, -1.0]])
    result = follow_path(path)
    Simulator(world, off_screen=True, window_size=(320, 200)).screenshot(tmp_path / "scene.png", result, path)
    Simulator(world, off_screen=True, window_size=(320, 200)).save_gif(result, tmp_path / "run.gif", fps=5)
    assert (tmp_path / "scene.png").stat().st_size > 0
    assert (tmp_path / "run.gif").stat().st_size > 0


def test_uses_stl_models_when_given(tmp_path):
    (tmp_path / "objects").mkdir()
    (tmp_path / "robot").mkdir()
    import pyvista as pv

    pv.Cube(x_length=600, y_length=500, z_length=300).save(tmp_path / "objects" / "container.stl")
    pv.Cube(x_length=900, y_length=600, z_length=400).save(tmp_path / "robot" / "Husky.stl")
    world = Greenhouse.default()
    result = follow_path(np.array([[0.0, -2.0], [0.0, -1.0]]))
    sim = Simulator(world, off_screen=True, window_size=(320, 200), stl_dir=tmp_path)
    sim.screenshot(tmp_path / "scene.png", result)
    assert (tmp_path / "scene.png").stat().st_size > 0


def test_models_stand_on_the_ground_centered_on_their_object():
    import pyvista as pv

    from greenhouse_sim.viewer import MODELS_DIR, STL_LAYOUT, Scene, load_model

    for name, (file, scale, rot_x, rot_z, _) in STL_LAYOUT.items():
        x0, x1, y0, y1, z0, z1 = load_model(MODELS_DIR / file, scale, rot_x, rot_z).bounds
        assert z0 == pytest.approx(0.0, abs=1e-6), name
        assert (x0 + x1) / 2 == pytest.approx(0.0, abs=1e-6), name
        assert (y0 + y1) / 2 == pytest.approx(0.0, abs=1e-6), name

    plotter = pv.Plotter(off_screen=True, window_size=(320, 200))
    world = Greenhouse.default()
    scene = Scene(plotter, world)
    scene.show_path(world.harvest_route())
    scene.show_markers(world.harvest_route()[[0, -1]], heading=0.0)
    scene.set_robot_pose(np.array([0.0, -2.0, 0.0]))
    scene.set_trail(np.array([[0.0, -2.0], [0.0, -1.5], [0.2, -1.0]]))
    scene.set_world(Greenhouse.open_field())
    scene.view_top()
    plotter.screenshot()
    plotter.close()
