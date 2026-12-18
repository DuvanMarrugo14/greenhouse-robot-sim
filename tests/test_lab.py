import os
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), reason="the lab needs a display"
)


@pytest.fixture(scope="module")
def lab():
    from qtpy import QtWidgets

    from greenhouse_sim.lab import Lab, apply_theme

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    apply_theme(app)
    window = Lab()
    window.show()
    yield window
    window.close()


def test_every_scenario_runs_to_the_goal(lab):
    for name in lab.scenarios:
        lab.scenario_box.setCurrentText(name)
        if lab.sim is None:
            continue
        while lab.sim.step():
            pass
        lab._update_view()
        assert lab.sim.reached, name
        assert lab.info["State"].text() == "Goal reached"


def test_right_click_adds_points_and_plans(lab):
    lab.scenario_box.setCurrentText("Custom points")
    assert lab.sim is None
    lab._on_right_click((-0.3, -1.4, 0.0))
    lab._on_right_click((6.0, 1.5, 0.0))
    assert lab.sim is not None and len(lab.points) == 2
    lab._on_right_click((0.7, 0.3, 0.0))
    assert len(lab.points) == 2
    assert "obstacle" in lab.route_error.text()
    lab.undo_point()
    assert lab.sim is None


def test_parameters_change_while_running(lab):
    lab.scenario_box.setCurrentText("Circle")
    lab.controller_box.setCurrentText("Lyapunov")
    lab.toggle_run()
    for _ in range(5):
        lab._tick()
    from qtpy import QtWidgets

    kx = lab.params_form.itemAt(0, QtWidgets.QFormLayout.FieldRole).widget()
    kx.spin.setValue(1.5)
    lab.robot_rows["max_speed"].spin.setValue(0.4)
    assert lab.running
    assert lab.sim.controller.kx == pytest.approx(1.5)
    assert lab.sim.robot.max_speed == pytest.approx(0.4)
    lab.pause()
    np.testing.assert_allclose(lab.sim.pose, lab.sim.poses[-1])
