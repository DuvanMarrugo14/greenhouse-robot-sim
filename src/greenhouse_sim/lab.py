"""Interactive lab: pick a scenario, plan a route, choose a controller and tune it while the robot drives."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

from greenhouse_sim.control import MPC, DifferentialDrive, Lyapunov, PoseControl, PurePursuit, Simulation
from greenhouse_sim.planning import PlanningError, path_length
from greenhouse_sim.scenarios import PLANNERS, Scenario, plan_route, scenarios
from greenhouse_sim.viewer import Scene

FRAME_MS = 30
PLAYBACK = {"0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0, "5x": 5.0, "10x": 10.0}


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    low: float
    high: float
    step: float
    decimals: int = 2


CONTROLLERS = {
    "Lyapunov": (Lyapunov, [
        Param("kx", "Gain kx", 0.5, 0.0, 5.0, 0.05),
        Param("ky", "Gain ky", 0.5, 0.0, 5.0, 0.05),
    ]),
    "Pure pursuit": (PurePursuit, [
        Param("lookahead", "Lookahead [m]", 0.4, 0.05, 2.0, 0.05),
    ]),
    "MPC": (MPC, [
        Param("horizon", "Horizon [steps]", 10, 1, 30, 1, 0),
        Param("q", "Tracking weight q", 5.0, 0.0, 100.0, 0.5),
        Param("r", "Smoothness weight r", 0.5, 0.0, 20.0, 0.1),
    ]),
    "Pose": (PoseControl, [
        Param("k1", "Gain k1", 0.2, 0.0, 2.0, 0.02),
        Param("k2", "Gain k2", 0.2, 0.0, 2.0, 0.02),
    ]),
}
PATH_CONTROLLERS = ["Lyapunov", "Pure pursuit", "MPC"]

STYLE = """
QWidget { background: #1f2124; color: #d8dadd; font-size: 9pt; }
QGroupBox { border: 1px solid #34373c; border-radius: 4px; margin-top: 16px; padding: 8px 6px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #8fb8a0; font-weight: bold; }
QPushButton { background: #33363b; border: 1px solid #44484e; border-radius: 3px; padding: 5px 8px; }
QPushButton:hover { background: #3d4147; }
QPushButton:checked { background: #2f6b4a; border-color: #3f8a60; }
QPushButton:disabled { color: #6b6f75; }
QSlider::groove:horizontal { height: 4px; background: #44484e; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; background: #8fb8a0; border-radius: 6px; }
QScrollArea { border: none; }
QScrollBar:vertical { background: #1f2124; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: #44484e; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QLabel#hint { color: #9a9ea4; }
QLabel#error { color: #ff7a6b; }
QLabel#value { font-family: Consolas, monospace; color: #f0f0f0; }
"""


class ParamRow(QtWidgets.QWidget):
    """A slider and a spin box bound together."""

    changed = QtCore.Signal(str, float)

    def __init__(self, param: Param, value: float | None = None):
        super().__init__()
        self.param = param
        self.ticks = int(round((param.high - param.low) / param.step))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, self.ticks)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(param.low, param.high)
        self.spin.setSingleStep(param.step)
        self.spin.setDecimals(param.decimals)
        self.spin.setFixedWidth(64)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider)
        layout.addWidget(self.spin)
        self.slider.valueChanged.connect(lambda k: self.spin.setValue(param.low + k * param.step))
        self.spin.valueChanged.connect(self._spin_changed)
        self.spin.setValue(param.default if value is None else value)
        self._spin_changed(self.spin.value())

    def _spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((value - self.param.low) / self.param.step)))
        self.slider.blockSignals(False)
        self.changed.emit(self.param.name, int(round(value)) if self.param.decimals == 0 else value)

    def value(self) -> float:
        v = self.spin.value()
        return int(round(v)) if self.param.decimals == 0 else v


class Lab(QtWidgets.QMainWindow):
    def __init__(self, simple: bool = False):
        super().__init__()
        self.setWindowTitle("Greenhouse robot lab")
        area = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, int(area.width() * 0.95)), min(1000, int(area.height() * 0.95)))
        self.scenarios = scenarios()
        self.scenario: Scenario = next(iter(self.scenarios.values()))
        self.points = np.empty((0, 2))
        self.path: np.ndarray | None = None
        self.sim: Simulation | None = None
        self.running = False
        self._carry = 0.0
        self._controller_values: dict[str, dict[str, float]] = {}
        self.start_pose = self.scenario.start
        self.goal_pose = self.scenario.goal

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#e9eef3", top="#7c98b6")
        self.plotter.enable_anti_aliasing("ssaa")
        self.scene = Scene(self.plotter, self.scenario.world, simple=simple)
        self.plotter.track_click_position(self._on_right_click, side="right")

        panel = self._build_panel()
        plots = self._build_plots()
        center = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        center.addWidget(self.plotter.interactor)
        center.addWidget(plots)
        center.setStretchFactor(0, 4)
        center.setStretchFactor(1, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(320)
        root = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(root)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(scroll)
        layout.addWidget(center, 1)
        self.setCentralWidget(root)

        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.toggle_run)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+R"), self, activated=self.reset)
        self.timer = QtCore.QTimer(self, interval=FRAME_MS, timeout=self._tick)
        self.timer.start()
        self.load_scenario(self.scenario.name)

    def _build_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)

        box, form = _group("Scenario")
        self.scenario_box = QtWidgets.QComboBox()
        self.scenario_box.addItems(list(self.scenarios))
        self.scenario_box.currentTextChanged.connect(self.load_scenario)
        self.description = _label("", "hint")
        form.addRow(self.scenario_box)
        form.addRow(self.description)
        layout.addWidget(box)

        self.route_box, form = _group("Route")
        self.planner_box = QtWidgets.QComboBox()
        self.planner_box.addItems(PLANNERS)
        self.seed_box = QtWidgets.QSpinBox()
        self.seed_box.setRange(0, 9999)
        self.seed_box.setValue(1)
        self.smooth_box = QtWidgets.QCheckBox("Shortcut smoothing")
        self.smooth_box.setChecked(True)
        self.clearance_box = QtWidgets.QDoubleSpinBox()
        self.clearance_box.setRange(0.0, 0.6)
        self.clearance_box.setSingleStep(0.05)
        self.clearance_box.setSuffix(" m")
        self.planner_box.currentTextChanged.connect(lambda _: self.replan())
        self.seed_box.valueChanged.connect(lambda _: self.replan())
        self.smooth_box.toggled.connect(lambda _: self.replan())
        self.clearance_box.valueChanged.connect(lambda _: self.replan())
        self.edit_button = QtWidgets.QPushButton("Edit points", checkable=True)
        undo = QtWidgets.QPushButton("Undo", clicked=self.undo_point)
        clear = QtWidgets.QPushButton("Clear", clicked=self.clear_points)
        buttons = _row(self.edit_button, undo, clear)
        self.route_info = _label("", "hint")
        self.route_error = _label("", "error")
        form.addRow("Planner", self.planner_box)
        form.addRow("RRT seed", self.seed_box)
        form.addRow("Clearance", self.clearance_box)
        form.addRow(self.smooth_box)
        form.addRow(buttons)
        form.addRow(self.route_info)
        form.addRow(self.route_error)
        layout.addWidget(self.route_box)

        self.pose_box, form = _group("Start and goal")
        self.pose_fields = {}
        for key, label, low, high in [
            ("sx", "Start x [m]", -3, 3), ("sy", "Start y [m]", -3, 3), ("sphi", "Start heading [°]", -180, 180),
            ("gx", "Goal x [m]", -3, 3), ("gy", "Goal y [m]", -3, 3), ("gphi", "Goal heading [°]", -180, 180),
        ]:
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(0.1 if "heading" not in label else 5)
            spin.valueChanged.connect(lambda _: self._pose_changed())
            self.pose_fields[key] = spin
            form.addRow(label, spin)
        layout.addWidget(self.pose_box)

        box, form = _group("Controller")
        self.controller_box = QtWidgets.QComboBox()
        self.controller_box.currentTextChanged.connect(self._controller_changed)
        form.addRow(self.controller_box)
        self.params_widget = QtWidgets.QWidget()
        self.params_form = QtWidgets.QFormLayout(self.params_widget)
        self.params_form.setContentsMargins(0, 0, 0, 0)
        form.addRow(self.params_widget)
        self.speed_row = ParamRow(Param("speed", "", 0.5, 0.05, 1.0, 0.05))
        self.speed_row.changed.connect(self._set_controller_param)
        self.speed_label = QtWidgets.QLabel("Speed [m/s]")
        form.addRow(self.speed_label, self.speed_row)
        layout.addWidget(box)

        box, form = _group("Robot")
        self.robot_rows = {}
        for param, live in [
            (Param("max_speed", "Max speed [m/s]", 1.0, 0.1, 2.0, 0.05), True),
            (Param("max_turn_rate", "Max turn rate [rad/s]", 2.5, 0.2, 6.0, 0.1), True),
            (Param("offset", "Control point offset [m]", 0.07, 0.01, 0.5, 0.01), False),
            (Param("dt", "Time step [s]", 0.1, 0.01, 0.5, 0.01), False),
        ]:
            row = ParamRow(param)
            row.changed.connect(self._robot_changed)
            self.robot_rows[param.name] = row
            form.addRow(param.label, row)
        layout.addWidget(box)

        box, form = _group("Simulation")
        self.play_button = QtWidgets.QPushButton("▶  Play", clicked=self.toggle_run)
        step = QtWidgets.QPushButton("Step", clicked=self.step_once)
        reset = QtWidgets.QPushButton("Reset", clicked=self.reset)
        form.addRow(_row(self.play_button, step, reset))
        self.playback_box = QtWidgets.QComboBox()
        self.playback_box.addItems(list(PLAYBACK))
        self.playback_box.setCurrentText("2x")
        form.addRow("Playback", self.playback_box)
        layout.addWidget(box)

        box, form = _group("View")
        iso = QtWidgets.QPushButton("Iso", clicked=lambda: self._set_view("iso"))
        top = QtWidgets.QPushButton("Top", clicked=lambda: self._set_view("top"))
        self.follow_button = QtWidgets.QPushButton("Follow", checkable=True)
        form.addRow(_row(iso, top, self.follow_button))
        layout.addWidget(box)

        box, form = _group("Info")
        self.info = {}
        for key in ("State", "Time", "Error", "MSE", "IAE", "Progress", "Path length"):
            self.info[key] = _label("–", "value")
            form.addRow(key, self.info[key])
        layout.addWidget(box)

        layout.addWidget(_label("Space: play / pause   Ctrl+R: reset\nRight-click in the 3D view adds points while “Edit points” is on.", "hint"))
        layout.addStretch(1)
        return panel

    def _build_plots(self) -> QtWidgets.QWidget:
        pg.setConfigOptions(antialias=True, background="#1f2124", foreground="#c8cacd")
        widget = pg.GraphicsLayoutWidget()
        widget.setMinimumHeight(200)
        self.curves = {}
        specs = [
            ("Position error [m]", 0.02, [("ex", "#e8a33d"), ("ey", "#5fb0e8")]),
            ("Velocities", 0.5, [("u [m/s]", "#7fd18b"), ("w [rad/s]", "#e86a5f")]),
            ("Wheel speeds [rad/s]", 1.0, [("left", "#b28be8"), ("right", "#e8d15f")]),
        ]
        font = QtGui.QFont()
        font.setPointSize(8)
        for col, (title, min_range, series) in enumerate(specs):
            plot = widget.addPlot(row=0, col=col)
            plot.setLimits(minYRange=min_range)
            plot.setTitle(title, size="10pt")
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.addLegend(offset=(-10, 5), labelTextSize="8pt")
            for axis in ("left", "bottom"):
                plot.getAxis(axis).setTickFont(font)
            plot.setLabel("bottom", "t [s]", **{"font-size": "8pt"})
            for name, color in series:
                self.curves[name] = plot.plot(name=name, pen=pg.mkPen(color, width=2))
        return widget

    def load_scenario(self, name: str) -> None:
        self.pause()
        previous_world = self.scene.world
        self.scenario = self.scenarios[name]
        s = self.scenario
        self.description.setText(s.description)
        self.route_error.setText("")
        if s.world is not previous_world:
            self.scene.set_world(s.world)
        self.route_box.setVisible(s.kind == "path" and s.path is None)
        self.pose_box.setVisible(s.kind == "pose")
        starts_empty = s.points is not None and len(s.points) == 0
        self.edit_button.setChecked(s.kind == "pose" or starts_empty)
        self.edit_button.setEnabled(s.editable)

        names = ["Pose"] if s.kind == "pose" else PATH_CONTROLLERS
        current = self.controller_box.currentText()
        self.controller_box.blockSignals(True)
        self.controller_box.clear()
        self.controller_box.addItems(names)
        self.controller_box.setCurrentText(current if current in names else names[0])
        self.controller_box.blockSignals(False)
        self._build_param_rows()

        if s.kind == "pose":
            for key, value in zip(("sx", "sy", "sphi", "gx", "gy", "gphi"), (*s.start, *s.goal)):
                field = self.pose_fields[key]
                field.blockSignals(True)
                field.setValue(np.degrees(value) if key.endswith("phi") else value)
                field.blockSignals(False)
            self.path = None
            self.scene.show_path(None)
            self._pose_changed()
            return
        if s.path is not None:
            self.points = np.empty((0, 2))
            self.path = s.path
            self.scene.show_markers(None)
            self.scene.show_path(self.path)
            self.rebuild()
            return
        self.points = np.array(s.points, dtype=float)
        self.planner_box.blockSignals(True)
        self.planner_box.setCurrentText(s.planner)
        self.planner_box.blockSignals(False)
        self.clearance_box.blockSignals(True)
        self.clearance_box.setValue(s.clearance)
        self.clearance_box.blockSignals(False)
        self.replan()

    def replan(self) -> None:
        s = self.scenario
        if s.kind != "path" or s.path is not None:
            return
        self.pause()
        self.route_error.setText("")
        self.grid = s.world.occupancy_grid(clearance=self.clearance_box.value())
        self.scene.show_markers(self.points)
        self.path = None
        if len(self.points) < 2:
            self.scene.show_path(None)
            self.route_info.setText("Right-click on the ground to add a start and a goal." if not len(self.points) else "Now add the goal.")
            self.rebuild()
            return
        try:
            self.path = plan_route(self.grid, self.points, self.planner_box.currentText(), self.seed_box.value(), self.smooth_box.isChecked())
            if self.planner_box.currentText() == "Straight lines" and not self.grid.path_is_free(self.path):
                self.route_error.setText("Some straight segments cross an obstacle margin.")
        except PlanningError as error:
            self.route_error.setText(str(error))
        except Exception as error:
            self.route_error.setText(f"{type(error).__name__}: {error}")
        self.scene.show_path(self.path)
        n = len(self.points)
        self.route_info.setText(
            f"{n} point{'s' * (n != 1)}" + (f" · path {path_length(self.path):.2f} m" if self.path is not None else "")
        )
        self.rebuild()

    def _on_right_click(self, position) -> None:
        if not self.edit_button.isChecked() or not self.scenario.editable:
            return
        x, y = float(position[0]), float(position[1])
        if self.scenario.kind == "pose":
            self.pose_fields["gx"].setValue(x)
            self.pose_fields["gy"].setValue(y)
            return
        grid = self.scenario.world.occupancy_grid(clearance=self.clearance_box.value())
        if not grid.is_free(x, y):
            self.route_error.setText(f"({x:.2f}, {y:.2f}) is inside an obstacle or its clearance.")
            return
        self.points = np.vstack([self.points, [x, y]])
        self.replan()

    def undo_point(self) -> None:
        if len(self.points):
            self.points = self.points[:-1]
            self.replan()

    def clear_points(self) -> None:
        self.points = np.empty((0, 2))
        self.edit_button.setChecked(True)
        self.replan()

    def _pose_changed(self) -> None:
        f = {k: w.value() for k, w in self.pose_fields.items()}
        self.start_pose = (f["sx"], f["sy"], np.radians(f["sphi"]))
        self.goal_pose = (f["gx"], f["gy"], np.radians(f["gphi"]))
        self.scene.show_markers(np.array([self.start_pose[:2], self.goal_pose[:2]]), heading=self.goal_pose[2])
        self.rebuild()

    def _build_param_rows(self) -> None:
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        name = self.controller_box.currentText()
        saved = self._controller_values.setdefault(name, {})
        for param in CONTROLLERS[name][1]:
            row = ParamRow(param, saved.get(param.name))
            row.changed.connect(self._set_controller_param)
            self.params_form.addRow(param.label, row)
        is_path = name in PATH_CONTROLLERS
        self.speed_row.setVisible(is_path)
        self.speed_label.setVisible(is_path)

    def _controller_changed(self, name: str) -> None:
        if not name:
            return
        self._build_param_rows()
        self.rebuild()

    def _set_controller_param(self, name: str, value: float) -> None:
        self._controller_values.setdefault(self.controller_box.currentText(), {})[name] = value
        if self.sim is not None and hasattr(self.sim.controller, name):
            setattr(self.sim.controller, name, value)

    def _make_controller(self):
        name = self.controller_box.currentText()
        cls, params = CONTROLLERS[name]
        values = {p.name: self._controller_values.get(name, {}).get(p.name, p.default) for p in params}
        if name == "Pose":
            return cls(start=self.start_pose, **values)
        return cls(speed=self.speed_row.value(), **values)

    def _robot(self) -> DifferentialDrive:
        return DifferentialDrive(
            offset=self.robot_rows["offset"].value(),
            max_speed=self.robot_rows["max_speed"].value(),
            max_turn_rate=self.robot_rows["max_turn_rate"].value(),
        )

    def _robot_changed(self, name: str, value: float) -> None:
        if self.sim is None:
            return
        if name in ("max_speed", "max_turn_rate"):
            self.sim.robot = replace(self.sim.robot, **{name: value})
        else:
            self.rebuild()

    def rebuild(self) -> None:
        """Creates a new simulation from the current settings and puts the robot at the start."""
        self.pause()
        self.sim = None
        if self.scenario.kind == "pose":
            target = self.goal_pose
        elif self.path is not None and len(self.path) >= 2:
            target = self.path
        else:
            self.scene.hide_robot()
            self.scene.clear_trail()
            self._update_view()
            return
        self.sim = Simulation(
            self._make_controller(), target, self._robot(), dt=self.robot_rows["dt"].value(), max_time=900.0
        )
        self.scene.clear_trail()
        self._update_view()

    def reset(self) -> None:
        self.rebuild()

    def pause(self) -> None:
        self.running = False
        if hasattr(self, "play_button"):
            self.play_button.setText("▶  Play")

    def toggle_run(self) -> None:
        if self.sim is None:
            return
        if self.sim.finished:
            self.rebuild()
        self.running = not self.running
        self.play_button.setText("❚❚  Pause" if self.running else "▶  Play")
        self._carry = 0.0

    def step_once(self) -> None:
        if self.sim is not None:
            self.pause()
            self.sim.step()
            self._update_view()

    def _tick(self) -> None:
        if not self.running or self.sim is None:
            return
        self._carry += PLAYBACK[self.playback_box.currentText()] * FRAME_MS / 1000 / self.sim.dt
        steps, self._carry = int(self._carry), self._carry - int(self._carry)
        for _ in range(steps):
            if not self.sim.step():
                self.pause()
                break
        self._update_view()

    def _set_view(self, view: str) -> None:
        self.follow_button.setChecked(False)
        if view == "top":
            self.scene.view_top()
        else:
            self.scene.view_iso()
        self.plotter.render()

    def _update_view(self) -> None:
        sim = self.sim
        if sim is None:
            for curve in self.curves.values():
                curve.setData([], [])
            for label in self.info.values():
                label.setText("–")
            self.info["State"].setText("No route" if self.scenario.kind == "path" else "–")
            self.plotter.render()
            return
        self.scene.set_robot_pose(sim.pose)
        self.scene.set_trail(np.array(sim.points))
        if self.follow_button.isChecked():
            self.scene.view_follow(sim.pose)

        n = len(sim.us)
        t = np.arange(n) * sim.dt
        if n:
            error = np.array(sim.references) - np.array(sim.points[:-1])
            u, w = np.array(sim.us), np.array(sim.ws)
            left, right = sim.robot.wheel_speeds(u, w)
            for key, data in (("ex", error[:, 0]), ("ey", error[:, 1]), ("u [m/s]", u), ("w [rad/s]", w), ("left", left), ("right", right)):
                self.curves[key].setData(t, data)
            norm = np.hypot(*error.T)
            self.info["Error"].setText(f"{100 * norm[-1]:.2f} cm")
            if self.scenario.kind == "path":
                self.info["MSE"].setText(f"{np.mean(norm**2):.2e} m²")
                self.info["IAE"].setText(f"{np.sum(norm) * sim.dt:.3f} m·s")
        else:
            for curve in self.curves.values():
                curve.setData([], [])
            for key in ("Error", "MSE", "IAE"):
                self.info[key].setText("–")
        state = "Goal reached" if sim.reached else "Time limit" if sim.finished else "Running" if self.running else "Paused" if n else "Ready"
        self.info["State"].setText(state)
        self.info["Time"].setText(f"{sim.time:.1f} s")
        ref = getattr(sim.controller, "ref", None)
        if ref is not None:
            total = ref.remaining[0] or 1.0
            self.info["Progress"].setText(f"{100 * (1 - ref.remaining[ref.index] / total):.0f} %")
            self.info["Path length"].setText(f"{ref.remaining[0]:.2f} m")
        else:
            distance = np.hypot(*(np.array(self.goal_pose[:2]) - sim.pose[:2]))
            self.info["Progress"].setText(f"{distance:.2f} m to goal")
            self.info["Path length"].setText("–")
        self.plotter.render()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.plotter.close()
        super().closeEvent(event)


def apply_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    for role, color in [
        (QtGui.QPalette.Window, "#1f2124"),
        (QtGui.QPalette.WindowText, "#d8dadd"),
        (QtGui.QPalette.Base, "#2a2c30"),
        (QtGui.QPalette.AlternateBase, "#26282b"),
        (QtGui.QPalette.Text, "#e4e6e8"),
        (QtGui.QPalette.Button, "#33363b"),
        (QtGui.QPalette.ButtonText, "#d8dadd"),
        (QtGui.QPalette.Highlight, "#2f6b4a"),
        (QtGui.QPalette.HighlightedText, "#ffffff"),
        (QtGui.QPalette.ToolTipBase, "#2a2c30"),
        (QtGui.QPalette.ToolTipText, "#e4e6e8"),
    ]:
        palette.setColor(role, QtGui.QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def _group(title: str) -> tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
    box = QtWidgets.QGroupBox(title)
    form = QtWidgets.QFormLayout(box)
    form.setLabelAlignment(QtCore.Qt.AlignLeft)
    return box, form


def _label(text: str, kind: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setObjectName(kind)
    label.setWordWrap(True)
    return label


def _row(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="greenhouse-lab", description="Interactive lab for planning and control.")
    parser.add_argument("--simple", action="store_true", help="Draw the scene with basic shapes instead of the STL models.")
    parser.add_argument("--scenario", help="Scenario to open first.")
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    apply_theme(app)
    lab = Lab(simple=args.simple)
    if args.scenario:
        lab.scenario_box.setCurrentText(args.scenario)
    lab.showMaximized()
    app.exec()


if __name__ == "__main__":
    main()
