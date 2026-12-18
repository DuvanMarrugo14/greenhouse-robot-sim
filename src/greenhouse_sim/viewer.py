from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pyvista as pv

from greenhouse_sim.control import DifferentialDrive, TrackingResult
from greenhouse_sim.world import Box, Cylinder, Greenhouse

MODELS_DIR = Path(__file__).parent / "models"
GROUND = "#7a5534"
FIELD = "#8d9aa6"
FRAME = "#a7a7a7"
ROOF_HEIGHT = 2.1
TRAIL_HEIGHT = 0.03

# name: (file inside the models folder, scale, rotation about x, rotation about z, color)
# Each model is rotated, scaled, set on the ground and centered on its object in the world.
STL_LAYOUT = {
    "greenhouse": ("objects/greenhouse.stl", 0.0025, np.pi / 2, -np.pi / 2, "#9a9a9a"),
    "charger": ("objects/chargePoint.stl", 0.002, np.pi / 2, np.pi / 2, "#f08c1a"),
    "container": ("objects/container.stl", 0.0005, np.pi / 2, 0.0, "#7a7a7a"),
    "deposit": ("objects/deposit.stl", 0.0005, np.pi / 2, 0.0, "#e6c619"),
    "crate": ("obstacles/plastic.stl", 0.00045, 0.0, -np.pi / 2, "#1f3fbf"),
    "plant": ("plants/Bamboo.stl", 0.001, np.pi / 2, -np.pi / 2, "#2e8b3a"),
    "robot": ("robot/Husky.stl", 0.0005, np.pi / 2, 0.0, "#5a5a5a"),
}
MAX_CELLS_PER_COPY = 20_000


class Scene:
    """Draws a `Greenhouse`, a path and the robot on a PyVista plotter.

    Works with any plotter: an off-screen `pv.Plotter`, a window, or the
    `QtInteractor` embedded in the lab. Actors are named, so calling
    `show_path` or `show_markers` again replaces the previous one.
    """

    def __init__(
        self,
        plotter: pv.Plotter,
        world: Greenhouse,
        robot: DifferentialDrive | None = None,
        stl_dir: str | Path | None = None,
        simple: bool = False,
    ):
        self.plotter = plotter
        self.robot = robot or DifferentialDrive()
        self.stl_dir = None if simple else Path(stl_dir) if stl_dir else MODELS_DIR
        self._static: list = []
        self._robot_actor = None
        self._trail = None
        self.set_world(world)

    def set_world(self, world: Greenhouse) -> None:
        for actor in self._static:
            self.plotter.remove_actor(actor, render=False)
        self._static = []
        self.world = world
        x_min, x_max, y_min, y_max = world.bounds
        ground = pv.Plane(
            center=((x_min + x_max) / 2, (y_min + y_max) / 2, 0.0),
            i_size=x_max - x_min,
            j_size=y_max - y_min,
            i_resolution=int(round(x_max - x_min)),
            j_resolution=int(round(y_max - y_min)),
        )
        self._add(ground, color=GROUND if world.footprint else FIELD)
        if world.footprint is None:
            self._add(ground, color="white", style="wireframe", opacity=0.35)
        replaced = self._add_stl_models() if self.stl_dir else set()
        if world.footprint and "greenhouse" not in replaced:
            self._add(_greenhouse_frame(world), color=FRAME)
        plants = [o for o in world.objects if isinstance(o, Cylinder) and o.name == "plant"]
        if plants and "plant" not in replaced:
            stems, leaves, fruits = zip(*(_plant(p) for p in plants))
            self._add(pv.merge(list(stems)), color="#5b7f2a")
            self._add(pv.merge(list(leaves)), color="#2e8b3a", smooth_shading=True)
            self._add(pv.merge(list(fruits)), color="#d7261e", smooth_shading=True)
        for obj in world.objects:
            if isinstance(obj, Box) and obj.name not in replaced:
                self._add(_box(obj), color=obj.color)
        self.view_iso()

    def _add(self, mesh: pv.DataSet, **kwargs) -> None:
        self._static.append(self.plotter.add_mesh(mesh, render=False, **kwargs))

    def _add_stl_models(self) -> set[str]:
        replaced = set()
        for name, (file, scale, rot_x, rot_z, color) in STL_LAYOUT.items():
            if name == "robot" or not (self.stl_dir / file).exists():
                continue
            if name == "greenhouse":
                if self.world.footprint is None:
                    continue
                x0, x1, y0, y1 = self.world.footprint
                positions = [((x0 + x1) / 2, (y0 + y1) / 2)]
            else:
                positions = [(o.x, o.y) for o in self.world.objects if o.name == name]
            if not positions:
                continue
            base = load_model(self.stl_dir / file, scale, rot_x, rot_z, many=len(positions) > 5)
            self._add(pv.merge([base.translate((x, y, 0.0)) for x, y in positions]), color=color)
            replaced.add(name)
        return replaced

    def _robot_mesh(self) -> tuple[pv.PolyData, dict]:
        robot_file = self.stl_dir / STL_LAYOUT["robot"][0] if self.stl_dir else None
        if robot_file is not None and robot_file.exists():
            _, scale, rot_x, rot_z, color = STL_LAYOUT["robot"]
            return load_model(robot_file, scale, rot_x, rot_z, rot_y=np.pi / 2), {"color": color}
        return _robot_mesh(self.robot), {"scalars": "color", "rgb": True}

    def set_robot_pose(self, pose: np.ndarray) -> None:
        if self._robot_actor is None:
            mesh, kwargs = self._robot_mesh()
            self._robot_actor = self.plotter.add_mesh(mesh, name="robot", render=False, **kwargs)
        x, y, phi = pose
        c, s = np.cos(phi), np.sin(phi)
        self._robot_actor.user_matrix = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])

    def hide_robot(self) -> None:
        if self._robot_actor is not None:
            self.plotter.remove_actor(self._robot_actor, render=False)
            self._robot_actor = None

    def set_trail(self, points: np.ndarray) -> None:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(points) < 2:
            points = np.vstack([points, points]) if len(points) else np.zeros((2, 2))
        line = pv.lines_from_points(np.column_stack([points, np.full(len(points), TRAIL_HEIGHT)]))
        if self._trail is None:
            self._trail = line
            self.plotter.add_mesh(self._trail, color="#e0221b", line_width=4, name="trail", render=False)
        else:
            self._trail.copy_from(line)

    def clear_trail(self) -> None:
        self.plotter.remove_actor("trail", render=False)
        self._trail = None

    def show_path(self, path: np.ndarray | None, color: str = "#1f5fd6", width: float = 0.02) -> None:
        if path is None or len(path) < 2:
            self.plotter.remove_actor("path", render=False)
            return
        points = np.column_stack([path, np.full(len(path), 0.02)])
        tube = pv.lines_from_points(points).tube(radius=width / 2)
        self.plotter.add_mesh(tube, color=color, name="path", render=False)

    def show_markers(self, points: np.ndarray | None, heading: float | None = None) -> None:
        """Start in green, goal in red and waypoints in blue. `heading` adds an arrow at the goal."""
        for name in ("markers", "goal_arrow"):
            self.plotter.remove_actor(name, render=False)
        if points is None or len(points) == 0:
            return
        points = np.asarray(points, dtype=float)
        colors = [(40, 170, 70)] + [(40, 110, 220)] * (len(points) - 2) + [(220, 50, 40)] * (len(points) > 1)
        spheres = []
        for (x, y), rgb in zip(points, colors):
            sphere = pv.Sphere(radius=0.07, center=(x, y, 0.07))
            sphere.cell_data["color"] = np.tile(np.array(rgb, dtype=np.uint8), (sphere.n_cells, 1))
            spheres.append(sphere)
        self.plotter.add_mesh(pv.merge(spheres), scalars="color", rgb=True, name="markers", render=False)
        if heading is not None:
            x, y = points[-1]
            arrow = pv.Arrow(start=(x, y, 0.08), direction=(np.cos(heading), np.sin(heading), 0.0), scale=0.4)
            self.plotter.add_mesh(arrow, color="#dc3228", name="goal_arrow", render=False)

    def view_iso(self) -> None:
        x_min, x_max, y_min, y_max = self.world.bounds
        center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        size = max(x_max - x_min, y_max - y_min)
        self.plotter.disable_parallel_projection()
        self.plotter.camera_position = [
            (center[0] - 0.75 * size, center[1] - 1.25 * size, 0.9 * size),
            (center[0], center[1] - 0.4, 0.3),
            (0.0, 0.0, 1.0),
        ]
        self.plotter.camera.zoom(1.1)

    def view_top(self) -> None:
        x_min, x_max, y_min, y_max = self.world.bounds
        center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        self.plotter.camera_position = [(*center, 20.0), (*center, 0.0), (0.0, 1.0, 0.0)]
        self.plotter.enable_parallel_projection()
        self.plotter.camera.parallel_scale = 0.55 * max(y_max - y_min, (x_max - x_min) * 0.6)

    def view_follow(self, pose: np.ndarray) -> None:
        x, y, phi = pose
        back = np.array([np.cos(phi), np.sin(phi)])
        self.plotter.disable_parallel_projection()
        self.plotter.camera_position = [(x - 2.2 * back[0], y - 2.2 * back[1], 1.6), (x, y, 0.2), (0.0, 0.0, 1.0)]


class Simulator:
    """3D view of the greenhouse that can animate a `TrackingResult`.

    Use `animate` for an interactive window, `save_gif` to record the same
    animation, and `top_view_image` to render the obstacle map used by
    `OccupancyGrid.from_image`. For an interactive lab with controls, run
    `greenhouse-lab`.

    By default the scene uses the STL models bundled in `greenhouse_sim/models`.
    Pass `stl_dir` to use another folder with the same layout (see
    `STL_LAYOUT`), or `simple=True` to draw everything with basic shapes.
    """

    def __init__(
        self,
        world: Greenhouse | None = None,
        robot: DifferentialDrive | None = None,
        off_screen: bool = False,
        window_size: tuple[int, int] = (1280, 800),
        stl_dir: str | Path | None = None,
        simple: bool = False,
    ):
        self.world = world or Greenhouse.default()
        self.robot = robot or DifferentialDrive()
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size, title="Greenhouse robot simulator")
        self.plotter.set_background("white")
        self.scene = Scene(self.plotter, self.world, self.robot, stl_dir=stl_dir, simple=simple)

    def add_path(self, path: np.ndarray, color: str = "#1f5fd6", width: float = 0.02) -> None:
        self.scene.show_path(path, color, width)

    def _set_frame(self, result: TrackingResult, k: int) -> None:
        self.scene.set_robot_pose(result.pose[k])
        self.scene.set_trail(result.point[: k + 1])

    def animate(self, result: TrackingResult, speed: float = 1.0, path: np.ndarray | None = None) -> None:
        """Opens a window and plays the motion; `speed` > 1 plays faster than real time."""
        if path is not None:
            self.add_path(path)
        self._set_frame(result, 0)
        frames = len(result.pose)
        step = max(1, int(np.ceil(frames / 1500)))

        def update(i: int) -> None:
            self._set_frame(result, min(i * step, frames - 1))
            self.plotter.render()

        self.plotter.add_timer_event(
            max_steps=int(np.ceil(frames / step)),
            duration=max(1, int(1000 * result.dt * step / speed)),
            callback=update,
        )
        self.plotter.show()

    def save_gif(
        self,
        result: TrackingResult,
        filename: str | Path,
        path: np.ndarray | None = None,
        fps: int = 20,
        speed: float = 4.0,
    ) -> None:
        """Writes the animation to a GIF, `speed` times faster than real time."""
        if path is not None:
            self.add_path(path)
        step = max(1, int(round(speed / (fps * result.dt))))
        self.plotter.open_gif(str(filename), fps=fps)
        for k in list(range(0, len(result.pose), step)) + [len(result.pose) - 1] * fps:
            self._set_frame(result, k)
            self.plotter.write_frame()
        self.plotter.close()

    def screenshot(self, filename: str | Path, result: TrackingResult | None = None, path: np.ndarray | None = None):
        if path is not None:
            self.add_path(path)
        if result is not None:
            self._set_frame(result, len(result.pose) - 1)
        self.plotter.screenshot(str(filename))

    @staticmethod
    def top_view_image(world: Greenhouse, filename: str | Path, pixels_per_meter: int = 50) -> None:
        """Renders the solid obstacles in black on white, seen from above.

        The image covers exactly `world.bounds`, so it can be turned back into
        a map with `OccupancyGrid.from_image(filename, world.bounds)`.
        """
        x_min, x_max, y_min, y_max = world.bounds
        size = (int(round((x_max - x_min) * pixels_per_meter)), int(round((y_max - y_min) * pixels_per_meter)))
        plotter = pv.Plotter(off_screen=True, window_size=size)
        plotter.set_background("white")
        for obj in world.obstacles:
            mesh = _box(obj) if isinstance(obj, Box) else pv.Cylinder(
                center=(obj.x, obj.y, obj.height / 2), direction=(0, 0, 1), radius=obj.radius, height=obj.height
            )
            plotter.add_mesh(mesh, color="black", lighting=False)
        center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        plotter.camera.position = (*center, 10.0)
        plotter.camera.focal_point = (*center, 0.0)
        plotter.camera.up = (0.0, 1.0, 0.0)
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = (y_max - y_min) / 2
        plotter.screenshot(str(filename))
        plotter.close()


@lru_cache(maxsize=32)
def load_model(file: Path, scale: float, rot_x: float, rot_z: float, rot_y: float = 0.0, many: bool = False) -> pv.PolyData:
    """Reads an STL, rotates and scales it, and moves it so it stands on z = 0 centered on the origin.

    With `many=True` the mesh is simplified, since it will be drawn many times.
    """
    mesh = pv.read(file)
    mesh = mesh.extract_surface() if not isinstance(mesh, pv.PolyData) else mesh.copy()
    if many and mesh.n_cells > MAX_CELLS_PER_COPY:
        mesh = mesh.triangulate().decimate(1 - MAX_CELLS_PER_COPY / mesh.n_cells)
    R = _rotation("z", rot_z) @ _rotation("x", rot_x) @ _rotation("y", rot_y)
    mesh.points = (R @ (mesh.points * scale).T).T
    x0, x1, y0, y1, z0, _ = mesh.bounds
    return mesh.translate((-(x0 + x1) / 2, -(y0 + y1) / 2, -z0))


def _rotation(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _box(obj: Box) -> pv.PolyData:
    return pv.Box(bounds=(
        obj.x - obj.width / 2, obj.x + obj.width / 2,
        obj.y - obj.depth / 2, obj.y + obj.depth / 2,
        0.0, obj.height,
    ))


def _plant(obj: Cylinder) -> tuple[pv.PolyData, pv.PolyData, pv.PolyData]:
    stem = pv.Cylinder(center=(obj.x, obj.y, obj.height / 2), direction=(0, 0, 1), radius=0.012, height=obj.height)
    leaves = pv.merge([
        pv.Sphere(radius=obj.radius * r, center=(obj.x, obj.y, obj.height * z))
        for r, z in ((1.0, 0.45), (1.15, 0.65), (0.9, 0.85))
    ])
    angles = (0.3, 2.4, 4.4)
    fruits = pv.merge([
        pv.Sphere(radius=0.025, center=(obj.x + obj.radius * np.cos(a), obj.y + obj.radius * np.sin(a), obj.height * z))
        for a, z in zip(angles, (0.5, 0.62, 0.75))
    ])
    return stem, leaves, fruits


def _greenhouse_frame(world: Greenhouse) -> pv.PolyData:
    x0, x1, y0, y1 = world.footprint
    posts = [o for o in world.objects if isinstance(o, Cylinder) and o.name == "post"]
    wall = max((p.height for p in posts), default=1.6)
    ridge_y = (y0 + y1) / 2
    xs = sorted({p.x for p in posts}) or [x0, x1]
    lines = []
    for x in xs:
        lines += [((x, y0, wall), (x, ridge_y, ROOF_HEIGHT)), ((x, y1, wall), (x, ridge_y, ROOF_HEIGHT))]
    lines += [((x0, y0, wall), (x1, y0, wall)), ((x0, y1, wall), (x1, y1, wall)), ((x0, ridge_y, ROOF_HEIGHT), (x1, ridge_y, ROOF_HEIGHT))]
    tubes = [pv.Line(a, b).tube(radius=0.02) for a, b in lines]
    tubes += [
        pv.Cylinder(center=(p.x, p.y, p.height / 2), direction=(0, 0, 1), radius=p.radius, height=p.height)
        for p in posts
    ]
    return pv.merge(tubes)


def _robot_mesh(robot: DifferentialDrive) -> pv.PolyData:
    length, width = robot.length, robot.width
    wheel_r = 0.08
    parts = [
        (pv.Box(bounds=(-length / 2, length / 2, -width / 2 + 0.03, width / 2 - 0.03, wheel_r * 0.6, wheel_r * 0.6 + 0.12)), (60, 60, 60)),
        (pv.Box(bounds=(-length / 2 + 0.05, length / 2 - 0.08, -width / 2 + 0.06, width / 2 - 0.06, wheel_r * 0.6 + 0.12, wheel_r * 0.6 + 0.2)), (242, 194, 0)),
    ]
    for x in (-length / 3, length / 3):
        for y in (-width / 2, width / 2):
            parts.append((pv.Cylinder(center=(x, y, wheel_r), direction=(0, 1, 0), radius=wheel_r, height=0.05), (25, 25, 25)))
    meshes = []
    for mesh, rgb in parts:
        mesh = mesh.triangulate()
        mesh.cell_data["color"] = np.tile(np.array(rgb, dtype=np.uint8), (mesh.n_cells, 1))
        meshes.append(mesh)
    return pv.merge(meshes)
