from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

from greenhouse_sim.control import DifferentialDrive, TrackingResult
from greenhouse_sim.world import Box, Cylinder, Greenhouse

MODELS_DIR = Path(__file__).parent / "models"
GROUND = "#7a5534"
FRAME = "#a7a7a7"
ROOF_HEIGHT = 2.1


class Simulator:
    """3D view of the greenhouse that can animate a `TrackingResult`.

    Use `animate` for an interactive window, `save_gif` to record the same
    animation, and `top_view_image` to render the obstacle map used by
    `OccupancyGrid.from_image`.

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
        self._robot_actor = None
        self._trail = None
        self.stl_dir = None if simple else Path(stl_dir) if stl_dir else MODELS_DIR
        self._build_scene()

    def _build_scene(self) -> None:
        x_min, x_max, y_min, y_max = self.world.bounds
        ground = pv.Plane(
            center=((x_min + x_max) / 2, (y_min + y_max) / 2, 0.0),
            i_size=x_max - x_min,
            j_size=y_max - y_min,
        )
        self.plotter.add_mesh(ground, color=GROUND)
        replaced = self._add_stl_models() if self.stl_dir else set()
        if "greenhouse" not in replaced:
            self.plotter.add_mesh(_greenhouse_frame(self.world), color=FRAME)
        plants = [o for o in self.world.objects if isinstance(o, Cylinder) and o.name == "plant"]
        if plants and "plant" not in replaced:
            stems, leaves, fruits = zip(*(_plant(p) for p in plants))
            self.plotter.add_mesh(pv.merge(list(stems)), color="#5b7f2a")
            self.plotter.add_mesh(pv.merge(list(leaves)), color="#2e8b3a", smooth_shading=True)
            self.plotter.add_mesh(pv.merge(list(fruits)), color="#d7261e", smooth_shading=True)
        for obj in self.world.objects:
            if isinstance(obj, Box) and obj.name not in replaced:
                self.plotter.add_mesh(_box(obj), color=obj.color)
        self.plotter.show_bounds(
            bounds=(x_min, x_max, y_min, y_max, 0.0, ROOF_HEIGHT),
            location="outer",
            xtitle="x [m]",
            ytitle="y [m]",
            ztitle="z [m]",
            color="black",
        )
        center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
        self.plotter.camera_position = [
            (center[0] - 6.5, center[1] - 9.5, 7.5),
            (center[0], center[1] + 0.3, 0.0),
            (0.0, 0.0, 1.0),
        ]
        self.plotter.camera.zoom(1.3)

    def _add_stl_models(self) -> set[str]:
        replaced = set()
        for name, (file, scale, rot_x, rot_z, dz, color) in STL_LAYOUT.items():
            if name == "robot" or not (self.stl_dir / file).exists():
                continue
            if name == "greenhouse":
                positions = [(0.0, 1.3)]
            elif name == "plant":
                positions = [(o.x, o.y) for o in self.world.objects if o.name == "plant"]
            else:
                positions = [(o.x, o.y) for o in self.world.objects if o.name == name]
            if not positions:
                continue
            base = _transformed(pv.read(self.stl_dir / file), scale, rot_x, rot_z)
            dx, dy = STL_OFFSETS.get(name, (0.0, 0.0))
            meshes = [base.translate((x + dx, y + dy, dz)) for x, y in positions]
            self.plotter.add_mesh(pv.merge(meshes), color=color)
            replaced.add(name)
        return replaced

    def add_path(self, path: np.ndarray, color: str = "#1f5fd6", width: float = 0.02) -> None:
        points = np.column_stack([path, np.full(len(path), 0.02)])
        self.plotter.add_mesh(pv.lines_from_points(points).tube(radius=width / 2), color=color)

    def _prepare(self, result: TrackingResult) -> None:
        if self._robot_actor is None:
            robot_file = self.stl_dir / STL_LAYOUT["robot"][0] if self.stl_dir else None
            if robot_file is not None and robot_file.exists():
                _, scale, rot_x, rot_z, dz, color = STL_LAYOUT["robot"]
                mesh = _transformed(pv.read(robot_file), scale, rot_x, rot_z, rot_y=np.pi / 2).translate((0, 0, dz))
                self._robot_actor = self.plotter.add_mesh(mesh, color=color)
            else:
                self._robot_actor = self.plotter.add_mesh(_robot_mesh(self.robot), scalars="color", rgb=True)
        points = np.column_stack([result.point, np.full(len(result.point), 0.03)])
        self._trail = pv.lines_from_points(points)
        self._trail_points = points
        self.plotter.add_mesh(self._trail, color="#e0221b", line_width=4)
        self._set_frame(result, 0)

    def _set_frame(self, result: TrackingResult, k: int) -> None:
        x, y, phi = result.pose[k]
        c, s = np.cos(phi), np.sin(phi)
        self._robot_actor.user_matrix = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
        trail = self._trail_points.copy()
        trail[k + 1 :] = trail[k]
        self._trail.points = trail

    def animate(self, result: TrackingResult, speed: float = 1.0, path: np.ndarray | None = None) -> None:
        """Opens a window and plays the motion; `speed` > 1 plays faster than real time."""
        if path is not None:
            self.add_path(path)
        self._prepare(result)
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
        self._prepare(result)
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
            self._prepare(result)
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


# name: (file inside stl_dir, scale, rotation about x, rotation about z, height offset, color)
STL_LAYOUT = {
    "greenhouse": ("objects/greenhouse.stl", 0.0025, np.pi / 2, -np.pi / 2, -0.1, "#9a9a9a"),
    "charger": ("objects/chargePoint.stl", 0.002, np.pi / 2, np.pi / 2, -0.1, "#f08c1a"),
    "container": ("objects/container.stl", 0.0005, np.pi / 2, 0.0, -0.1, "#7a7a7a"),
    "deposit": ("objects/deposit.stl", 0.0005, np.pi / 2, 0.0, -0.28, "#e6c619"),
    "crate": ("obstacles/plastic.stl", 0.00045, 0.0, -np.pi / 2, -0.07, "#1f3fbf"),
    "plant": ("plants/Bamboo.stl", 0.001, np.pi / 2, -np.pi / 2, -0.1, "#2e8b3a"),
    "robot": ("robot/Husky.stl", 0.0005, np.pi / 2, 0.0, 0.0, "#5a5a5a"),
}
STL_OFFSETS = {"deposit": (-0.2, 0.4)}


def _rotation(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _transformed(mesh: pv.DataSet, scale: float, rot_x: float, rot_z: float, rot_y: float = 0.0) -> pv.PolyData:
    mesh = mesh.extract_surface() if not isinstance(mesh, pv.PolyData) else mesh.copy()
    R = _rotation("z", rot_z) @ _rotation("x", rot_x) @ _rotation("y", rot_y)
    mesh.points = (R @ (mesh.points * scale).T).T
    return mesh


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
